"""Nucleus transformers with explicitly selected appearance and geometry inputs."""

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    """
    Choose nucleus inputs and how spatial coordinates enter the transformer.

    feature_dims: maps each enabled continuous feature block to its raw width
    per nucleus. The built-in blocks are shape (8), orientation (2), and
    intensity (6).

    use_cell_type: controls the categorical lookup separately.
    num_cell_types: number of known classes, labeled 1 through num_cell_types.
    The lookup reserves an additional row for ID 0 (unknown or padding). 
    """

    geometry: str
    use_cell_type: bool
    feature_dims: dict[str, int] = field(default_factory=dict)
    width: int = 128
    depth: int = 4
    heads: int = 4
    feedforward_dim: int = 256
    projector_dim: int = 64
    patch_size_px: float = 256.0
    microns_per_pixel: float = 0.5
    distance_basis_max_um: float = 180.0
    feedforward_dropout: float = 0.0  
    projector_hidden_dim: int = 256
    num_cell_types: int = 6
    cell_type_embedding_dim: int = 32
    feature_hidden_dim: int = 64
    feature_embedding_dim: int = 32
    position_hidden_dim: int = 64
    distance_basis_dim: int = 16
    distance_bias_hidden_dim: int = 32

    # DINOv2 uses projector_dim as the number of prototypes in each head.
    objective: str = "vicreg"
    dino_bottleneck_dim: int = 64
    attention_output_dropout: float = 0.0
    attention_weight_dropout: float = 0.0
    stochastic_depth_dropout: float = 0.0

    @property
    def name(self):
        features = (["type"] if self.use_cell_type else []) + list(self.feature_dims)
        return f"{' + '.join(features)} | {self.geometry} | {self.objective}"


class TransformerBlock(nn.Module):
    def __init__(
        self, 
        width, 
        heads, 
        feedforward_dim,
        feedforward_dropout=0.0,
        *,
        attention_output_dropout=0.0,
        attention_weight_dropout=0.0,
        stochastic_depth_dropout=0.0,
    ):
        super().__init__()
        if not 0 <= attention_weight_dropout <= 1:
            raise ValueError("attention_weight_dropout must be in [0, 1].")
        if not 0 <= stochastic_depth_dropout < 1:
            raise ValueError("stochastic_depth_dropout must be in [0, 1).")
        self.heads = heads
        self.attention_weight_dropout = attention_weight_dropout
        self.stochastic_depth_dropout = stochastic_depth_dropout
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.attention_output_dropout = nn.Dropout(attention_output_dropout)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward_dim), 
            nn.GELU(), 
            nn.Linear(feedforward_dim, width),
        )
        self.feedforward_dropout = nn.Dropout(feedforward_dropout)

    def _drop_residual(self, update):
        """Sample one residual-branch mask per patch and share it across tokens."""
        if not self.training or self.stochastic_depth_dropout == 0:
            return update
        keep = 1 - self.stochastic_depth_dropout
        scale = update.new_empty((len(update), 1, 1)).bernoulli_(keep) / keep
        return update * scale

    def forward(
        self, 
        tokens, 
        attention_mask
    ):
        batch, length, width = tokens.shape
        qkv = self.qkv(self.attention_norm(tokens))
        qkv = qkv.reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask,
            dropout_p=self.attention_weight_dropout if self.training else 0.0,
        )
        attention = self.attention_output(attention.transpose(1, 2).reshape(batch, length, width))
        tokens = tokens + self._drop_residual(self.attention_output_dropout(attention))
        update = self.feedforward(self.feedforward_norm(tokens))
        return tokens + self._drop_residual(self.feedforward_dropout(update))


class PrototypeHead(nn.Module):
    """DINOv2: Project features to a unit sphere and score unit-normalized prototypes."""

    def __init__(self, config):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(config.width, config.projector_hidden_dim), nn.GELU(),
            nn.Linear(config.projector_hidden_dim, config.dino_bottleneck_dim),
        )
        self.prototypes = nn.Parameter(
            torch.empty(config.projector_dim, config.dino_bottleneck_dim)
        )
        nn.init.normal_(self.prototypes, std=0.02)

    def forward(self, tokens):
        return F.linear(F.normalize(self.projection(tokens), dim=-1),
                        F.normalize(self.prototypes, dim=-1))


class NucleusTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.objective not in {"vicreg", "dinov2"}:
            raise ValueError("objective must be 'vicreg' or 'dinov2'.")
        if config.objective == "dinov2" and (
            config.dino_bottleneck_dim < 1 or config.projector_dim < 2
        ):
            raise ValueError("DINOv2 needs a positive bottleneck and at least two prototypes.")
        if config.geometry not in {"none", "absolute", "relative_distance"}:
            raise ValueError("geometry must be 'none', 'absolute', or 'relative_distance'.")
        
        if not config.use_cell_type and not config.feature_dims:
            raise ValueError("Select at least one nucleus feature source.")
        
        if (min(config.width, config.depth, config.heads, config.feedforward_dim,
                config.projector_hidden_dim, config.projector_dim, *config.feature_dims.values()) < 1
                or config.width % config.heads):
            raise ValueError("Use positive dimensions and a width divisible by heads.")
        
        if min(config.patch_size_px - 1, config.microns_per_pixel,
               config.distance_basis_max_um) <= 0:
            raise ValueError("Patch size must exceed one pixel and spatial scales must be positive.")
        
        encoder_dims = (
            config.num_cell_types, config.cell_type_embedding_dim, config.feature_hidden_dim,
            config.feature_embedding_dim, config.position_hidden_dim, config.distance_bias_hidden_dim,
        )
        if any(not isinstance(dim, int) or dim < 1 for dim in encoder_dims):
            raise ValueError("Cell-type count and encoder dimensions must be positive integers.")
        if not isinstance(config.distance_basis_dim, int) or config.distance_basis_dim < 2:
            raise ValueError("distance_basis_dim must be an integer of at least two.")

        self.config = config
        
        self.type_embedding = nn.Embedding(config.num_cell_types + 1, config.cell_type_embedding_dim) if config.use_cell_type else None
        self.feature_encoders = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, config.feature_hidden_dim), nn.GELU(),
                nn.Linear(config.feature_hidden_dim, config.feature_embedding_dim),
            )
            for name, dim in config.feature_dims.items()
        })
        input_dim = len(config.feature_dims) * config.feature_embedding_dim
        if config.use_cell_type:
            input_dim += config.cell_type_embedding_dim
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, config.width), 
            nn.LayerNorm(config.width),
        )
        if config.geometry == "absolute":
            self.position = nn.Sequential(
                nn.Linear(2, config.position_hidden_dim), nn.GELU(),
                nn.Linear(config.position_hidden_dim, config.width),
            )
        if config.geometry == "relative_distance":
            self.register_buffer("distance_centers", torch.linspace(
                0, config.distance_basis_max_um, config.distance_basis_dim,
            ))
            self.distance_bias = nn.Sequential(
                nn.Linear(config.distance_basis_dim, config.distance_bias_hidden_dim), nn.GELU(),
                nn.Linear(config.distance_bias_hidden_dim, config.heads),
            )
        
        self.cls = nn.Parameter(torch.empty(1, 1, config.width))
        nn.init.normal_(self.cls, std=0.02)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.width, 
                config.heads, 
                config.feedforward_dim, 
                config.feedforward_dropout,
                attention_output_dropout=config.attention_output_dropout,
                attention_weight_dropout=config.attention_weight_dropout,
                stochastic_depth_dropout=config.stochastic_depth_dropout,
            )
            for _ in range(config.depth)
        ])
        self.output_norm = nn.LayerNorm(config.width)
        if config.objective == "vicreg":
            self.projector = nn.Sequential(
                nn.Linear(config.width, config.projector_hidden_dim),
                nn.BatchNorm1d(config.projector_hidden_dim),
                nn.GELU(),
                nn.Linear(config.projector_hidden_dim, config.projector_dim),
            )
        elif config.objective == "dinov2":
            self.mask_token = nn.Parameter(torch.zeros(1, 1, config.width))
            nn.init.normal_(self.mask_token, std=0.02)
            self.projector = PrototypeHead(config)
            self.nucleus_projector = PrototypeHead(config)
            self.register_buffer("global_center", torch.zeros(config.projector_dim))
            self.register_buffer("nucleus_center", torch.zeros(config.projector_dim))

    def encode_tokens(self, batch, nucleus_mask=None):
        """Return normalized CLS and nucleus tokens with the input sequence order."""
        streams = []
        if self.type_embedding is not None:
            streams.append(self.type_embedding(batch["types"]))
        streams.extend(encoder(batch["features"][name])
                       for name, encoder in self.feature_encoders.items())
        tokens = self.input_projection(torch.cat(streams, dim=-1))

        if nucleus_mask is not None:
            # Replace appearance before adding position. Keep the attention mask intact.
            tokens = torch.where(nucleus_mask.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)

        positions = batch["positions"]
        if self.config.geometry == "absolute":
            tokens = tokens + self.position(positions / (self.config.patch_size_px - 1))
            
        tokens = torch.cat((self.cls.expand(len(tokens), -1, -1), tokens), dim=1)
        valid = F.pad(batch["mask"], (1, 0), value=True)
        attention_mask = valid[:, None, None, :]
        if self.config.geometry == "relative_distance":
            distance = torch.cdist(positions.float(), positions.float()) * self.config.microns_per_pixel
            step = self.distance_centers[1] - self.distance_centers[0]
            basis = torch.exp(-0.5 * ((distance[..., None] - self.distance_centers) / step).square())
            bias = self.distance_bias(basis).permute(0, 3, 1, 2)
            attention_mask = F.pad(bias, (1, 0, 1, 0)).masked_fill(~attention_mask, float("-inf"))
        
        for block in self.blocks:
            tokens = block(tokens, attention_mask)
            
        return self.output_norm(tokens)

    def encode(self, batch):
        return self.encode_tokens(batch)[:, 0]

    def dino_logits(
        self, 
        batch, 
        *, 
        selected_nuclei=None, 
        mask_appearance=False
    ):
        """Return global logits and optional logits at aligned nucleus indices."""
        tokens = self.encode_tokens(batch, selected_nuclei if mask_appearance else None)
        nucleus_logits = (self.nucleus_projector(tokens[:, 1:][selected_nuclei])
                          if selected_nuclei is not None else None)
        return self.projector(tokens[:, 0]), nucleus_logits

    def forward(self, batch):
        embedding = self.encode(batch)
        return embedding, self.projector(embedding)
