"""Self-supervised training, held-out evaluation, and patch embedding extraction."""

import csv
from copy import deepcopy
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import numpy as np

import torch
from torch.nn import functional as F

import fcntl


@dataclass
class TrainConfig:
    epochs: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    nucleus_dropout: float = 0.05
    coordinate_jitter_px: float = 0.5
    invariance_weight: float = 25.0
    variance_weight: float = 25.0
    covariance_weight: float = 1.0
    seed: int = 42
    early_stopping_patience: Optional[int] = None
    random_rotate_90: bool = False
    random_horizontal_flip: bool = False
    nucleus_mask_ratio: float = 0.30
    dino_student_temperature: float = 0.1
    dino_teacher_temperature: float = 0.04
    dino_teacher_momentum: float = 0.996
    dino_center_momentum: float = 0.9
    dino_nucleus_weight: float = 1.0


def _to_device(
    batch, 
    device
):
    return {
        key: ({name: tensor.to(device) for name, tensor in value.items()}
                  if key == "features" else value.to(device))
            for key, value in batch.items()
    }


def augment_batch(
    batch, 
    *, 
    dropout, 
    jitter_px, 
    generator,
    patch_size_px=None,
    random_rotate_90=False,
    random_horizontal_flip=False,
):
    """Retain at least one real nucleus per bag and jitter retained positions."""
    mask = batch["mask"]
    draw = torch.rand(mask.shape, device=mask.device, generator=generator)
    kept = mask & (draw >= dropout)
    empty = ~kept.any(dim=1)
    first_real = mask.to(torch.int64).argmax(dim=1)
    kept[empty, first_real[empty]] = True
    positions = batch["positions"]
    noise = torch.randn(positions.shape, device=positions.device, generator=generator)
    features = batch["features"]
    if random_rotate_90 or random_horizontal_flip:
        if patch_size_px is None or patch_size_px <= 1:
            raise ValueError("Geometric augmentation requires a square patch size in pixels.")
        center = (patch_size_px - 1) / 2
        shape = (len(mask), 1)
        turns = (torch.randint(4, shape, device=mask.device, generator=generator)
                 if random_rotate_90 else torch.zeros(shape, device=mask.device, dtype=torch.long))
        flip = (torch.rand(shape, device=mask.device, generator=generator) < 0.5
                if random_horizontal_flip else torch.zeros_like(turns, dtype=torch.bool))
        # Image coordinates have x to the right and y down.
        x, y = (positions - center).unbind(-1)
        odd = turns % 2 == 1
        rotated_x = torch.where(turns >= 2, -1, 1) * torch.where(odd, -y, x)
        rotated_y = torch.where(turns >= 2, -1, 1) * torch.where(odd, x, y)
        transformed = torch.stack((torch.where(flip, -rotated_x, rotated_x), rotated_y), dim=-1)
        positions = torch.where(kept.unsqueeze(-1), transformed + center, positions)
        if "orientation" in features:
            # The stored axial orientation uses cos(2θ) and sin(2θ).
            cosine, sine = features["orientation"].unbind(-1)
            sign = torch.where(odd, -1, 1)
            transformed_orientation = torch.stack(
                (sign * cosine, sign * torch.where(flip, -sine, sine)), dim=-1,
            )
            features = {**features, "orientation": torch.where(
                kept.unsqueeze(-1), transformed_orientation, features["orientation"],
            )}
    positions = positions + noise * jitter_px * kept.unsqueeze(-1)
    return {**batch, "mask": kept, "positions": positions, "features": features}


def _augmented_views(
    model, 
    batch, 
    config, 
    generator
):
    """Return two augmented views of the batch."""
    return [
        augment_batch(
            batch, 
            dropout=config.nucleus_dropout, 
            jitter_px=config.coordinate_jitter_px,
            generator=generator, 
            patch_size_px=model.config.patch_size_px if config.random_rotate_90 or config.random_horizontal_flip else None,
            random_rotate_90=config.random_rotate_90,
            random_horizontal_flip=config.random_horizontal_flip,
        )
        for _ in range(2)
    ]


def _projections(
    model, 
    batch, 
    config, 
    generator
):
    """Return the projections of two augmented views of the batch."""
    first, second = _augmented_views(model, batch, config, generator)
    return model(first)[1], model(second)[1]


def vicreg_loss(
    first, 
    second, 
    config
):
    """Return the weighted VICReg loss and its three unweighted components."""
    if first.shape != second.shape or first.ndim != 2 or len(first) < 2:
        raise ValueError("VICReg needs equally shaped projections of at least two patches.")
    invariance = F.mse_loss(first, second)
    variance = 0.0
    covariance = 0.0
    for view in (first, second):
        centered = view - view.mean(dim=0)
        variance = variance + F.relu(1 - (centered.var(dim=0) + 1e-4).sqrt()).mean() / 2
        cov = centered.T @ centered / (len(view) - 1)
        off_diagonal = cov - torch.diag_embed(cov.diagonal())
        covariance = covariance + off_diagonal.square().sum() / view.shape[1]
    return {
        "loss": (config.invariance_weight * invariance + 
                 config.variance_weight * variance +
                 config.covariance_weight * covariance),
        "invariance": invariance, 
        "variance": variance, 
        "covariance": covariance,
    }


def _sample_nucleus_mask(
    valid, 
    ratio, 
    generator
):
    """Mask a subset of real nuclei, keeping at least one visible per patch."""
    lengths = valid.sum(dim=1)
    counts = (lengths * ratio).round().long().clamp_min(1)
    counts = torch.minimum(counts, (lengths - 1).clamp_min(0))
    scores = torch.rand(valid.shape, device=valid.device, generator=generator)
    ranks = scores.masked_fill(~valid, float("inf")).argsort(dim=1).argsort(dim=1)
    return valid & (ranks < counts[:, None])


def _dino_losses(
    model, 
    teacher, 
    batch, 
    config, 
    generator
):
    """Cross-view global distillation and same-view masked nucleus distillation."""
    first, second = _augmented_views(model, batch, config, generator)
    masked = _sample_nucleus_mask(first["mask"], config.nucleus_mask_ratio, generator)

    student_first, student_nuclei = model.dino_logits(
        first, selected_nuclei=masked, mask_appearance=True,
    )
    student_second, _ = model.dino_logits(second)
    
    with torch.no_grad():
        teacher_first, teacher_nuclei = teacher.dino_logits(first, selected_nuclei=masked)
        teacher_second, _ = teacher.dino_logits(second)
        global_logits = torch.cat((teacher_second, teacher_first)).float()
        global_target = ((global_logits - model.global_center)
                         / config.dino_teacher_temperature).softmax(dim=-1)
        nucleus_target = ((teacher_nuclei.float() - model.nucleus_center)
                          / config.dino_teacher_temperature).softmax(dim=-1)
        if model.training:
            update = 1 - config.dino_center_momentum
            model.global_center.lerp_(global_logits.mean(dim=0), update)
            if len(teacher_nuclei):
                model.nucleus_center.lerp_(teacher_nuclei.float().mean(dim=0), update)

    global_prediction = torch.cat((student_first, student_second)).float()
    global_loss = F.cross_entropy(global_prediction / config.dino_student_temperature,
                                  global_target)
    nucleus_loss = (F.cross_entropy(student_nuclei.float() / config.dino_student_temperature,
                                    nucleus_target)
                    if len(student_nuclei) else student_nuclei.float().sum())
    return {
        "loss": global_loss + config.dino_nucleus_weight * nucleus_loss,
        "global_distillation": global_loss,
        "masked_nucleus_distillation": nucleus_loss,
    }


def _start_run(
    model, 
    train_loader, 
    validation_loader, 
    config, 
    output_root, 
    run_prefix,
    log_every, 
    log_shuffle_distance
):
    """Create a unique run folder and record the settings used for this fit."""
    architecture = model.config
    features = (["type"] if architecture.use_cell_type else []) + list(architecture.feature_dims)
    feature_slug = re.sub(r"[^A-Za-z0-9_-]+", "-", "-".join(features))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_name = (
        f"{run_prefix}-{architecture.objective}-{feature_slug}-{architecture.geometry}-w{architecture.width}"
        f"-d{architecture.depth}-h{architecture.heads}-ff{architecture.feedforward_dim}"
        f"-ph{architecture.projector_hidden_dim}-p{architecture.projector_dim}"
        f"-drop{architecture.feedforward_dropout:g}-{timestamp}"
    )
    
    run_dir = Path(output_root) / run_name
    run_dir.mkdir(parents=True)
    data_root = getattr(train_loader.dataset, "root", None)
    run_config = {
        "model": asdict(architecture),
        "training": asdict(config),
        "batch_size": train_loader.batch_size,
        "validation_batch_size": validation_loader.batch_size,
        "log_every": log_every,
        "log_shuffle_distance": log_shuffle_distance,
        "feature_blocks": list(getattr(train_loader.dataset, "feature_blocks", architecture.feature_dims)),
        "external_features": {
            name: architecture.feature_dims[name]
            for name in getattr(train_loader.dataset, "external_features", {})
            if name in architecture.feature_dims
        },
        "drop_last": train_loader.drop_last,
        "data_root": str(data_root) if data_root is not None else None,
        "train_patch_indices": getattr(train_loader.dataset, "indices", None),
        "validation_patch_indices": getattr(validation_loader.dataset, "indices", None),
    }
    (run_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    row = {
        "output_dir": run_dir.name,
        "dataset": run_prefix,
        **run_config["model"],
        **run_config["training"],
        **{name: run_config[name] for name in (
            "feature_blocks", "external_features", "batch_size", "validation_batch_size",
            "drop_last", "log_every", "log_shuffle_distance",
        )},
    }
    for name, value in row.items():
        if isinstance(value, (dict, list)):
            row[name] = json.dumps(value)
    registry = run_dir.parent / "runs.csv"
    # Serialize header checks and appends from simultaneous fits on macOS or Colab.

    with registry.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with registry.open("a+", newline="", encoding="utf-8") as handle:
            handle.seek(0)
            reader = csv.DictReader(handle)
            header = reader.fieldnames
            if header is None or header == list(row):
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if header is None:
                    writer.writeheader()
                writer.writerow(row)
            else:
                legacy_defaults = {
                    "attention_output_dropout": 0.0,
                    "attention_weight_dropout": 0.0,
                    "stochastic_depth_dropout": 0.0,
                    "objective": "vicreg",
                    "dino_bottleneck_dim": 64,
                    "nucleus_mask_ratio": 0.30,
                    "dino_student_temperature": 0.1,
                    "dino_teacher_temperature": 0.04,
                    "dino_teacher_momentum": 0.996,
                    "dino_center_momentum": 0.9,
                    "dino_nucleus_weight": 1.0,
                    "random_rotate_90": False,
                    "random_horizontal_flip": False,
                    "projector_hidden_dim": 256,
                    "num_cell_types": 6,
                    "cell_type_embedding_dim": 32,
                    "feature_hidden_dim": 64,
                    "feature_embedding_dim": 32,
                    "position_hidden_dim": 64,
                    "distance_basis_dim": 16,
                    "distance_bias_hidden_dim": 32,
                }
                added = {name: value for name, value in legacy_defaults.items() if name not in header}
                if header != [name for name in row if name not in added]:
                    raise ValueError(f"Unexpected column layout in {registry}.")
                with TemporaryDirectory(dir=registry.parent) as tmp:
                    staged = Path(tmp) / registry.name
                    with staged.open("w", newline="", encoding="utf-8") as output:
                        writer = csv.DictWriter(output, fieldnames=list(row))
                        writer.writeheader()
                        writer.writerows({**added, **record} for record in reader)
                        writer.writerow(row)
                    staged.replace(registry)
    print(f"Run registry: {registry}", flush=True)
    print(f"Run folder: {run_dir}", flush=True)
    return run_dir, run_config


@torch.inference_mode()
def extract_embeddings(
    model, 
    loader, 
    *, 
    device
):
    """Return patch row indices and unprojected embeddings as CPU tensors."""
    model.eval()
    patch_ids, embeddings = [], []
    for batch in loader:
        patch_ids.append(batch["patch_index"].cpu())
        embeddings.append(model.encode(_to_device(batch, device)).cpu())
    if not patch_ids:
        raise ValueError("The embedding loader is empty.")
    return torch.cat(patch_ids), torch.cat(embeddings)


def _save_run(
    model, 
    history, 
    train_loader, 
    validation_loader, 
    run_dir, 
    run_config, 
    device
):
    """Save the selected model and its validation embeddings."""
    torch.save({
        "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "model_config": run_config["model"],
        "train_config": run_config["training"],
        "feature_statistics": getattr(train_loader.collate_fn, "statistics", {}),
        "train_patch_indices": run_config["train_patch_indices"],
        "validation_patch_indices": run_config["validation_patch_indices"],
    }, run_dir / "checkpoint.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    patch_ids, embeddings = extract_embeddings(model, validation_loader, device=device)
    np.savez(run_dir / "validation_embeddings.npz",
             patch_index=patch_ids.numpy(), embedding=embeddings.numpy())
    print(f"Saved checkpoint, history, and {len(patch_ids)} validation embeddings to {run_dir}",
          flush=True)


def shuffle_nucleus_features(
    batch, 
    generator
):
    """Reassign nucleus types and features together across fixed real positions."""
    rank = torch.rand(batch["mask"].shape, device=batch["mask"].device, generator=generator)
    order = rank.masked_fill(~batch["mask"], float("inf")).argsort(dim=1)
    # Sort the destination slots as well, so this works for masks with gaps.
    destination = (~batch["mask"]).to(torch.int64).argsort(dim=1, stable=True)
    perm = torch.empty_like(order).scatter_(1, destination, order)
    return {
        **batch, "types": batch["types"].gather(1, perm),
        "features": {name: values.gather(1, perm.unsqueeze(-1).expand_as(values))
                     for name, values in batch["features"].items()},
    }


@torch.inference_mode()
def validate(
    model, 
    loader, 
    config, 
    *, 
    device,
    teacher=None,
):
    """Score augmented views and test feature shuffling on held-out patches."""
    model.eval()
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    shuffle_generator = torch.Generator(device=device).manual_seed(config.seed + 1)
    dino = model.config.objective == "dinov2"
    if dino and teacher is None:
        raise ValueError("DINOv2 validation requires the EMA teacher.")
    first, second = [], []
    totals, count = {}, 0
    shuffle_distances = []
    for batch in loader:
        batch = _to_device(batch, device)
        if dino:
            size = len(batch["types"])
            for name, value in _dino_losses(model, teacher, batch, config, generator).items():
                totals[name] = totals.get(name, 0.0) + value.item() * size
            count += size
        else:
            a, b = _projections(model, batch, config, generator)
            first.append(a)
            second.append(b)

        shuffled = shuffle_nucleus_features(batch, shuffle_generator)
        eligible = batch["mask"].sum(dim=1) > 1
        distance = 1 - F.cosine_similarity(model.encode(batch), model.encode(shuffled))
        shuffle_distances.append(distance[eligible].clamp_min(0))
    if not shuffle_distances:
        raise ValueError("The validation loader is empty.")

    if dino:
        result = {name: value / count for name, value in totals.items()}
    else:
        metrics = vicreg_loss(torch.cat(first), torch.cat(second), config)
        result = {name: value.item() for name, value in metrics.items()}
    distances = torch.cat(shuffle_distances)
    result["shuffle_cosine_distance"] = distances.mean().item() if distances.numel() else None
    result["shuffle_patches"] = distances.numel()
    return result


def fit(
    model, 
    train_loader, 
    validation_loader, 
    config, 
    *, 
    device,
    log_every=None,
    log_shuffle_distance=False,
    output_root=None,
    run_prefix="conic",
    return_run_dir=False,
):
    """Train in place and return one training/validation metric record per epoch.

    VICReg requires at least two patches per training batch and validation split.
    DINOv2 uses a training-time EMA teacher and exports the student encoder.
    With return_run_dir, return (history, run_dir) and require output_root.
    """
    if return_run_dir and output_root is None:
        raise ValueError("return_run_dir requires output_root.")
    if config.epochs < 1 or config.warmup_epochs < 0 or config.learning_rate <= 0:
        raise ValueError("Use positive epochs and learning rate, and nonnegative warmup.")
    if not 0 <= config.nucleus_dropout < 1 or config.coordinate_jitter_px < 0:
        raise ValueError("Dropout must be in [0, 1) and jitter must be nonnegative.")
    
    device = torch.device(device)
    model.to(device)
    dino = model.config.objective == "dinov2"
    objective_label = "DINOv2" if dino else "VICReg"
    teacher = None
    if dino:
        if config.nucleus_dropout != 0:
            raise ValueError("Set nucleus_dropout=0 for DINOv2 and use nucleus_mask_ratio.")
        if not (0 < config.nucleus_mask_ratio < 1
                and 0 < config.dino_teacher_temperature < config.dino_student_temperature
                and 0 <= config.dino_center_momentum < 1
                and 0 <= config.dino_teacher_momentum < 1
                and np.isfinite(config.dino_student_temperature)
                and np.isfinite(config.dino_nucleus_weight)
                and config.dino_nucleus_weight >= 0):
            raise ValueError("Invalid DINOv2 mask ratio, temperatures, momenta, or nucleus weight.")
        
        teacher = deepcopy(model).eval().requires_grad_(False)
        
    generator = torch.Generator(device=device).manual_seed(config.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs - config.warmup_epochs),
    )
    
    patience = config.early_stopping_patience
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError("early_stopping_patience must be a positive integer or None.")
    
    if log_every is not None and (not isinstance(log_every, int) or log_every < 1):
        raise ValueError("log_every must be a positive integer or None.")
    
    if output_root is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_prefix):
            raise ValueError("run_prefix must contain only letters, digits, underscores or hyphens.")
        run_dir, run_config = _start_run(
            model, train_loader, validation_loader, config, output_root, run_prefix,
            log_every, log_shuffle_distance,
        )

    history = []
    best_validation_loss = float("inf")
    best_weights = None
    best_epoch = None
    stale_epochs = 0
    for epoch in range(1, config.epochs + 1):
        if epoch <= config.warmup_epochs:
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * epoch / config.warmup_epochs
        
        model.train()
        totals = {}
        count = 0
        for batch in train_loader:
            size = len(batch["types"])
            if not dino and size < 2:
                raise ValueError("A singleton training batch cannot use VICReg. Set drop_last=True or change the batch size.")
            batch = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            metrics = (_dino_losses(model, teacher, batch, config, generator) if dino
                       else vicreg_loss(*_projections(model, batch, config, generator), config))
            if not torch.isfinite(metrics["loss"]):
                raise FloatingPointError(f"Nonfinite {objective_label} loss in epoch {epoch}.")
            metrics["loss"].backward()
            optimizer.step()
            if teacher is not None:
                with torch.no_grad():
                    for target, source in zip(teacher.parameters(), model.parameters()):
                        target.lerp_(source, 1 - config.dino_teacher_momentum)
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value.detach().item() * size
            count += size
        if not count:
            raise ValueError("No training batches. Reduce batch size or add training patches.")
        
        validation = validate(model, validation_loader, config, device=device, teacher=teacher)
        
        history.append({
            "epoch": epoch, 
            "model": model.config.name,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": {name: value / count for name, value in totals.items()},
            "validation": validation,
        })
        
        if validation["loss"] < best_validation_loss:
            best_validation_loss = validation["loss"]
            best_epoch = epoch
            stale_epochs = 0
            if patience is not None:
                best_weights = {name: value.detach().to(device="cpu", copy=True)
                                for name, value in model.state_dict().items()}
        elif epoch > config.warmup_epochs:
            stale_epochs += 1

        should_stop = patience is not None and stale_epochs >= patience
        if log_every is not None and (
            epoch in (1, config.epochs) or epoch % log_every == 0 or should_stop
        ):
            record = history[-1]
            message = (
                f"Epoch {epoch}/{config.epochs} | LR {record['learning_rate']:.2e} | "
                f"train {objective_label} {record['train']['loss']:.4f} | "
                f"validation {objective_label} {validation['loss']:.4f} | "
                f"best validation {objective_label} {best_validation_loss:.4f}"
            )
            if log_shuffle_distance:
                distance = validation["shuffle_cosine_distance"]
                shuffle_text = "n/a" if distance is None else f"{distance:.4f}"
                message += f" | shuffle cosine distance {shuffle_text}"
            print(message, flush=True)
            
        if should_stop:
            print(f"Early stopping at epoch {epoch} after {stale_epochs} epochs "
                  "without improved validation loss.", flush=True)
            break
        
        if epoch > config.warmup_epochs:
            scheduler.step()
            
    if best_weights is not None:
        model.load_state_dict(best_weights)
        print(f"Restored epoch {best_epoch} with validation {objective_label} "
              f"{best_validation_loss:.4f}.", flush=True)
        
    if output_root is not None:
        _save_run(
            model, 
            history, 
            train_loader, 
            validation_loader, 
            run_dir, 
            run_config, 
            device
        )
    
    return (history, run_dir) if return_run_dir else history


@torch.inference_mode()
def embedding_stability(model, loader, config, *, device):
    """Compare encoder cosine distances for matched and mismatched patch views."""
    model.eval()
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    first, second, patch_ids = [], [], []
    for batch in loader:
        batch = _to_device(batch, device)
        views = _augmented_views(model, batch, config, generator)
        first.append(model.encode(views[0]).cpu())
        second.append(model.encode(views[1]).cpu())
        patch_ids.append(batch["patch_index"].cpu())

    if not patch_ids:
        raise ValueError("The validation loader is empty.")
    patch_ids = torch.cat(patch_ids)
    if len(patch_ids) < 2 or len(patch_ids.unique()) != len(patch_ids):
        raise ValueError("Provide at least two validation patches, each appearing once.")

    first, second = torch.cat(first), torch.cat(second)
    # Shuffle pairs across the full split, with every patch used once per side.
    pairing_generator = torch.Generator().manual_seed(config.seed + 1)
    order = torch.randperm(len(patch_ids), generator=pairing_generator)
    same = 1 - F.cosine_similarity(first[order], second[order])
    different = 1 - F.cosine_similarity(first[order], second[order.roll(1)])
    return same.clamp(0, 2), different.clamp(0, 2)
