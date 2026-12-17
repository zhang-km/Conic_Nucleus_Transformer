"""Radius–codensity Betti surfaces and persistence slices for 2D point clouds."""

from collections import Counter
from dataclasses import dataclass

import gudhi
import numpy as np
from scipy.spatial import Delaunay, cKDTree
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


@dataclass
class MPHResult:
    points: np.ndarray
    codensity: np.ndarray
    k: int
    radii: np.ndarray
    thresholds: np.ndarray
    betti: np.ndarray
    loops: np.ndarray


def rips_intervals(points, max_radius):
    """
    Return H0 and H1 birth–death intervals for a radius filtration.

    points: Nucleus coordinates as an (N, 2) array of (x, y) pairs.
    max_radius: Largest allowed edge length, in the same units as points.
    """
    tree = gudhi.RipsComplex(points=points, max_edge_length=max_radius)
    tree = tree.create_simplex_tree(max_dimension=2)
    tree.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    return [tree.persistence_intervals_in_dimension(dim) for dim in (0, 1)]


def compute_mph(
    points, 
    *, 
    k=5, 
    max_radius=35.0, 
    max_codensity=40.0
):
    """
    Compute H0/H1 surfaces for (x, y) points in consistent units.

    points: Finite (N, 2) array of selected nucleus centroids in (x, y) order.
    k: Neighbor rank used to define codensity, excluding the nucleus itself.
    max_radius: Largest connection radius sampled, in the same units as points.
    max_codensity: Largest cutoff on the k-th neighbor distance, in the same units as points.
    """
    points = np.array(points, dtype=float, copy=True)

    distances, _ = cKDTree(points).query(points, k=k + 1)
    codensity = distances[:, -1]
    radii = np.linspace(0, max_radius, 71)
    thresholds = np.linspace(0, max_codensity, 41)
    betti = np.zeros((2, len(thresholds), len(radii)), dtype=int)
    loops = np.empty((0, 2))
    for row, threshold in enumerate(thresholds):
        retained = points[codensity <= threshold]
        if not len(retained):
            continue
        h0, loops = rips_intervals(retained, max_radius)
        for dim, intervals in enumerate((h0, loops)):
            birth, death = intervals.T
            betti[dim, row] = ((birth[:, None] <= radii) & (radii < death[:, None])).sum(axis=0)

    return MPHResult(points, codensity, k, radii, thresholds, betti, loops)


def plot_mph(
    result, 
    *, 
    image=None, 
    units="px", 
    units_per_pixel=1.0, 
    title=None,
    nucleus_cmap="turbo", 
    image_alpha=0.35,
):
    """
    Render an MPHResult, optionally over an image, and return the figure.

    With an image, units_per_pixel converts the point coordinates back to pixels.
    nucleus_cmap sets the codensity colors and image_alpha fades the background.

    result: MPHResult returned by compute_mph.
    image: Optional 2D grayscale or RGB(A) image aligned with the centroids.
    units: Display label for the input coordinate units, such as "px" or "µm".
    units_per_pixel: Coordinate units per image pixel. Used to align centroids with the image.
    title: Optional figure title. By default the title includes the point count.
    nucleus_cmap: Matplotlib colormap for the centroid codensity values.
    image_alpha: Opacity of the background image, between 0 and 1.
    """
    points = result.points if image is None else result.points / units_per_pixel
    codensity, k = result.codensity, result.k
    radii, thresholds, betti = result.radii, result.thresholds, result.betti
    max_radius, max_codensity = radii[-1], thresholds[-1]
    unit = units

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle(title or f"Nucleus spatial topology · n = {len(points)}")
    image_ax, barcode_ax, *heat_axes = axes.flat
    if image is not None:
        image_ax.imshow(image, origin="upper", alpha=image_alpha)
    dots = image_ax.scatter(*points.T, c=codensity, cmap=nucleus_cmap, s=24,
                            edgecolors="black", linewidths=0.45)
    fig.colorbar(dots, ax=image_ax, label=f"Distance to neighbor {k} ({unit})")
    image_ax.set_title("Nucleus positions and codensity")
    image_ax.set_aspect("equal")
    if image is None:
        image_ax.invert_yaxis()
    image_ax.set_axis_off()

    # Use the least restrictive codensity shown in the heatmaps.
    loops = result.loops
    if len(loops):
        for line, (birth, death) in enumerate(loops, start=1):
            barcode_ax.hlines(line, birth, min(death, max_radius), color="tab:purple")
            if np.isinf(death):
                barcode_ax.plot(max_radius, line, ">", color="tab:purple", clip_on=False)
        barcode_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        barcode_ax.text(0.5, 0.5, "No H1 intervals in this slice",
                        transform=barcode_ax.transAxes, ha="center", va="center")
        barcode_ax.set_yticks([])
    barcode_ax.set(xlim=(0, max_radius), xlabel=f"Connection radius ({unit})",
                   ylabel="Loop index", title=f"H1 barcode at codensity ≤ {max_codensity:g} {unit}")

    for dim, ax in enumerate(heat_axes):
        mesh = ax.pcolormesh(radii, thresholds, betti[dim], shading="nearest",
                             cmap="magma", vmin=0, vmax=max(1, betti[dim].max()))
        fig.colorbar(mesh, ax=ax, label="Count", ticks=MaxNLocator(integer=True))
        ax.set(xlim=(0, max_radius), ylim=(0, max_codensity),
               xlabel=f"Connection radius ({unit})", ylabel=f"Codensity threshold ({unit})",
               title=("H0 · Connected components", "H1 · Loops")[dim])
    return fig

