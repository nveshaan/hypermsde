"""Compare Euclidean and Riemannian HyperMSDE under an oracle density signal with corrupted labels.

For every dataset, a balanced binary sample (``--cap`` points, half normal, half anomalous) is drawn. At each flip
fraction p (0, increment, ..., 1) the same number of normal and anomalous labels are flipped, and the oracle density
the oracle density (1 for presumed-normal, ``--anomalous-density`` for presumed-anomalous) is given to HyperMSDE only through ``density_fn``. MSDE does not receive the
labels, so the sweep measures the effect of the density weights alone, without the label-based neighbour mask.

Three AUROCs are plotted per flip fraction:

- **MSDE movement**: the default (Euclidean) mean shift, the summed chord length each point moved.
- **Riemannian MSDE movement**: the same density, neighbours and weights, but the shift is the Riemannian mean shift
  on the sphere (``src.shift.Riemannian``: log map, weighted tangent mean, exp map) and the movement is the arc length
  (``src.metric.Geodesic``).
- **Oracle density**: the corrupted density alone as the score (low density = anomalous), i.e. 1 - p.

One PDF page per modality, one panel per dataset.

Examples
--------
    uv run python scripts/plot_oracle_density_sweep.py                       # all modalities, CLIP, seed 1, cap 5000
    uv run python scripts/plot_oracle_density_sweep.py --modality oct --increment 0.05
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.embeds import SingleEmbedsDataset  # noqa: E402
from src.hypermsde import DEFAULT_DEVICE, Component, hypermsde  # noqa: E402
from src.metric import Geodesic  # noqa: E402
from src.shift import Riemannian  # noqa: E402

MODALITIES = ("chest", "fundus", "mri", "oct")
METHODS = {  # column in the results -> (legend label, colour)
    "msde_auroc": ("MSDE movement", "tab:blue"),
    "riemannian_auroc": ("Riemannian MSDE movement", "tab:green"),
    "density_auroc": ("Oracle density", "tab:orange"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Root containing <modality>/<dataset> (default: $HMSDE_DATA or data).")
    parser.add_argument("--modality", default="all", help="Modality name, or 'all'.")
    parser.add_argument("--dataset", default=None, help="One dataset of the modality (default: every configured one).")
    parser.add_argument("--encoder", default="CLIP")
    parser.add_argument("--cap", type=int, default=5000, help="Balanced sample cap (0 = all, still balanced).")
    parser.add_argument("--seed", type=int, default=1, help="Seed for the sample cap and label corruption.")
    parser.add_argument("--sphere", type=int, default=1, choices=(1, 2, 3), help="HyperMSDE sphere mode.")
    parser.add_argument("--increment", type=float, default=0.2, help="Label-flip increment, e.g. 0.05.")
    parser.add_argument("--anomalous-density", type=float, default=0.1,
                        help="Oracle density of (presumed) anomalous samples; normal ones get 1.")
    parser.add_argument("--repeats", type=int, default=1, help="Independent corruption seeds per flip fraction.")
    parser.add_argument("--device", default="auto", help="Torch device, or 'auto'.")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--max-iters-shift", type=int, default=1000)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=None,
                        help="PDF path (default: experiments/oracle_density_sweep_<encoder>_seed<seed>_sphere<sphere>_cap<cap>_anom<anomalous-density>.pdf).")
    parser.add_argument("--results", type=Path, default=None, help="CSV path (default: the PDF path with .csv).")
    return parser.parse_args()


def resolve_device(name: str) -> str:
    return DEFAULT_DEVICE if name == "auto" else name


def configured_datasets(modality: str) -> list[str]:
    return list(OmegaConf.load(PROJECT_ROOT / "configs" / "datasets" / f"{modality}.yaml").datasets)


def balanced_binary_indices(binary: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """The same number of normal (0) and anomalous (1) samples, at most ``cap`` in total (0 = as many as possible)."""
    normal, anomalous = np.flatnonzero(binary == 0), np.flatnonzero(binary == 1)
    per_class = min(len(normal), len(anomalous))
    if cap:
        if cap < 2:
            raise ValueError("--cap must be at least 2")
        per_class = min(per_class, cap // 2)
    if per_class == 0:
        raise ValueError("dataset must contain both normal and anomalous samples")
    rng = np.random.RandomState(seed)
    return np.sort(np.concatenate([rng.permutation(normal)[:per_class], rng.permutation(anomalous)[:per_class]]))


def fractions(increment: float) -> np.ndarray:
    if not 0 < increment <= 1:
        raise ValueError("--increment must be in (0, 1].")
    steps = round(1 / increment)
    if not math.isclose(steps * increment, 1.0, abs_tol=1e-8):
        raise ValueError("--increment must divide 1 exactly, for example 0.20 or 0.05.")
    return np.linspace(0.0, 1.0, steps + 1)


def corrupted_oracle_density(binary: np.ndarray, flip_fraction: float, seed: int,
                             anomalous_density: float = 0.1) -> np.ndarray:
    """Density 1 for (presumed) normal, ``anomalous_density`` for (presumed) anomalous, after flipping matched normal/anomalous counts."""
    normal, anomalous = np.flatnonzero(binary == 0), np.flatnonzero(binary == 1)
    n_each = round(flip_fraction * min(len(normal), len(anomalous)))
    rng = np.random.RandomState(seed)
    flipped = binary.copy()
    for group in (normal, anomalous):
        chosen = rng.choice(group, size=n_each, replace=False)
        flipped[chosen] = 1 - flipped[chosen]
    return np.where(flipped == 0, 1.0, anomalous_density).astype(np.float32)


class OracleDensity(Component):
    """A fixed density, computed once."""

    static = True

    def __init__(self, density: torch.Tensor):
        super().__init__()
        self.density = density

    def __call__(self, x, density, stability, iteration, n_iters, graph, memory):
        return self.density.to(device=x.device, dtype=x.dtype), memory


def run_msde(X: torch.Tensor, density: np.ndarray, riemannian: bool, args: argparse.Namespace, device: str) -> np.ndarray:
    n = X.shape[0]
    model = hypermsde(
        k=min(args.k, n - 1), n_neighbors=min(15, n), learning_rate=args.learning_rate,
        max_iters_shift=args.max_iters_shift, chunk_size=args.chunk_size, device=device, sphere=args.sphere,
    )
    extra = {"shift_fn": Riemannian(chunk_size=args.chunk_size), "metric_fn": Geodesic()} if riemannian else {}
    _, movement, _ = model(X, dist="euclidean", density_fn=OracleDensity(torch.from_numpy(density)), **extra)
    return movement.detach().cpu().numpy()


def run_sweep(modality: str, dataset: str, data_root: Path, args: argparse.Namespace, device: str) -> list[dict]:
    data = SingleEmbedsDataset(data_root / modality / dataset, encoder=args.encoder, as_tensor=False)
    binary = (np.asarray(data.labels) != 0).astype(np.int64)
    keep = balanced_binary_indices(binary, args.cap, args.seed)
    binary = binary[keep]
    X = torch.from_numpy(np.asarray(data.embeddings[keep], dtype=np.float32))
    print(f"  balanced samples: normal={(binary == 0).sum()}, anomalous={(binary == 1).sum()}", flush=True)

    rows = []
    for p in fractions(args.increment):
        scores = {key: [] for key in METHODS}
        for repeat in range(args.repeats):
            density = corrupted_oracle_density(binary, p, args.seed + repeat, args.anomalous_density)
            scores["density_auroc"].append(roc_auc_score(binary, -density))
            scores["msde_auroc"].append(roc_auc_score(binary, run_msde(X, density, False, args, device)))
            scores["riemannian_auroc"].append(roc_auc_score(binary, run_msde(X, density, True, args, device)))
        row = {"modality": modality, "dataset": dataset, "flip_percent": 100 * p}
        for key, values in scores.items():
            row[key] = float(np.mean(values))
            row[f"{key}_std"] = float(np.std(values))
        rows.append(row)
        print(f"  flip={100 * p:5.1f}%  " + "  ".join(f"{key}={row[key]:.4f}" for key in METHODS), flush=True)
    return rows


def plot_modality_page(modality: str, rows: list[dict], args: argparse.Namespace) -> plt.Figure:
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    ncols = min(3, len(datasets))
    nrows = math.ceil(len(datasets) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(max(5 * ncols, 10), 3.6 * nrows), squeeze=False)
    for axis, dataset in zip(axes.flat, datasets):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        x = np.array([row["flip_percent"] for row in dataset_rows])
        for key, (label, color) in METHODS.items():
            mean = np.array([row[key] for row in dataset_rows])
            std = np.array([row[f"{key}_std"] for row in dataset_rows])
            axis.plot(x, mean, marker="o", linewidth=2, color=color, label=label)
            if args.repeats > 1:
                axis.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
        axis.axhline(0.5, color="0.5", linestyle="--", linewidth=1)
        axis.set(title=dataset, xlabel="Flipped labels (%)", ylabel="AUROC", ylim=(0, 1))
        axis.set_xticks(x if len(x) <= 11 else x[::2])
        axis.grid(alpha=0.3)
    for axis in list(axes.flat)[len(datasets):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), frameon=False, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle(f"{modality.upper()} / all datasets ({args.encoder}, sphere={args.sphere}, cap={args.cap}, anomalous density={args.anomalous_density:g})")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    data_root = args.data_root or Path(os.environ.get("HMSDE_DATA", "data"))
    data_root = data_root if data_root.is_absolute() else PROJECT_ROOT / data_root
    output = args.output or (PROJECT_ROOT / "experiments" /
                             f"oracle_density_sweep_{args.encoder.lower()}_seed{args.seed}_sphere{args.sphere}_cap{args.cap}_anom{args.anomalous_density:g}.pdf")
    results = args.results or output.with_suffix(".csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    results.parent.mkdir(parents=True, exist_ok=True)

    modalities = MODALITIES if args.modality == "all" else (args.modality,)
    fields = ["modality", "dataset", "flip_percent"] + [f"{key}{s}" for key in METHODS for s in ("", "_std")]
    rows_by_modality: dict[str, list[dict]] = {}
    with open(results, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for modality in modalities:
            names = [args.dataset] if args.dataset else configured_datasets(modality)
            for name in names:
                print(f"running {modality}/{name} ({args.encoder}) on {device}", flush=True)
                try:
                    rows = run_sweep(modality, name, data_root, args, device)
                except (FileNotFoundError, ValueError) as error:
                    print(f"  [skip] {error}", flush=True)
                    continue
                writer.writerows(rows)
                handle.flush()
                rows_by_modality.setdefault(modality, []).extend(rows)

    with PdfPages(output) as pdf:
        for modality, rows in rows_by_modality.items():
            fig = plot_modality_page(modality, rows, args)
            pdf.savefig(fig)
            plt.close(fig)
    n_points = sum(len(rows) for rows in rows_by_modality.values())
    print(f"saved plot: {output}\nsaved results: {results}\n"
          f"completed {n_points} sweep points across {len(rows_by_modality)} modalities")


if __name__ == "__main__":
    main()
