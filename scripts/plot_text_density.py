"""AUROC of text-prompt cosine similarity used as a density, for every dataset x encoder x prompt set.

The density of an image is its similarity to text prompts embedded by the encoder's own text tower. The prompts of a
set (``configs/text_density.yaml``) are averaged per side, and two densities in [0, 1] (higher = more normal) are made:

- **normal**: ``(1 + cos(image, normal prompts)) / 2``.
- **contrast**: softmax probability of the normal against the abnormal prompts, ``1 - baselines.detectors.cosine_text``.

The baseline **knn** uses no text: the default density of HyperMSDE (adaptive angular k-NN, ``src.hypermsde.Density``)
of the initial embeddings, on the same points. The anomaly score is the negated density; HyperMSDE itself is not run.
AUROCs below 0.5 are reported as they are.

Needs the image embeddings of ``scripts/generate_embeddings.py``. Prompt embeddings are cached in
``data/<modality>/<encoder>_text_density.npz`` and re-made when the prompts change.

Examples
--------
    uv run python scripts/plot_text_density.py                                   # everything
    uv run python scripts/plot_text_density.py --modality oct --encoders CLIP BiomedCLIP --prompts bare named
    uv run python scripts/plot_text_density.py --plot-only                       # redraw the PDF from the CSV
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from baselines.detectors import cosine_text  # noqa: E402
from datasets.embeds import SingleEmbedsDataset  # noqa: E402
from generate_embeddings import choose_device, load_encoder, output_tensor, text_prompts, unload_encoder  # noqa: E402
from src.hypermsde import Density, _normalise  # noqa: E402

MODALITIES = ("chest", "fundus", "mri", "oct")
ENCODERS = ("CLIP", "MedSigLIP", "BiomedCLIP", "UniMedCLIP", "MedImageInsight")
DENSITIES = {"normal": "Similarity to the normal prompts", "contrast": "Normal vs abnormal prompts"}
FIELDS = ["modality", "dataset", "encoder", "prompt", "density", "auroc", "n", "n_anomalies"]
NAMED = "named"   # the set that names the diseases
INK, MUTED = "#191919", "#666666"
AUROC_CMAP = LinearSegmentedColormap.from_list("auroc", ["#8f2020", "#dc3c3d", "#efefef", "#338ced", "#0e3d7e"])
COUNT_CMAP = LinearSegmentedColormap.from_list("count", ["#cce3fd", "#338ced", "#0e3d7e"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Root containing <modality>/<dataset> (default: $HMSDE_DATA or data).")
    parser.add_argument("--modality", default="all", choices=("all", *MODALITIES))
    parser.add_argument("--dataset", default=None, help="One dataset of --modality (default: every configured one).")
    parser.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=ENCODERS)
    parser.add_argument("--prompts", nargs="+", default=None, help="Prompt sets (default: all).")
    parser.add_argument("--device", default="auto", help="Torch device of the text encoders and the k-NN baseline.")
    parser.add_argument("--temperature", type=float, default=0.01, help="Softmax temperature of the contrast density.")
    parser.add_argument("--cap", type=int, default=None, help="Balanced sample cap per dataset (default: all samples).")
    parser.add_argument("--seed", type=int, default=42, help="Seed of the sample cap.")
    parser.add_argument("--knn-k", type=int, default=20, help="Neighbours of the baseline.")
    parser.add_argument("--knn-sphere", type=int, default=1, choices=(1, 2, 3),
                        help="Space of the baseline: unit sphere (1), mean-subtracted (2) or Frechet-centred (3).")
    parser.add_argument("--save-densities", type=Path, default=None,
                        help="Folder for the per-sample densities, <modality>/<dataset>/<encoder>.npz.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "experiments" / "text_density_auroc.pdf",
                        help="PDF path; the CSV goes next to it (default: experiments/text_density_auroc.pdf).")
    parser.add_argument("--plot-only", action="store_true", help="Redraw the PDF from the existing CSV.")
    args = parser.parse_args()
    if args.dataset and args.modality == "all":
        parser.error("--dataset needs --modality")
    return args


# ---------------------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------------------
def build_prompts(modality: str, embed_cfg: dict, density_cfg: dict) -> dict[str, dict[str, list[str]]]:
    """``{set: {"normal": [...], "abnormal": [...]}}`` for a modality, in plotting order."""
    text = embed_cfg["text"]
    name = text["class_names"][modality]
    sets = {}
    for key, sides in density_cfg["prompts"].items():
        sets[key] = {}
        for side, templates in sides.items():
            filled = [t.replace("{c}", name).replace("{d}", d)
                      for t in templates for d in density_cfg["diseases"][modality]]
            sets[key][side] = list(dict.fromkeys(filled))                    # templates without {d} repeat
    sets["ensemble"] = {s: text_prompts(name, text["states"][s], text["templates"]) for s in ("normal", "abnormal")}
    if NAMED in sets:
        sets[NAMED] = sets.pop(NAMED)                                        # last
    return sets


@torch.no_grad()
def text_embeddings(encoder_name: str, prompts: dict, data_root: Path, embed_cfg: dict, device: torch.device) -> dict:
    """``{modality: {prompt string: unit-norm embedding}}``; the encoder is loaded only if a prompt is not cached."""
    result, missing = {}, {}
    for modality, sets in prompts.items():
        wanted = list(dict.fromkeys(p for sides in sets.values() for side in sides.values() for p in side))
        path = data_root / modality / f"{encoder_name}_text_density.npz"
        cached = {}
        if path.is_file():
            with np.load(path) as stored:
                cached = dict(zip(stored["prompts"].tolist(), stored["embeddings"]))
        result[modality] = cached
        if any(p not in cached for p in wanted):
            missing[modality] = (path, wanted)
    if missing:
        print(f"loading the text encoder of {encoder_name} on {device}", flush=True)
        encoder = load_encoder(encoder_name, device, embed_cfg)
        try:
            for modality, (path, wanted) in missing.items():
                features = F.normalize(output_tensor(encoder.encode_text(wanted)).float(), dim=-1).cpu().numpy()
                if not np.isfinite(features).all():
                    raise ValueError(f"non-finite text embeddings from {encoder_name}")
                np.savez(path, prompts=np.asarray(wanted), embeddings=features)
                result[modality] = dict(zip(wanted, features))
        finally:
            unload_encoder(encoder, device)
    return result


# ---------------------------------------------------------------------------------------------------------
# Densities (higher = more normal)
# ---------------------------------------------------------------------------------------------------------
def text_densities(X: np.ndarray, normal: np.ndarray, abnormal: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    """Both text densities of the unit-norm (n, d) ``X``, from the (P, d) unit-norm prompt embeddings of each side."""
    anchor = normal.mean(0)
    anchor = anchor / np.linalg.norm(anchor)
    return {
        "normal": np.clip((1 + X @ anchor) / 2, 0, 1),
        "contrast": 1 - cosine_text(X, text=(normal, abnormal), temperature=temperature),
    }


def knn_density(X: np.ndarray, k: int, sphere: int, device: torch.device) -> np.ndarray:
    """The default density of HyperMSDE at its first iteration."""
    points, _ = _normalise(torch.from_numpy(X.astype(np.float32)).to(device), sphere)
    density, _ = Density(k=k)(points, None, None, 0, 1, None, {})
    return density.cpu().numpy()


def evaluate(modality: str, dataset: str, encoder: str, prompts: dict, text: dict, data_root: Path,
             args: argparse.Namespace, device: torch.device) -> list[dict]:
    data = SingleEmbedsDataset(data_root / modality / dataset, encoder=encoder, cap=args.cap, seed=args.seed,
                               as_tensor=False)
    y = (np.asarray(data.labels) != 0).astype(int)
    if y.min() == y.max():
        raise ValueError("needs both normal and anomalous samples")
    X = np.asarray(data.embeddings, dtype=np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)

    densities = {("", "knn"): knn_density(X, args.knn_k, args.knn_sphere, device)}
    for key, sides in prompts.items():
        normal, abnormal = (np.stack([text[p] for p in sides[s]]).astype(np.float64) for s in ("normal", "abnormal"))
        for kind, density in text_densities(X, normal, abnormal, args.temperature).items():
            densities[key, kind] = density
    if args.save_densities:
        path = args.save_densities / modality / dataset / f"{encoder}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, label=data.labels, index=data.indices,
                 **{"_".join(filter(None, key)): value for key, value in densities.items()})
    return [{"modality": modality, "dataset": dataset, "encoder": encoder, "prompt": prompt, "density": kind,
             "auroc": float(roc_auc_score(y, -density)), "n": len(y), "n_anomalies": int(y.sum())}
            for (prompt, kind), density in densities.items()]


# ---------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------
def prompt_label(key: str) -> str:
    return f"{key}*" if key == NAMED else key


def heatmap(axis, values: np.ndarray, columns: list[str], rows: list[str] | None, cmap, norm, fmt: str,
            gap_column: bool = False, gap_row: bool = False):
    """Annotated heatmap; ``gap_column`` / ``gap_row`` set the first column / row (the baseline) apart."""
    n_rows, n_cols = values.shape
    x = np.arange(n_cols) + (0.3 * (np.arange(n_cols) > 0) if gap_column else 0)
    y = np.arange(n_rows) + (0.3 * (np.arange(n_rows) > 0) if gap_row else 0)
    for i in range(n_rows):
        for j in range(n_cols):
            value = values[i, j]
            if np.isnan(value):
                axis.text(x[j] + 0.5, y[i] + 0.5, "–", ha="center", va="center", fontsize=7, color=MUTED)
                continue
            color = cmap(norm(value))
            luminance = np.dot(np.where(np.array(color[:3]) <= 0.04045, np.array(color[:3]) / 12.92,
                                        ((np.array(color[:3]) + 0.055) / 1.055) ** 2.4), [0.2126, 0.7152, 0.0722])
            axis.add_patch(plt.Rectangle((x[j], y[i]), 1, 1, facecolor=color, edgecolor="white", linewidth=1.5))
            axis.text(x[j] + 0.5, y[i] + 0.5, format(value, fmt), ha="center", va="center", fontsize=7,
                      color="white" if luminance < 0.18 else INK)
    axis.set(xlim=(0, x[-1] + 1), ylim=(y[-1] + 1, 0))
    axis.set_xticks(x + 0.5, columns, rotation=45, ha="right", rotation_mode="anchor", fontsize=8, color=MUTED)
    axis.set_yticks(y + 0.5, rows if rows is not None else [""] * n_rows, fontsize=8, color=INK)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


def add_colorbar(fig, axes, cmap, norm, label: str, **kwargs) -> None:
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, **kwargs)
    bar.set_label(label, fontsize=9, color=MUTED)
    bar.ax.tick_params(labelsize=8, length=0)
    bar.outline.set_visible(False)


def make_pdf(rows: list[dict], output: Path) -> None:
    table = {(r["dataset"], r["encoder"], r["prompt"], r["density"]): float(r["auroc"]) for r in rows}
    encoders = [e for e in ENCODERS if any(r["encoder"] == e for r in rows)]
    prompts = list(dict.fromkeys(r["prompt"] for r in rows if r["prompt"]))
    datasets = {m: list(dict.fromkeys(r["dataset"] for r in rows if r["modality"] == m)) for m in MODALITIES}
    norm = Normalize(0, 1)
    note = "knn = HyperMSDE's default density (adaptive angular k-NN), no text."
    if NAMED in prompts:
        note += "   * names the diseases, so not strictly zero-shot."

    def block(names, encoder, kind):
        return np.array([[table.get((d, encoder, "", "knn"), np.nan)]
                         + [table.get((d, encoder, p, kind), np.nan) for p in prompts] for d in names])

    with PdfPages(output) as pdf:
        for modality, names in datasets.items():
            if not names:
                continue
            width = 0.36 * (len(prompts) + 1.3)
            fig, axes = plt.subplots(2, len(encoders), squeeze=False, layout="constrained",
                                     figsize=(max(9, width * len(encoders) + 3.6), 2 * (max(0.36 * len(names), 1) + 1.1) + 1.2))
            fig.get_layout_engine().set(wspace=0.2)
            for i, (kind, title) in enumerate(DENSITIES.items()):
                for j, encoder in enumerate(encoders):
                    heatmap(axes[i, j], block(names, encoder, kind), ["knn", *map(prompt_label, prompts)],
                            [textwrap.fill(d, 30) for d in names] if j == 0 else None, AUROC_CMAP, norm, ".2f",
                            gap_column=True)
                    axes[i, j].set_title(encoder, fontsize=10, color=INK)
                axes[i, 0].set_ylabel(textwrap.fill(title, 18), fontsize=10, color=INK, labelpad=8)
            add_colorbar(fig, axes, AUROC_CMAP, norm, "AUROC (0.5 = chance)", shrink=0.6, pad=0.01, aspect=30)
            fig.suptitle(f"{modality.upper()}: AUROC of the density as an anomaly score (low density = anomalous)",
                         fontsize=13, color=INK)
            fig.supxlabel(note, fontsize=8, color=MUTED)
            pdf.savefig(fig)
            plt.close(fig)

        # Summary: mean AUROC, and the number of datasets where a prompt set beats the baseline.
        names = [d for group in datasets.values() for d in group]
        fig, axes = plt.subplots(2, 2, figsize=(11, 2 * (0.36 * (len(prompts) + 1)) + 4), layout="constrained")
        for j, (kind, title) in enumerate(DENSITIES.items()):
            blocks = np.stack([block(names, e, kind) for e in encoders])      # (encoder, dataset, knn + prompt)
            labels = ["knn", *map(prompt_label, prompts)]
            heatmap(axes[0, j], np.nanmean(blocks, axis=1).T, encoders, labels, AUROC_CMAP, norm, ".3f", gap_row=True)
            axes[0, j].set_title(f"{title}\nmean AUROC", fontsize=10, color=INK)
            wins = (blocks[:, :, 1:] > blocks[:, :, :1]).sum(1).T.astype(float)
            heatmap(axes[1, j], wins, encoders, labels[1:], COUNT_CMAP, Normalize(0, len(names)), ".0f")
            axes[1, j].set_title(f"datasets (of {len(names)}) where the prompts beat knn", fontsize=10, color=INK)
        add_colorbar(fig, axes[0], AUROC_CMAP, norm, "mean AUROC")
        add_colorbar(fig, axes[1], COUNT_CMAP, Normalize(0, len(names)), "datasets")
        fig.suptitle(f"Summary over {len(names)} dataset(s), equally weighted", fontsize=13, color=INK)
        fig.supxlabel(note, fontsize=8, color=MUTED)
        pdf.savefig(fig)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    results = args.output.with_suffix(".csv")
    if args.plot_only:
        with open(results, newline="") as handle:
            make_pdf(list(csv.DictReader(handle)), args.output)
        print(f"saved plot: {args.output}")
        return

    data_root = args.data_root or Path(os.environ.get("HMSDE_DATA", "data"))
    data_root = data_root if data_root.is_absolute() else PROJECT_ROOT / data_root
    device = choose_device(args.device)
    embed_cfg = OmegaConf.load(PROJECT_ROOT / "configs" / "embeddings.yaml")
    embed_cfg = {key: OmegaConf.to_container(embed_cfg[key], resolve=True) for key in ("text", "encoders")}
    density_cfg = OmegaConf.to_container(OmegaConf.load(PROJECT_ROOT / "configs" / "text_density.yaml"))

    modalities = MODALITIES if args.modality == "all" else (args.modality,)
    prompts = {m: build_prompts(m, embed_cfg, density_cfg) for m in modalities}
    if args.prompts:
        unknown = set(args.prompts) - set(prompts[modalities[0]])
        if unknown:
            raise SystemExit(f"unknown prompt sets {sorted(unknown)}; available: {list(prompts[modalities[0]])}")
        prompts = {m: {k: v for k, v in sets.items() if k in args.prompts} for m, sets in prompts.items()}
    names = {m: [args.dataset] if args.dataset else
             list(OmegaConf.load(PROJECT_ROOT / "configs" / "datasets" / f"{m}.yaml").datasets) for m in modalities}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    with open(results, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for encoder in args.encoders:
            text = text_embeddings(encoder, prompts, data_root, embed_cfg, device)
            for modality in modalities:
                for name in names[modality]:
                    try:
                        new = evaluate(modality, name, encoder, prompts[modality], text[modality], data_root, args, device)
                    except (FileNotFoundError, ValueError) as error:
                        print(f"[skip] {modality}/{name}/{encoder}: {error}", flush=True)
                        skipped.append(f"{modality}/{name}/{encoder}")
                        continue
                    writer.writerows(new)
                    handle.flush()
                    rows.extend(new)
                    best = max(new[1:], key=lambda r: r["auroc"])
                    print(f"{modality}/{name}/{encoder}: knn={new[0]['auroc']:.3f}  best text={best['auroc']:.3f} "
                          f"({best['prompt']}, {best['density']})", flush=True)
    if not rows:
        raise SystemExit("nothing evaluated")
    make_pdf(rows, args.output)
    print(f"saved plot: {args.output}\nsaved results: {results}\n{len(rows)} AUROCs, {len(skipped)} skipped"
          + (f": {skipped}" if skipped else ""))


if __name__ == "__main__":
    main()
