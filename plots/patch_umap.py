"""UMAP of the patch embeddings (+ CLS token) of one normal and one anomalous image per dataset.

One PDF per encoder, one page per dataset: the two images with their patch grid, and a single UMAP fitted on the
tokens of both. Point colour is the patch's position in the image (see the key), marker shape is normal/anomalous.

The two images are the same for every encoder. They are chosen by cosine similarity on the existing MedSigLIP image
embeddings (data/<modality>/<dataset>/MedSigLIP_embeds.npy): the image closest to the mean direction of its class.
The anomalous class is the largest one of the dataset, as a mean over several diseases may represent none of them.

DINOv3 has a CLS token (its register tokens are dropped). MedSigLIP has none: its attention-pooled output is shown
instead, labelled "pooled". That vector is computed from the last layer's patch tokens by an extra attention head, so
its position among them is only loosely meaningful.

Usage (needs the raw images and both, gated, models):
    uv run python plots/patch_umap.py
    uv run python plots/patch_umap.py --encoders DINOv3 --modalities mri --datasets BraTS2021 --layer 18
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_embeddings import choose_device, dataset_groups, load_medsiglip, unload_encoder  # noqa: E402

MODALITY_TITLES = {"chest": "Chest X-ray", "fundus": "Fundus", "mri": "MRI", "oct": "OCT"}
SELECTION_ENCODER = "MedSigLIP"
DINOV3 = "facebook/dinov3-vitl16-pretrain-lvd1689m"
IMAGE_SIZE = 448
MARKERS = {"normal": "o", "anomalous": "^"}


@dataclass
class Sample:
    path: Path
    label: int
    name: str  # class name
    similarity: float  # cosine similarity to the class mean


@dataclass
class Pair:
    modality: str
    dataset: str
    normal: Sample
    anomalous: Sample


# ---------------------------------------------------------------------------------------------------------------------
# Sample selection
# ---------------------------------------------------------------------------------------------------------------------

def class_name(subtypes: dict, label: int) -> str:
    """Folder name of a class, or a generic name where that says nothing or labels come from a CSV/JSON file."""
    for source in subtypes.values():
        if source["loader"] == "folder" and int(source["label"]) == label:
            folder = Path(source["paths"][0])
            name = folder.parent.name if folder.name == "images" else folder.name
            if name.lower() in {"yes", "no", "true", "false", "train"}:
                break
            return re.sub(r"^\d+\.\s*", "", name)  # "4.Moderate DR"
    return "normal" if label == 0 else "anomalous"


def representative(embeds: np.ndarray, labels: np.ndarray, label: int) -> tuple[int, float]:
    """Index of the image with the highest cosine similarity to the mean direction of its class."""
    indices = np.flatnonzero(labels == label)
    unit = np.asarray(embeds[indices], dtype=np.float64)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    mean = unit.mean(axis=0)
    similarity = unit @ (mean / np.linalg.norm(mean))
    best = int(similarity.argmax())
    return int(indices[best]), float(similarity[best])


def select_pairs(settings: dict, modalities: list[str], datasets: list[str] | None, data_root: Path) -> list[Pair]:
    pairs = []
    for modality in modalities:
        for name, subtypes, factory in dataset_groups(modality, settings):
            if datasets and name not in datasets:
                continue
            folder = data_root / modality / name
            labels = np.load(folder / "labels.npy")
            embeds = np.load(folder / f"{SELECTION_ENCODER}_embeds.npy", mmap_mode="r")
            images = factory(subtypes)
            # The embeddings are matched to image files by position only.
            if len(embeds) != len(labels) or not np.array_equal(labels, images.labels):
                raise RuntimeError(f"{modality}/{name}: the image files do not match the cached embeddings/labels")

            values, counts = np.unique(labels[labels != 0], return_counts=True)
            samples = []
            for label in (0, int(values[counts.argmax()])):
                index, similarity = representative(embeds, labels, label)
                samples.append(Sample(images.paths[index], label, class_name(subtypes, label), similarity))
                print(f"{modality}/{name} | {samples[-1].name} (label {label}) | cos {similarity:.4f} | "
                      f"{samples[-1].path}", flush=True)
            pairs.append(Pair(modality, name, *samples))
    if not pairs:
        raise SystemExit("No dataset matches --modalities/--datasets")
    return pairs


# ---------------------------------------------------------------------------------------------------------------------
# Encoders: image -> (patch tokens (N, d), CLS/pooled vector (d,))
# ---------------------------------------------------------------------------------------------------------------------

class DINOv3:
    global_name = "CLS"

    def __init__(self, device, settings, layer):
        from torchvision import transforms as T
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(DINOV3).to(device).eval()
        self.device, self.layer = device, layer
        self.skip = 1 + self.model.config.num_register_tokens
        # As in baselines/anoco.py, at a smaller input size.
        self.transform = T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    @torch.inference_mode()
    def __call__(self, image):
        pixels = self.transform(image).unsqueeze(0).to(self.device)
        out = self.model(pixel_values=pixels, output_hidden_states=self.layer is not None)
        tokens = out.last_hidden_state if self.layer is None else out.hidden_states[self.layer]
        return tokens[0, self.skip:], tokens[0, 0]


class MedSigLIP:
    global_name = "pooled"

    def __init__(self, device, settings, layer):
        encoder = load_medsiglip(device, settings["encoders"]["MedSigLIP"])
        self.model, self.preprocess = encoder.model.vision_model, encoder.preprocess
        self.device, self.layer = device, layer

    @torch.inference_mode()
    def __call__(self, image):
        pixels = self.preprocess(image).unsqueeze(0).to(self.device)
        out = self.model(pixel_values=pixels, output_hidden_states=self.layer is not None)
        tokens = out.last_hidden_state if self.layer is None else out.hidden_states[self.layer]
        return tokens[0], out.pooler_output[0]


ENCODERS = {"DINOv3": DINOv3, "MedSigLIP": MedSigLIP}


# ---------------------------------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------------------------------

def position_colors(grid: int) -> np.ndarray:
    """(grid, grid, 3) RGB: hue and chroma follow the offset from the image centre, at constant OKLab lightness."""
    axis = np.linspace(-0.16, 0.16, grid)
    b, a = np.meshgrid(-axis, axis, indexing="ij")
    lightness = 0.68
    l = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    linear = np.stack([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                       -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                       -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s], axis=-1).clip(0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def draw_image(axis, image: Image.Image, grid: int, title: str) -> None:
    axis.imshow(image, extent=(0, grid, grid, 0), interpolation="none")
    lines = [((k, 0), (k, grid)) for k in range(grid + 1)] + [((0, k), (grid, k)) for k in range(grid + 1)]
    axis.add_collection(LineCollection(lines, colors="white", linewidths=0.35, alpha=0.45))
    axis.set(xlim=(0, grid), ylim=(grid, 0), xticks=[], yticks=[])
    axis.set_title(title)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot_page(pdf, pair: Pair, encoder_name: str, global_name: str, images, coords, grid: int) -> None:
    """`coords`: UMAP of normal patches, normal global, anomalous patches, anomalous global, in this order."""
    figure = plt.figure(figsize=(15.5, 5.2))
    spec = figure.add_gridspec(1, 4, width_ratios=[1, 1, 1.15, 0.3], left=0.01, right=0.985, top=0.83, bottom=0.07,
                               wspace=0.06)
    title = f"{MODALITY_TITLES[pair.modality]} · {pair.dataset} · {encoder_name} ({grid}×{grid} patches)"
    figure.suptitle(title, fontsize=15, fontweight="bold", x=0.01, ha="left")

    anomaly = pair.anomalous.name
    anomaly_title = "Anomalous" if anomaly == "anomalous" else f"Anomalous: {anomaly.replace('_', ' ')}"
    draw_image(figure.add_subplot(spec[0]), images[0], grid, "Normal")
    draw_image(figure.add_subplot(spec[1]), images[1], grid, anomaly_title)

    axis = figure.add_subplot(spec[2])
    colors = position_colors(grid)
    count = grid * grid + 1
    points = np.concatenate([coords[:count - 1], coords[count:-1]])
    kinds = np.repeat([0, 1], count - 1)
    flat = np.tile(colors.reshape(-1, 3), (2, 1))
    for index, kind in enumerate(MARKERS):
        chosen = kinds == index
        axis.scatter(*points[chosen].T, c=flat[chosen], marker=MARKERS[kind], s=15, linewidths=0.25,
                     edgecolors="black" if kind == "anomalous" else "none", alpha=0.85, rasterized=True)
    middle = (coords[:, 0].min() + coords[:, 0].max()) / 2
    for kind, point, dy in zip(MARKERS, (coords[count - 1], coords[-1]), (9, -15)):
        side = 1 if point[0] < middle else -1  # label towards the middle, so that it stays inside the axes
        axis.scatter(*point, c="black", marker=MARKERS[kind], s=150, edgecolors="white", linewidths=1.5, zorder=5)
        axis.annotate(f"{global_name} ({kind})", point, xytext=(9 * side, dy), textcoords="offset points",
                      ha="left" if side > 0 else "right", fontsize=10, fontweight="bold", zorder=6,
                      bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75})
    axis.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
    axis.set_title("Joint UMAP of patch tokens")
    axis.margins(0.06)

    side = figure.add_subplot(spec[3])
    side.axis("off")
    key = side.inset_axes([0.12, 0.62, 0.88, 0.26])
    key.imshow(colors, interpolation="none")
    key.set(xticks=[], yticks=[])
    key.set_title("Patch position\nin the image", fontsize=10)
    handles = [
        Line2D([], [], ls="", marker="o", ms=6, mfc="0.6", mec="none", label="normal patch"),
        Line2D([], [], ls="", marker="^", ms=6, mfc="0.6", mec="black", mew=0.5, label="anomalous patch"),
        Line2D([], [], ls="", marker="o", ms=10, mfc="black", mec="white", label=f"{global_name}, normal"),
        Line2D([], [], ls="", marker="^", ms=10, mfc="black", mec="white", label=f"{global_name}, anomalous"),
    ]
    side.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.55), frameon=False, fontsize=9,
                handletextpad=0.2, borderaxespad=0, labelspacing=0.8)
    pdf.savefig(figure, dpi=200)
    plt.close(figure)


def plot_encoder(name: str, pairs: list[Pair], settings: dict, device, args) -> Path:
    import umap

    encoder = ENCODERS[name](device, settings, args.layer)
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / f"{name}.pdf"
    with PdfPages(output) as pdf:
        for pair in pairs:
            tokens, shown = [], []
            for sample in (pair.normal, pair.anomalous):
                image = Image.open(sample.path).convert("RGB")
                patches, pooled = encoder(image)
                tokens += [patches.float().cpu().numpy(), pooled.float().cpu().numpy()[None]]
                shown.append(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
            grid = round(len(tokens[0]) ** 0.5)
            if any(len(part) != grid * grid for part in tokens[::2]):
                raise RuntimeError(f"{name}: {len(tokens[0])} patch tokens do not form a square grid")
            coords = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist, metric="cosine",
                               random_state=args.seed, n_jobs=1).fit_transform(np.concatenate(tokens))
            plot_page(pdf, pair, name, encoder.global_name, shown, coords, grid)
            print(f"{name}: {pair.modality}/{pair.dataset}", flush=True)
    del encoder
    unload_encoder(None, device)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoders", nargs="+", choices=list(ENCODERS), default=list(ENCODERS))
    parser.add_argument("--modalities", nargs="+", choices=list(MODALITY_TITLES), default=list(MODALITY_TITLES))
    parser.add_argument("--datasets", nargs="+", help="dataset names, default all")
    parser.add_argument("--layer", type=int, help="patch tokens after this transformer block, without the final norm "
                        "(default: final output). MedSigLIP's pooled vector always comes from the final output")
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("HMSDE_DATA", PROJECT_ROOT / "data")))
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "assets" / "embeddings" / "patches")
    return parser.parse_args()


def main() -> None:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    args = parse_args()
    args.data_root = args.data_root.resolve()
    os.environ["HMSDE_DATA"] = str(args.data_root)  # the image paths of the configs are relative to it
    with initialize_config_dir(version_base=None, config_dir=str(PROJECT_ROOT / "configs")):
        settings = OmegaConf.to_container(compose("embeddings"), resolve=True)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11,
        "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    pairs = select_pairs(settings, args.modalities, args.datasets, args.data_root)
    device = choose_device(args.device)
    for name in args.encoders:
        print(f"Saved {plot_encoder(name, pairs, settings, device, args)}")


if __name__ == "__main__":
    main()
