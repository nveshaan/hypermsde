"""Original (Euclidean) MSDE vs Riemannian MSDE on BraTS2021 FLAIR slices (tumour = anomaly).

Each slice becomes the covariance of its DINOv2 patch tokens (after PCA) over the brain foreground, an SPD matrix.
The variants, the MSDE settings and the pre-tests are those of ``test_riemannian_texture.py``:

- orig_raw:  mean foreground DINOv2 patch token, Euclidean MSDE.
- orig_spd:  vech(covariance), Euclidean MSDE.
- riem_le:   vech(logm(covariance)), Riemannian MSDE under the log-Euclidean metric.
- riem_airm: Riemannian MSDE under the affine-invariant metric (``src.spd.airm_msde``).

Data: the 2D-slice BraTS2021 anomaly-detection split (<root>/train = normal slices, <root>/test/{normal,tumor},
<root>/test/annotation = tumour masks). Patients in train and test are disjoint.

Protocol: the affine-invariant MSDE costs O(n^2) eigen-solves per iteration, so each seed draws ``--n-fit`` slices,
stratified to keep the dataset's proportions (train-normal / test-normal / test-tumour, ~28% anomalies). MSDE runs
on that draw without labels; metrics are on its test slices, overall and per tercile of tumour area.

Examples:
    python scripts/test_riemannian_brats.py --selftest
    python scripts/test_riemannian_brats.py --root ~/Developer/delta/data/mri/BraTS2021
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_riemannian_texture import (  # noqa: E402
    DEFAULT_DEVICE, ENCODERS, GAINS, PROJECT_ROOT, VARIANTS, detection_metrics, encode, pretests, report, representations,
    run_variant, selftest as texture_selftest, setup_mlflow, spd,
)

PATCH = 14
GROUPS = ("train_normal", "test_normal", "test_tumor")
STRATA = ("all", "small", "medium", "large")
# encoder: (default layer, default image size). CLIP ViT-L/14@336 has 24 blocks; 18 is the analogue of DINOv2-S 9/12.
ENCODER_DEFAULTS = {"dinov2": (9, 448), "clip": (18, 336)}


# ---------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------
def list_slices(root: Path):
    """paths, labels, is_test, group index (into GROUPS), tumour area in pixels (0 for normal slices)."""
    from PIL import Image

    paths, labels, is_test, group, area = [], [], [], [], []
    for g, (sub, label, test) in enumerate((("train", 0, False), ("test/normal", 0, True), ("test/tumor", 1, True))):
        for p in sorted((root / sub).glob("*.png")):
            paths.append(p)
            labels.append(label)
            is_test.append(test)
            group.append(g)
            if label:
                seg = root / "test" / "annotation" / p.name.replace("_flair_", "_seg_")
                area.append(int((np.asarray(Image.open(seg).convert("L")) > 0).sum()) if seg.exists() else -1)
            else:
                area.append(0)
    if not paths:
        raise SystemExit(f"no slices under {root} (expected train/, test/normal/, test/tumor/)")
    area = np.array(area)
    if (area < 0).any():
        print(f"[data] {int((area < 0).sum())} tumour slices have no annotation; they count only in 'all'")
    return paths, np.array(labels), np.array(is_test), np.array(group), area


def foreground_masks(paths, img_size: int) -> np.ndarray:
    """(n, p) bool: a patch is foreground if >= half of its pixels are non-zero (BraTS is skull-stripped)."""
    from PIL import Image

    g = img_size // PATCH
    out = np.empty((len(paths), g * g), dtype=bool)
    for i, p in enumerate(paths):
        nz = np.asarray(Image.open(p).convert("L").resize((img_size, img_size), Image.NEAREST)) > 0
        out[i] = nz[:g * PATCH, :g * PATCH].reshape(g, PATCH, g, PATCH).mean((1, 3)).reshape(-1) >= 0.5
    return out


def load_cached(root: Path, paths, layer: int, img_size: int, device: str, encoder: str = "dinov2", chunk: int = 512):
    """Memory-mapped (n, p, D) float16 tokens and (n, p) foreground masks, cached under <root>/cache."""
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    stem = f"dinov2s_l{layer}_{img_size}" if encoder == "dinov2" else f"{encoder}_l{layer}_{img_size}"
    tok_file, mask_file = cache / f"{stem}.npy", cache / f"fg_{img_size}.npy"
    n, p = len(paths), (img_size // PATCH) ** 2
    if mask_file.exists() and len(np.load(mask_file, mmap_mode="r")) == n:
        masks = np.load(mask_file)
    else:
        masks = foreground_masks(paths, img_size)
        np.save(mask_file, masks)
    done = cache / f"{stem}.done"
    if tok_file.exists() and done.exists():
        tokens = np.load(tok_file, mmap_mode="r")
        if tokens.shape[:2] == (n, p):
            return tokens, masks
    t0 = time.time()
    tokens = np.lib.format.open_memmap(tok_file, mode="w+", dtype=np.float16, shape=(n, p, ENCODERS[encoder][1]))
    for start in range(0, n, chunk):   # stream to disk: all slices are ~5.5 GB at 448 px
        tokens[start:start + chunk] = encode(paths[start:start + chunk], layer, img_size, device, encoder=encoder)
        print(f"[encode] {min(start + chunk, n)}/{n} ({time.time() - t0:.0f}s)", flush=True)
    tokens.flush()
    done.touch()
    return np.load(tok_file, mmap_mode="r"), masks


def draw(group: np.ndarray, keep: np.ndarray, n_fit: int, seed: int) -> np.ndarray:
    """Sorted indices of a draw of ``n_fit`` kept slices, stratified by group (0 = all kept slices)."""
    pool = np.flatnonzero(keep)
    if n_fit <= 0 or n_fit >= len(pool):
        return pool
    rng = np.random.RandomState(seed)
    idx = []
    for g in range(len(GROUPS)):
        members = pool[group[pool] == g]
        idx.append(rng.choice(members, size=int(round(n_fit * len(members) / len(pool))), replace=False))
    return np.sort(np.concatenate(idx))


def strata_masks(labels, area, thresholds):
    """{stratum: bool mask over the test slices}: normal slices vs tumour slices of each area tercile."""
    normal = labels == 0
    lo, hi = thresholds
    return {"all": np.ones_like(normal), "small": normal | ((labels == 1) & (area >= 0) & (area <= lo)),
            "medium": normal | ((labels == 1) & (area > lo) & (area <= hi)), "large": normal | ((labels == 1) & (area > hi))}


# ---------------------------------------------------------------------------------------------------------
# Paired bootstrap of the AUROC gain
# ---------------------------------------------------------------------------------------------------------
def bootstrap_delta(y, a, b, n_boot: int, rng) -> np.ndarray:
    from sklearn.metrics import roc_auc_score

    out = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return np.array(out)


def selftest(device: str) -> None:
    torch.manual_seed(0)
    A = torch.randn(5, 80, 6, dtype=torch.float64)
    M = torch.rand(5, 80) > 0.4
    masked = spd.covariance(A, 1e-3, mask=M)
    ref = torch.stack([spd.covariance(a[m][None], 1e-3)[0] for a, m in zip(A, M)])
    err = (masked - ref).abs().max().item()
    print(f"[selftest] {'ok' if err < 1e-10 else 'FAIL':4s} masked covariance == covariance of the masked tokens: "
          f"max err {err:.2e}")
    assert err < 1e-10
    err = (spd.covariance(A, 1e-3, mask=torch.ones(5, 80, dtype=torch.bool)) - spd.covariance(A, 1e-3)).abs().max()
    print(f"[selftest] {'ok' if err < 1e-10 else 'FAIL':4s} all-true mask == no mask: max err {err:.2e}")
    assert err < 1e-10
    texture_selftest(device)


# ---------------------------------------------------------------------------------------------------------
def main() -> None:
    default_root = Path(os.environ.get("HMSDE_DATA", PROJECT_ROOT / "data")) / "mri" / "BraTS2021"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=default_root, help="BraTS2021 slice root (train/, test/)")
    ap.add_argument("--n-fit", type=int, default=2000, help="slices per seed (stratified); 0 = all")
    ap.add_argument("--min-fg-patches", type=int, default=32, help="drop slices with fewer foreground patches")
    ap.add_argument("--encoder", choices=sorted(ENCODER_DEFAULTS), default="dinov2")
    ap.add_argument("--layer", type=int, default=None, help="hidden layer (default: 9 for dinov2, 18 for clip)")
    ap.add_argument("--img-size", type=int, default=None, help="default: 448 for dinov2, 336 for clip")
    ap.add_argument("--pca-dim", type=int, default=16)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--out", type=Path, default=None, help="default: experiments/riemannian_brats/results[_<encoder>].csv")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest(args.device)
        return
    layer, img_size = ENCODER_DEFAULTS[args.encoder]
    args.layer = layer if args.layer is None else args.layer
    args.img_size = img_size if args.img_size is None else args.img_size
    if args.out is None:
        suffix = "" if args.encoder == "dinov2" else f"_{args.encoder}"
        args.out = PROJECT_ROOT / "experiments" / "riemannian_brats" / f"results{suffix}.csv"
    mlflow = None if args.no_mlflow else setup_mlflow("riemannian_brats")

    paths, labels, is_test, group, area = list_slices(args.root)
    tokens, masks = load_cached(args.root, paths, args.layer, args.img_size, args.device, args.encoder)
    fg = masks.sum(1)
    keep = fg >= args.min_fg_patches
    tumour_area = area[(labels == 1) & (area >= 0)]
    thresholds = tuple(np.quantile(tumour_area, [1 / 3, 2 / 3]))
    print(f"== BraTS2021 [{args.encoder} layer {args.layer} @ {args.img_size}px]: {len(paths)} slices ("
          + ", ".join(f"{g} {int((group == i).sum())}" for i, g in enumerate(GROUPS)) + ")")
    print(f"   foreground patches: median {int(np.median(fg))}/{masks.shape[1]} "
          f"({np.median(fg) / masks.shape[1]:.0%}); dropped {int((~keep).sum())} slices with < {args.min_fg_patches}")
    print(f"   tumour-area terciles (px at 208²): <= {thresholds[0]:.0f} < medium <= {thresholds[1]:.0f} < large")

    rows, deltas = [], {pair: [] for pair in GAINS}
    rng = np.random.RandomState(0)
    for seed in args.seeds:
        torch.manual_seed(seed)
        idx = draw(group, keep, args.n_fit, seed)
        t_mask = is_test[idx]
        y_test, a_test = labels[idx][t_mask], area[idx][t_mask]
        strata = strata_masks(y_test, a_test, thresholds)
        print(f"\n-- seed {seed}: n={len(idx)} (" + ", ".join(f"{g} {int((group[idx] == i).sum())}"
                                                       for i, g in enumerate(GROUPS))
              + f"), test {int(t_mask.sum())}, anomalies {int(labels[idx].sum())} ({labels[idx].mean():.0%})")
        t0 = time.time()
        feats, C = representations(np.asarray(tokens[idx]), args.pca_dim, args.ridge, seed, mask=masks[idx])
        pre = pretests(feats, C, y_test, t_mask)
        print(f"   features in {time.time() - t0:.0f}s; pre-tests: " + " ".join(f"{k}={v:.3f}" for k, v in pre.items()))
        scores = {}
        for v in args.variants:
            t0 = time.time()
            score, iterations = run_variant(v, feats, C, args.device, args.k)
            seconds = time.time() - t0
            scores[v] = score[t_mask]
            for s in STRATA:
                m = {key: val for key, val in detection_metrics(y_test[strata[s]], scores[v][strata[s]]).items()
                     if not key.endswith("_flipped")}
                rows.append({"class": f"brats/{s}", "seed": seed, "variant": v, **m, "seconds": seconds,
                             "iterations": iterations, "n_fit": len(idx), "n_test": int(strata[s].sum()), **pre})
                if s == "all":
                    print(f"   {v:9s} auroc={m['auroc']:.4f} auprc={m['auprc']:.4f} p@n={m['p_at_n']:.4f} "
                          f"({seconds:.1f}s, {iterations} it)", flush=True)
                if mlflow is not None:
                    with mlflow.start_run(run_name=f"brats-{args.encoder}-{s}-{v}-s{seed}"):
                        mlflow.log_params({"encoder": args.encoder, "stratum": s, "variant": v, "seed": seed, "layer": args.layer,
                                           "img_size": args.img_size, "pca_dim": args.pca_dim, "ridge": args.ridge,
                                           "k": min(args.k, len(idx) - 1), "n_fit": len(idx),
                                           "n_test": int(strata[s].sum())})
                        mlflow.log_metrics({**m, "seconds": seconds, "iterations": iterations,
                                            **{k.replace("/", "_"): val for k, val in pre.items()}})
        for a, b in GAINS:
            if a in scores and b in scores:
                deltas[(a, b)].append(bootstrap_delta(y_test, scores[a], scores[b], args.n_boot, rng))

    report(rows, args.out, wilcoxon_test=False)
    print(f"\n### Paired bootstrap of Δ AUROC on brats/all ({args.n_boot} resamples × {len(args.seeds)} seeds)\n")
    print("| gain | mean Δ | 95% CI | P(Δ > 0) |\n|---|---|---|---|")
    for (a, b), ds in deltas.items():
        if ds:
            d = np.concatenate(ds)
            lo, hi = np.quantile(d, [0.025, 0.975])
            print(f"| {a} − {b} | {d.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | {(d > 0).mean():.3f} |")


if __name__ == "__main__":
    main()
