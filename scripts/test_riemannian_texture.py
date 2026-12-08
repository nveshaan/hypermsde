"""Original (Euclidean) MSDE vs Riemannian MSDE on the MVTec AD texture classes.

Each image becomes the covariance of its DINOv2 patch tokens (after PCA), an SPD matrix. Three inputs go through
the same MSDE (the paper's settings, arXiv:2602.03293):

- orig_raw: mean-pooled DINOv2 patch tokens, Euclidean MSDE (the standard input).
- orig_spd: vech(covariance), Euclidean MSDE (same object, flat geometry).
- riem_le:  vech(logm(covariance)), the Riemannian MSDE (nonlinear mean shift, Subbarao & Meer 2009) under the
            log-Euclidean metric. Under that metric Log/Exp are differences/sums of matrix logs, so this is exact,
            and the summed displacement is the geodesic path length.

The fit set is train/good + test (unsupervised, no labels go to MSDE); metrics are on the test images.

Examples:
    python scripts/test_riemannian_texture.py --selftest
    python scripts/test_riemannian_texture.py --root "/Volumes/Eshaan APFS/delta/MVTec" --download
"""
import argparse
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_hypermsde import detection_metrics  # noqa: E402
from src import spd  # noqa: E402
from src.density import Original as OriginalDensity  # noqa: E402
from src.hypermsde import DEFAULT_DEVICE, HypersphericalMeanShiftDensityEnhancement  # noqa: E402
from src.metric import Original as OriginalMetric  # noqa: E402
from src.score import Original as OriginalScore  # noqa: E402
from src.weight import Original as OriginalWeight  # noqa: E402

TEXTURES = ("carpet", "grid", "leather", "tile", "wood")
URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/{}.tar.xz"
VARIANTS = ("orig_raw", "orig_spd", "riem_le")
IMAGE_EXTS = (".png", ".jpg", ".jpeg")


# ---------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------
def download(root: Path, classes) -> None:
    """Per-class MVTec AD archives (CC BY-NC-SA 4.0) into ``root``; classes already there are skipped."""
    root.mkdir(parents=True, exist_ok=True)
    for c in classes:
        if (root / c / "test").is_dir():
            continue
        archive = root / f"{c}.tar.xz"
        print(f"[download] {c}")
        urllib.request.urlretrieve(URL.format(c), archive)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
        archive.unlink()


def list_images(root: Path, c: str):
    """(paths, labels, is_test): train/good (0) then test/* (good 0, every defect 1)."""
    paths, labels, is_test = [], [], []
    for p in sorted((root / c / "train" / "good").iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            paths.append(p), labels.append(0), is_test.append(False)
    for d in sorted((root / c / "test").iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                paths.append(p), labels.append(int(d.name != "good")), is_test.append(True)
    return paths, np.array(labels), np.array(is_test)


# ---------------------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def encode(paths, layer: int, img_size: int, device: str, batch: int = 16) -> np.ndarray:
    """(n, p, 384) float16 DINOv2-S/14 patch tokens of hidden layer ``layer`` (no CLS)."""
    from PIL import Image
    from transformers import AutoModel

    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    for start in range(0, len(paths), batch):
        imgs = [np.asarray(Image.open(p).convert("RGB").resize((img_size, img_size), Image.BICUBIC))
                for p in paths[start:start + batch]]
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - mean) / std).to(device)
        h = model(pixel_values=x, output_hidden_states=True).hidden_states[layer]
        out.append(h[:, 1:].to("cpu", torch.float16).numpy())
    del model
    return np.concatenate(out)


def load_tokens(root: Path, c: str, paths, layer: int, img_size: int, device: str) -> np.ndarray:
    cache = root / "cache" / c / f"dinov2s_l{layer}_{img_size}.npy"   # class folders extract read-only
    if cache.exists():
        tokens = np.load(cache, mmap_mode="r")
        if len(tokens) == len(paths):
            return tokens
    cache.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tokens = encode(paths, layer, img_size, device)
    np.save(cache, tokens)
    print(f"[encode] {c}: {tokens.shape} in {time.time() - t0:.0f}s")
    return tokens


def representations(tokens: np.ndarray, pca_dim: int, ridge: float, seed: int, n_fit_patches: int = 100_000):
    """{variant: (n, D) float32} and the (n, d, d) covariances (float64)."""
    from sklearn.decomposition import PCA

    n, p, _ = tokens.shape
    rng = np.random.RandomState(seed)
    flat_idx = rng.choice(n * p, size=min(n_fit_patches, n * p), replace=False)
    sample = np.asarray(tokens.reshape(n * p, -1)[np.sort(flat_idx)], dtype=np.float32)
    pca = PCA(pca_dim, random_state=seed).fit(sample)
    proj = np.stack([pca.transform(np.asarray(t, dtype=np.float32)) for t in tokens])   # (n, p, d)
    C = spd.covariance(torch.from_numpy(proj).double(), ridge)
    feats = {
        "orig_raw": np.asarray(tokens, dtype=np.float32).mean(1),
        "orig_spd": spd.vech(C).float().numpy(),
        "riem_le": spd.vech(spd.logm(C)).float().numpy(),
    }
    return feats, C


# ---------------------------------------------------------------------------------------------------------
# MSDE (the paper's settings: configs/hypermsde.yaml footer)
# ---------------------------------------------------------------------------------------------------------
def run_msde(X: np.ndarray, device: str, k: int = 100) -> np.ndarray:
    n = len(X)
    model = HypersphericalMeanShiftDensityEnhancement(
        k=min(k, n - 1), n_neighbors=min(15, n), learning_rate=0.1, max_iters_shift=1000, shift_threshold=1e-4,
        recompute_neighbors=1, sphere=0, device=device,
    )
    _, metric, _ = model(
        torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)), dist="euclidean",
        density_fn=OriginalDensity(nbd_sample_count_threshold=70, max_iters_weight_count=4,
                                   satisfiability_proportion=0.3),
        score_fn=OriginalScore(), weight_fn=OriginalWeight(), metric_fn=OriginalMetric(),
    )
    return metric.detach().cpu().numpy()


# ---------------------------------------------------------------------------------------------------------
# Pre-tests (plan Sect. 5)
# ---------------------------------------------------------------------------------------------------------
def knn_indices(X: np.ndarray, k: int) -> np.ndarray:
    D = torch.cdist(torch.from_numpy(X).double(), torch.from_numpy(X).double())
    D.fill_diagonal_(float("inf"))
    return D.topk(k, largest=False).indices.numpy()


def pretests(feats, C, y_test, is_test, k: int = 10) -> dict:
    from sklearn.metrics import roc_auc_score

    e, r = knn_indices(feats["orig_spd"], k), knn_indices(feats["riem_le"], k)
    agreement = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(e, r)]))
    # Swelling: log det of the Euclidean mean of each point's neighbourhood vs of its log-Euclidean mean.
    logC = spd.logm(C)
    nb = torch.from_numpy(np.concatenate([np.arange(len(C))[:, None], r], axis=1))
    euc_logdet = torch.linalg.slogdet(C[nb].mean(1)).logabsdet
    le_logdet = logC[nb].mean(1).diagonal(dim1=-2, dim2=-1).sum(-1)     # log det exp(M) = tr M
    out = {"knn_agreement": agreement, "swelling_logdet": float((euc_logdet - le_logdet).mean())}
    for v, X in feats.items():
        dist = np.linalg.norm(X - X.mean(0), axis=1)
        out[f"signal_auroc/{v}"] = float(roc_auc_score(y_test, dist[is_test]))
    return out


# ---------------------------------------------------------------------------------------------------------
# Self-test of the SPD operators
# ---------------------------------------------------------------------------------------------------------
def selftest(device: str) -> None:
    torch.manual_seed(0)
    d = 6
    A = torch.randn(8, 50, d, dtype=torch.float64)
    S = spd.covariance(A, 1e-3)
    X, Y = S[:4], S[4:]
    checks = {
        "expm(logm(S)) == S": (spd.expm(spd.logm(S)) - S).abs().max().item(),
        "exp_X(log_X(Y)) == Y": (spd.exp_map(X, spd.log_map(X, Y)) - Y).abs().max().item(),
        "d(X,Y) == d(Y,X)": (spd.log_euclidean_distance(X, Y) - spd.log_euclidean_distance(Y, X)).abs().max().item(),
        "||vech|| == ||.||_F": (spd.vech(S).norm(dim=-1) - torch.linalg.matrix_norm(S)).abs().max().item(),
        "unvech(vech(S)) == S": (spd.unvech(spd.vech(S), d) - S).abs().max().item(),
    }
    # grad of d^2(., Y) at X == -2 Log_X(Y), in log (vech) coordinates, by central differences.
    lx, ly = spd.vech(spd.logm(X[0])), spd.vech(spd.logm(Y[0]))
    f = lambda v: spd.log_euclidean_distance(spd.expm(spd.unvech(v, d)), Y[0]) ** 2  # noqa: E731
    h = 1e-5
    num = torch.stack([(f(lx + h * e) - f(lx - h * e)) / (2 * h) for e in torch.eye(len(lx), dtype=lx.dtype)])
    checks["grad d^2 == -2 Log"] = (num - (-2 * (ly - lx))).abs().max().item()
    for name, err in checks.items():
        status = "ok" if err < 1e-6 else "FAIL"
        print(f"[selftest] {status:4s} {name}: max err {err:.2e}")
    assert all(err < 1e-6 for err in checks.values()), "SPD self-test failed"

    # Smoke run: random SPD clusters plus a few outliers through the same MSDE call.
    base = torch.randn(d, d, dtype=torch.float64)
    normal = spd.covariance(torch.randn(150, 50, d, dtype=torch.float64) @ base, 1e-3)
    odd = spd.covariance(torch.randn(15, 50, d, dtype=torch.float64) * torch.linspace(0.2, 3, d), 1e-3)
    C = torch.cat([normal, odd])
    y = np.r_[np.zeros(150), np.ones(15)].astype(int)
    for name, X in (("euclidean", spd.vech(C)), ("log-euclidean", spd.vech(spd.logm(C)))):
        score = run_msde(X.float().numpy(), device)
        assert np.isfinite(score).all(), f"non-finite scores ({name})"
        print(f"[smoke] {name}: auroc={detection_metrics(y, score)['auroc']:.3f}")


# ---------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------
def report(rows, out_csv: Path) -> None:
    import pandas as pd
    from scipy.stats import wilcoxon

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nPer-seed results: {out_csv}")

    for metric in ("auroc", "auprc", "p_at_n"):
        per_class = df.groupby(["class", "variant"])[metric].agg(["mean", "std"]).reset_index()
        print(f"\n### {metric.upper()} (mean ± std over seeds)\n")
        print("| class | " + " | ".join(VARIANTS) + " | Δ riem−orig_spd | Δ riem−orig_raw |")
        print("|---" * (len(VARIANTS) + 3) + "|")
        means = {}
        for c in df["class"].unique():
            cell, m = [], {}
            for v in VARIANTS:
                r = per_class[(per_class["class"] == c) & (per_class["variant"] == v)].iloc[0]
                m[v] = r["mean"]
                cell.append(f"{r['mean']:.4f} ± {0 if np.isnan(r['std']) else r['std']:.4f}")
            means[c] = m
            print(f"| {c} | " + " | ".join(cell)
                  + f" | {m['riem_le'] - m['orig_spd']:+.4f} | {m['riem_le'] - m['orig_raw']:+.4f} |")
        avg = {v: np.mean([means[c][v] for c in means]) for v in VARIANTS}
        print("| **mean** | " + " | ".join(f"**{avg[v]:.4f}**" for v in VARIANTS)
              + f" | **{avg['riem_le'] - avg['orig_spd']:+.4f}** | **{avg['riem_le'] - avg['orig_raw']:+.4f}** |")
        if len(means) >= 2:
            for ref in ("orig_spd", "orig_raw"):
                diff = np.array([means[c]["riem_le"] - means[c][ref] for c in means])
                p = wilcoxon(diff, alternative="greater").pvalue if np.any(diff != 0) else 1.0
                print(f"\nWilcoxon (one-sided, riem_le > {ref}, n={len(diff)} classes): p = {p:.4f}"
                      + (f" (smallest attainable p with n={len(diff)}: {0.5 ** len(diff):.4f})" if len(diff) < 8 else ""))

    pre_cols = [c for c in df.columns if c.startswith(("knn_agreement", "swelling", "signal_auroc"))]
    if pre_cols:
        print("\n### Pre-tests (mean over seeds)\n")
        pre = df[df["variant"] == "riem_le"].groupby("class")[pre_cols].mean()
        print(pre.to_markdown(floatfmt=".4f") if hasattr(pre, "to_markdown") else pre.to_string())
    print("\n### Runtime of MSDE (s, mean over seeds)\n")
    print(df.groupby(["class", "variant"])["seconds"].mean().unstack().round(1).to_string())


def setup_mlflow(experiment: str):
    import mlflow

    db = PROJECT_ROOT / "experiments" / "mlflow.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(PROJECT_ROOT / "experiments" / "artifacts").as_uri())
    mlflow.set_experiment(experiment)
    return mlflow


def main() -> None:
    default_root = Path(os.environ.get("HMSDE_DATA", PROJECT_ROOT / "data")).parent / "MVTec"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=default_root, help="MVTec AD root (<root>/<class>/{train,test})")
    ap.add_argument("--classes", nargs="+", default=list(TEXTURES))
    ap.add_argument("--layer", type=int, default=9, help="DINOv2-S hidden layer (0 = embeddings, 12 = last)")
    ap.add_argument("--img-size", type=int, default=448)
    ap.add_argument("--pca-dim", type=int, default=16)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "experiments" / "riemannian_texture" / "results.csv")
    ap.add_argument("--download", action="store_true", help="download missing texture classes into --root")
    ap.add_argument("--selftest", action="store_true", help="check the SPD operators and run a synthetic smoke test")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest(args.device)
        return
    if args.download:
        download(args.root, args.classes)
    mlflow = None if args.no_mlflow else setup_mlflow("riemannian_texture")

    rows = []
    for c in args.classes:
        paths, labels, is_test = list_images(args.root, c)
        tokens = load_tokens(args.root, c, paths, args.layer, args.img_size, args.device)
        y_test = labels[is_test]
        print(f"\n== {c}: n={len(paths)} (train {int((~is_test).sum())}, test {int(is_test.sum())}, "
              f"anomalies {int(labels.sum())})")
        for seed in args.seeds:
            torch.manual_seed(seed)
            feats, C = representations(tokens, args.pca_dim, args.ridge, seed)
            pre = pretests(feats, C, y_test, is_test)
            print(f"  seed {seed} pre-tests: " + " ".join(f"{k}={v:.3f}" for k, v in pre.items()))
            for v in VARIANTS:
                t0 = time.time()
                score = run_msde(feats[v], args.device, args.k)
                seconds = time.time() - t0
                m = {key: val for key, val in detection_metrics(y_test, score[is_test]).items()
                     if not key.endswith("_flipped")}
                print(f"  seed {seed} {v:9s} auroc={m['auroc']:.4f} auprc={m['auprc']:.4f} "
                      f"p@n={m['p_at_n']:.4f} ({seconds:.1f}s)")
                rows.append({"class": c, "seed": seed, "variant": v, **m, "seconds": seconds, **pre})
                if mlflow is not None:
                    with mlflow.start_run(run_name=f"mvtec-{c}-{v}-s{seed}"):
                        mlflow.log_params({"class": c, "variant": v, "seed": seed, "layer": args.layer,
                                           "img_size": args.img_size, "pca_dim": args.pca_dim, "ridge": args.ridge,
                                           "k": min(args.k, len(paths) - 1), "n_samples": len(paths),
                                           "n_test": int(is_test.sum()), "dim": feats[v].shape[1]})
                        mlflow.log_metrics({**m, "seconds": seconds,
                                            **{k.replace("/", "_"): val for k, val in pre.items()}})
    report(rows, args.out)


if __name__ == "__main__":
    main()
