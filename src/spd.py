"""Symmetric positive definite (SPD) matrices under the log-Euclidean metric (Arsigny et al. 2006; Subbarao & Meer,
IJCV 2009, Sect. 6.4).

Under this metric ``Log_X(Y) = log Y - log X``, ``Exp_X(D) = exp(log X + D)`` and ``d(X, Y) = ||log Y - log X||_F``.
Mapping every matrix once to ``vech(log X)`` (upper triangle, off-diagonals scaled by sqrt(2), so the Euclidean
norm equals the Frobenius norm) therefore turns the nonlinear mean shift into the ordinary Euclidean one on those
vectors, exactly. Only torch is required.
"""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import torch

# Batched eigh and small matmuls run on one core; torch releases the GIL, so row chunks go to a thread pool.
WORKERS = int(os.environ.get("SPD_WORKERS", os.cpu_count() or 1))


def _chunked(fn, n, chunk_size, workers=None):
    """``fn(start, end)`` for every row chunk of ``range(n)``, in a thread pool."""
    spans = [(s, min(n, s + chunk_size)) for s in range(0, n, chunk_size)]
    workers = min(workers or WORKERS, len(spans))
    if workers <= 1:
        for span in spans:
            fn(*span)
        return
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda span: fn(*span), spans))


def covariance(tokens, ridge=1e-3, mask=None):
    """(b, d, d) covariance of the (b, p, d) tokens of each sample, plus ``ridge * tr(C) / d * I`` so it is
    positive definite. With a (b, p) boolean ``mask``, only the masked tokens of each sample are used."""
    if mask is None:
        t = tokens - tokens.mean(dim=1, keepdim=True)
        C = t.transpose(1, 2) @ t / max(tokens.shape[1] - 1, 1)
    else:
        w = mask.to(tokens.dtype)[..., None]                                   # (b, p, 1)
        count = w.sum(1, keepdim=True)                                         # (b, 1, 1)
        t = (tokens - (tokens * w).sum(1, keepdim=True) / count.clamp_min(1)) * w
        C = t.transpose(1, 2) @ t / (count - 1).clamp_min(1)
    d = C.shape[-1]
    scale = C.diagonal(dim1=-2, dim2=-1).sum(-1) / d
    return C + (ridge * scale)[:, None, None] * torch.eye(d, dtype=C.dtype, device=C.device)


def _spectral(S, fn, eps=None):
    w, V = torch.linalg.eigh(S)
    if eps is not None:
        w = w.clamp_min(eps)
    return (V * fn(w).unsqueeze(-2)) @ V.transpose(-1, -2)


def logm(S, eps=1e-12):
    """Matrix logarithm of SPD matrices (eigenvalues clamped at ``eps``)."""
    return _spectral(S, torch.log, eps)


def expm(L):
    """Matrix exponential of symmetric matrices."""
    return _spectral(L, torch.exp)


def _scale(i, j, dtype):
    one = torch.ones(i.shape, dtype=dtype, device=i.device)
    return torch.where(i == j, one, one * math.sqrt(2.0))


def vech(S):
    """(..., d(d+1)/2) upper triangles of symmetric (..., d, d) matrices, off-diagonals times sqrt(2), so
    ``vech(A) . vech(B) = <A, B>_F``."""
    d = S.shape[-1]
    i, j = torch.triu_indices(d, d, device=S.device)
    scale = _scale(i, j, S.dtype)
    return S[..., i, j] * scale


def unvech(v, d):
    """Inverse of ``vech``."""
    i, j = torch.triu_indices(d, d, device=v.device)
    scale = _scale(i, j, v.dtype)
    S = torch.zeros(*v.shape[:-1], d, d, dtype=v.dtype, device=v.device)
    S[..., i, j] = v / scale
    S[..., j, i] = v / scale
    return S


def log_map(X, Y):
    """Log-Euclidean ``Log_X(Y)`` (a symmetric matrix)."""
    return logm(Y) - logm(X)


def exp_map(X, D):
    """Log-Euclidean ``Exp_X(D)``."""
    return expm(logm(X) + D)


def log_euclidean_distance(X, Y):
    """``||log Y - log X||_F``."""
    return torch.linalg.matrix_norm(log_map(X, Y))


# ---------------------------------------------------------------------------------------------------------
# Affine-invariant metric (AIRM; Pennec et al. 2006): d(X, Y) = ||log(X^-1/2 Y X^-1/2)||_F,
# Log_X(Y) = X^1/2 log(X^-1/2 Y X^-1/2) X^1/2, Exp_X(V) = X^1/2 exp(X^-1/2 V X^-1/2) X^1/2.
# Unlike the log-Euclidean metric it is not a fixed transform of the features: the tangent space changes with X.
# ---------------------------------------------------------------------------------------------------------
def sqrt_invsqrt(S, eps=1e-12):
    """``(S^1/2, S^-1/2)`` of SPD matrices."""
    w, V = torch.linalg.eigh(S)
    w = w.clamp_min(eps)
    Vt = V.transpose(-1, -2)
    return (V * w.sqrt().unsqueeze(-2)) @ Vt, (V * w.rsqrt().unsqueeze(-2)) @ Vt


def _sym(S):
    return (S + S.transpose(-1, -2)) / 2


def airm_log(X, Y):
    """AIRM ``Log_X(Y)``."""
    s, i = sqrt_invsqrt(X)
    return _sym(s @ logm(_sym(i @ Y @ i)) @ s)


def airm_exp(X, V):
    """AIRM ``Exp_X(V)``."""
    s, i = sqrt_invsqrt(X)
    return _sym(s @ expm(_sym(i @ V @ i)) @ s)


def airm_distance(X, Y):
    """AIRM geodesic distance ``||log(X^-1/2 Y X^-1/2)||_F``."""
    _, i = sqrt_invsqrt(X)
    return torch.linalg.eigvalsh(_sym(i @ Y @ i)).clamp_min(1e-300).log().square().sum(-1).sqrt()


def airm_norm(X, V):
    """Length of the tangent vector ``V`` at ``X``: ``||X^-1/2 V X^-1/2||_F``."""
    _, i = sqrt_invsqrt(X)
    return torch.linalg.matrix_norm(i @ V @ i)


def airm_pairwise(C, chunk_size=16):
    """(n, n) AIRM distances between all pairs of the (n, d, d) SPD matrices ``C`` (diagonal exactly 0)."""
    n = C.shape[0]
    _, inv = sqrt_invsqrt(C)
    D = torch.empty((n, n), dtype=C.dtype, device=C.device)

    def rows(start, end):
        M = _sym(inv[start:end, None] @ C[None] @ inv[start:end, None])                 # (c, n, d, d)
        D[start:end] = torch.linalg.eigvalsh(M).clamp_min(1e-300).log().square().sum(-1).sqrt()

    _chunked(rows, n, chunk_size)
    D = (D + D.T) / 2                                                                    # rounding asymmetry
    D.fill_diagonal_(0.0)
    return D


@torch.no_grad()
def airm_msde(C, k=100, n_neighbors=15, n_epochs=200, learning_rate=0.1, max_iters_shift=1000,
              shift_threshold=1e-4, nbd_sample_count_threshold=70, max_iters_weight_count=4,
              satisfiability_proportion=0.3, recompute_neighbors=1, chunk_size=16):
    """The original MSDE (arXiv:2602.03293, the settings of ``configs/hypermsde.yaml``'s footer) on SPD matrices
    under the affine-invariant metric: the nonlinear mean shift of Subbarao & Meer (2009).

    Step for step as ``HypersphericalMeanShiftDensityEnhancement`` with ``density/score/weight/metric=Original``,
    with the geometry swapped:

    - fuzzy graph: built (once, by ``src.hypermsde._fuzzy_graph``) from the AIRM ``n_neighbors``-NN of the
      initial matrices; density: ``src.density.graph_density`` of that graph (static), as in ``Original``;
    - neighbours: the ``k`` AIRM-nearest others, reselected every ``recompute_neighbors`` iterations;
    - weights: the neighbours' densities, normalised per row;
    - shift: ``X_i <- Exp_{X_i}(lr * sum_j w_ij Log_{X_i}(X_j))``, computed in the whitened frame of ``X_i``;
    - metric: the geodesic length of each step, summed (the path length); the loop stops when its mean is below
      ``shift_threshold``.

    ``C`` is an (n, d, d) float64 tensor; runs on its device (eigh needs CPU or CUDA). Returns ``(scores (n,),
    n_iterations)``.
    """
    from .density import graph_density
    from .hypermsde import _fuzzy_graph

    n = C.shape[0]
    k = min(k, n - 1)
    n_neighbors = min(n_neighbors, n)
    X = _sym(C.clone())

    D = airm_pairwise(X, chunk_size)
    knn_dist, knn_idx = D.topk(n_neighbors, largest=False, dim=1)                       # self first, at 0
    rows, cols, vals = _fuzzy_graph(knn_idx, knn_dist.float(), n, n_neighbors, n_epochs)
    graph = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, size=(n, n), check_invariants=False).coalesce()
    density = graph_density(graph, nbd_sample_count_threshold, max_iters_weight_count, satisfiability_proportion,
                            chunk_size=1024).clamp_min(0.0).to(X.dtype)

    score = torch.zeros(n, dtype=X.dtype, device=X.device)
    idx = None
    iteration = 0
    for iteration in range(max_iters_shift):
        if idx is None or (recompute_neighbors and iteration % recompute_neighbors == 0):
            if iteration > 0:
                D = airm_pairwise(X, chunk_size)
            idx = D.fill_diagonal_(float("inf")).topk(k, largest=False, dim=1).indices   # never its own neighbour
        w = density[idx]
        total = w.sum(1, keepdim=True)
        w = torch.where(total > 0, w / total.clamp_min(torch.finfo(w.dtype).tiny), w)  # no weight: stays put

        sq, isq = sqrt_invsqrt(X)
        U = torch.empty_like(X)                                         # whitened mean tangent, X^-1/2 v X^-1/2

        def tangents(start, end, X=X, idx=idx, w=w, isq=isq, U=U):
            M = _sym(isq[start:end, None] @ X[idx[start:end]] @ isq[start:end, None])   # (c, k, d, d)
            U[start:end] = (w[start:end, :, None, None] * logm(M)).sum(1)

        _chunked(tangents, n, max(1, chunk_size // 4))
        step = learning_rate * U
        X = _sym(sq @ expm(step) @ sq)
        moved = torch.linalg.matrix_norm(step)                         # geodesic length of the step
        score += moved
        if moved.mean().item() < shift_threshold:
            break
    return score, iteration + 1
