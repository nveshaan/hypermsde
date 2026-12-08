"""Symmetric positive definite (SPD) matrices under the log-Euclidean metric (Arsigny et al. 2006; Subbarao & Meer,
IJCV 2009, Sect. 6.4).

Under this metric ``Log_X(Y) = log Y - log X``, ``Exp_X(D) = exp(log X + D)`` and ``d(X, Y) = ||log Y - log X||_F``.
Mapping every matrix once to ``vech(log X)`` (upper triangle, off-diagonals scaled by sqrt(2), so the Euclidean
norm equals the Frobenius norm) therefore turns the nonlinear mean shift into the ordinary Euclidean one on those
vectors, exactly. Only torch is required.
"""
import math

import torch


def covariance(tokens, ridge=1e-3):
    """(b, d, d) covariance of the (b, p, d) tokens of each sample, plus ``ridge * tr(C) / d * I`` so it is
    positive definite."""
    t = tokens - tokens.mean(dim=1, keepdim=True)
    C = t.transpose(1, 2) @ t / max(tokens.shape[1] - 1, 1)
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
