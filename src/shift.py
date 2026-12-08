"""Shifts for HyperMSDE (the ``shift_fn`` of ``HypersphericalMeanShiftDensityEnhancement.forward``).

Every shift is a ``Component`` with the signature of ``src.hypermsde.Shift``:
``shift(x, x0, mean, indices, w, density, stability, h, learning_rate, iteration, n_iters, graph, memory)
-> (moved, memory)``.
"""
import torch

from .hypermsde import DEFAULT_CHUNK_SIZE, Shift


class Original(Shift):
    """The shift of the HyperMSDE paper (arXiv:2602.03293): a step of ``learning_rate`` towards the weighted mean
    of the selected neighbours, ``x + learning_rate * (mean(x) - x)``. The same as the default ``Shift``."""


class Riemannian(Shift):
    """Riemannian (nonlinear) mean shift on the unit sphere S^{d-1}.

    Every selected neighbour is mapped to the tangent space at the point by the log map,
    ``v_j = log_x(x_j) = theta_j / sin(theta_j) * (x_j - cos(theta_j) x)`` with ``theta_j = arccos(x . x_j)``; the
    weighted tangent mean ``m = sum_j w_j v_j`` (the weights ``w`` are already normalised per row) is scaled by
    ``learning_rate`` and mapped back by the exponential map, ``exp_x(v) = cos|v| x + sin|v| v / |v|``. The step
    follows the geodesic, unlike the default ``Shift``, which steps along the chord and re-normalises.

    It needs points on the unit sphere (model ``sphere`` 1, 2 or 3). ``chunk_size`` rows are handled at a time.
    """

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, static=None):
        super().__init__(static)
        self.chunk_size = chunk_size

    @torch.no_grad()
    def __call__(self, x, x0, mean, indices, w, density, stability, h, learning_rate, iteration, n_iters, graph,
                 memory):
        if not torch.allclose(x.norm(dim=1), torch.ones(x.shape[0], dtype=x.dtype, device=x.device), atol=1e-3):
            raise ValueError("the Riemannian shift needs unit-norm points (model sphere 1, 2 or 3)")
        eps = 1e-12
        moved = torch.empty_like(x)
        for start in range(0, x.shape[0], self.chunk_size):
            end = min(x.shape[0], start + self.chunk_size)
            p = x[start:end].unsqueeze(1)                                    # (c, 1, d)
            nb = x[indices[start:end]]                                       # (c, k, d)
            cos = (p * nb).sum(-1, keepdim=True).clamp(-1.0, 1.0)            # (c, k, 1)
            u = nb - cos * p                                                 # component orthogonal to x
            unorm = u.norm(dim=-1, keepdim=True)
            v = u * (torch.atan2(unorm, cos) / unorm.clamp_min(eps))         # log_x(x_j), length = angle
            step = learning_rate * (w[start:end].unsqueeze(-1) * v).sum(1)   # (c, d), in T_x S
            size = step.norm(dim=1, keepdim=True)
            p = p.squeeze(1)
            moved[start:end] = torch.cos(size) * p + torch.sin(size) * step / size.clamp_min(eps)
        return moved, memory
