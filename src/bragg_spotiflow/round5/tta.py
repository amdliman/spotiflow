"""Eight-view averaging about the beam origin (128, 128) with exact integer remaps.

A view with orthogonal matrix ``A`` holds at pixel ``q`` the value of pixel ``p = 128 + A^-1 (q - 128)``; where ``p``
lies outside the grid the view is zero (an unmeasured pixel). Reflections move row or column 0 to 256, so those edge
pixels have fewer valid views; nothing wraps around. A predicted map returns to the original frame by reading it at
``q = 128 + A (p - 128)``, and the planar flow components turn back with ``A^-1``; the axial component is unchanged.

.. code-block:: python

    out = averaged(model, x, angle, Views("cuda"), 1e-3)
    out["logits"], out["flow"], out["identity_logits"]
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SIZE, ORIGIN = 256, 128


def matrices() -> list[np.ndarray]:
    """The identity first, then the other quarter turns and their reflections, acting on ``(row, col)``.

    .. code-block:: python

        len(matrices()), matrices()[0].tolist()       # (8, [[1, 0], [0, 1]])
    """
    turn, mirror = np.array([[0, -1], [1, 0]]), np.array([[1, 0], [0, -1]])
    out = []
    for k in range(4):
        rotation = np.linalg.matrix_power(turn, k)
        out += [rotation, rotation @ mirror]
    return out


def source_index(matrix: np.ndarray) -> np.ndarray:
    """Flat source pixel of every target pixel for ``target = 128 + matrix (source - 128)``; -1 outside.

    .. code-block:: python

        source_index(np.eye(2, dtype=int))[0, 1]       # 1
    """
    q = np.stack(np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")).reshape(2, -1) - ORIGIN
    p = matrix.T @ q + ORIGIN                          # the inverse of an orthogonal matrix is its transpose
    inside = ((p >= 0) & (p < SIZE)).all(axis=0)
    return np.where(inside, p[0] * SIZE + p[1], -1).reshape(SIZE, SIZE)


class Views:
    """Index maps of all views on a device.

    .. code-block:: python

        views = Views("cpu")
        views.restore(views.apply(x, 3), 3)[0]          # x wherever the round trip stays on the grid
    """

    def __init__(self, device: str) -> None:
        self.matrices = matrices()
        self.forward = [torch.from_numpy(source_index(m)).to(device) for m in self.matrices]
        self.backward = [torch.from_numpy(source_index(m.T)).to(device) for m in self.matrices]

    @staticmethod
    def _take(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(-2)[..., index.clamp(min=0).flatten()].reshape(x.shape)
        return torch.where(index >= 0, flat, torch.zeros_like(flat))

    def apply(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """View ``k`` of ``(..., 256, 256)`` images."""
        return self._take(x, self.forward[k])

    def restore(self, x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """A map of view ``k`` back in the original frame, and the pixels it covers."""
        return self._take(x, self.backward[k]), self.backward[k] >= 0

    def restore_flow(self, flow: torch.Tensor, k: int) -> torch.Tensor:
        """``(B, 3, 256, 256)`` flow ``(z', y', x')`` of view ``k`` in the original frame.

        .. code-block:: python

            views.restore_flow(out["flow"], 5)
        """
        back = self._take(flow, self.backward[k])
        inverse = torch.as_tensor(self.matrices[k].T.copy(), dtype=flow.dtype, device=flow.device)
        return torch.cat([back[:, :1], torch.einsum("ij,bjhw->bihw", inverse, back[:, 1:])], dim=1)


@torch.no_grad()
def averaged(model: torch.nn.Module, x: torch.Tensor, angle: torch.Tensor, views: Views, min_norm: float,
             count: int = 8) -> dict[str, Any]:
    """Average of the first ``count`` views (1 = identity only) with the identity outputs of the same pass.

    .. code-block:: python

        averaged(model, x, angle, views, 1e-3, count=1)["logits"]        # equals the identity logits
    """
    total = weight = flow_sum = None
    out: dict[str, Any] = {}
    for k in range(count):
        result, features = model(x if k == 0 else views.apply(x, k), angle, None, supervised=1)
        logits, flow = result["heatmaps"][0][:, 0].float(), result["flow"].float()
        if k == 0:
            out |= {"identity_logits": logits, "identity_flow": flow, "features": features}
            total, weight, flow_sum = logits.clone(), torch.ones_like(logits[:1]), flow.clone()
            continue
        back, valid = views.restore(logits, k)
        total += back
        weight += valid
        flow_sum += views.restore_flow(flow, k)
    if count == 1:
        return out | {"logits": out["identity_logits"], "flow": out["identity_flow"], "short_flow": 0}
    norm = flow_sum.norm(dim=1, keepdim=True) / weight[:, None]
    short = norm < min_norm
    flow = torch.where(short, out["identity_flow"], F.normalize(flow_sum, dim=1))
    return out | {"logits": total / weight, "flow": flow, "short_flow": int(short.sum())}
