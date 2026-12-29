"""All final queries of a set detector as a proposal table in the form of Round 7.

The heatmap arms use :func:`bragg_spotiflow.round7.predict.write_proposals` unchanged.

.. code-block:: python

    write_centers(arm, load_part(b.a, "primary"), "cuda", pool, path)["kept_per_frame"]
"""

from __future__ import annotations

from concurrent.futures import Executor, Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.predict import BATCH
from bragg_spotiflow.roundb.arms import SetArm, center_tables
from bragg_spotiflow.roundb.headpart import alphas_of


def write_centers(arm: SetArm, part: Part, device: str, pool: Executor | None, path: Path) -> dict[str, Any]:
    """All final queries of a set detector on a part, as a proposal table in the form of Round 7.

    .. code-block:: python

        write_centers(arm, load_part(b.a, "primary"), "cuda", pool, path)["total"]
    """
    alphas, waiting, tables = alphas_of(part), [], []
    groups = [np.arange(a, min(a + BATCH, len(alphas))) for a in range(0, len(alphas), BATCH)]

    def read(rows: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(part.windows[rows], np.float32))[:, None]
        return x.pin_memory() if device.startswith("cuda") else x

    with ThreadPoolExecutor(2) as reader:
        ahead = [reader.submit(read, g) for g in groups[:3]]
        for k, rows in enumerate(groups):
            x = ahead.pop(0).result().to(device, non_blocking=True)
            if k + 3 < len(groups):
                ahead.append(reader.submit(read, groups[k + 3]))
            angle = torch.as_tensor(alphas[rows].astype(np.float32), device=device)
            logit, center = arm.predict(x, angle, rows.tolist())
            job = (logit.float().cpu().numpy(), center.float().cpu().numpy(), alphas[rows])
            waiting.append(pool.submit(center_tables, job) if pool else center_tables(job))
    for w in waiting:
        tables += w.result() if isinstance(w, Future) else w
    table = concat_frames(tables, range(len(alphas)))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_parquet(table, path)
    kept = (table["suppressor_2"] < 0).groupby(table["frame"]).sum()
    return {"frames": len(alphas), "total": len(table), "kept_per_frame": float(kept.sum() / len(alphas)),
            "queries": arm.queries}


__all__ = ["write_centers"]
