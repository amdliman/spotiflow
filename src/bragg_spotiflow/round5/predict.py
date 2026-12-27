"""Label-free proposals of a detector: every maximum with refined position, local statistics and lattice distance.

One pass gives the table of the plain prediction, the decoder features at its anchors and, on request, the table of the
eight-view average. Nothing is thresholded or capped.

.. code-block:: python

    run = propose(s, model, inputs, alphas, "cuda", pool, features=True, tta=True)
    run["table"], run["features"].shape, run["tta"]
"""

from __future__ import annotations

from concurrent.futures import Executor, Future
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import read_json, sha256_file
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.maxima import concat_frames, spotiflow_maxima
from bragg_spotiflow.round4.models import build_detector
from bragg_spotiflow.round5.lattice import fit_lattice, node_distance
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.settings import Settings, fit_name
from bragg_spotiflow.round5.tta import Views, averaged

BATCH = 32
PENDING = 6                       # batches whose maps wait for the decoder
NMS_RADII = (2.0,)
ARCHITECTURE = {"encoder": "unet", "condition": "angle", "coverage": False}
_KERNELS: dict[str, Kernels] = {}


def detector_model(s: Settings, seed: int) -> torch.nn.Module:
    """The Round 5 detector at its initialization: E4's random U-Net with identity angle FiLM.

    .. code-block:: python

        detector_model(s, 0).needs_probe       # False
    """
    return build_detector(s, ARCHITECTURE, seed)


def checkpoint(s: Settings, name: str, seed: int, epoch: int) -> Path:
    """The verified weights of a detector at the end of an epoch.

    Raises
    ------
    RuntimeError
        If the checkpoint is missing or differs from its record.

    .. code-block:: python

        checkpoint(s, "B0", 0, 8)
    """
    path = s.layout.fits / fit_name(name, seed) / "epochs" / f"e{epoch:03d}.pt"
    record = path.with_suffix(".json")
    if not path.is_file() or not record.is_file() or read_json(record)["sha256"] != sha256_file(path):
        raise RuntimeError(f"{fit_name(name, seed)}: no verified checkpoint of epoch {epoch}")
    return path


def load_detector(s: Settings, name: str, seed: int, epoch: int, device: str) -> torch.nn.Module:
    """A frozen detector in evaluation mode.

    .. code-block:: python

        model = load_detector(s, "B0", 0, 8, "cuda")
    """
    model = detector_model(s, seed)
    model.load_state_dict(torch.load(checkpoint(s, name, seed, epoch), map_location="cpu",
                                     weights_only=False)["model"])
    return model.to(device).eval().requires_grad_(False)


def annotate(table: dict[str, np.ndarray], window: np.ndarray, angle: int, kernels: Kernels, cfg: dict[str, Any]
             ) -> dict[str, np.ndarray]:
    """Add I, C, their availability and the lattice distance to one frame's maxima (measured frame only).

    .. code-block:: python

        annotate(table, window, 2, kernels, s.r5["lattice"])["lattice_px"]
    """
    value = kernels.at(window, angle, table["anchor_row"], table["anchor_col"])
    points = np.column_stack([table["row"], table["col"]]).astype(np.float64)
    fit = fit_lattice(points, table["score"], cfg)
    return table | {"I": value["I"].astype(np.float32), "C": value["C"].astype(np.float32),
                    "valid_I": value["valid_I"], "valid_C": value["valid_C"],
                    "lattice_px": node_distance(fit, points).astype(np.float32)}


def _decode(job: tuple[Any, ...]) -> list[dict[str, np.ndarray]]:
    alphas, windows, logits, flows, sigma, max_offset, kernel_path, lattice = job
    if kernel_path and kernel_path not in _KERNELS:
        _KERNELS[kernel_path] = Kernels.load(Path(kernel_path))
    out = []
    for alpha, window, z, f in zip(alphas, windows, logits, flows, strict=True):
        table = spotiflow_maxima(z, f, np.zeros_like(z), geometric_mask(float(alpha)), NMS_RADII, sigma, max_offset)
        del table["u_hat"]
        out.append(annotate(table, window, int(alpha), _KERNELS[kernel_path], lattice) if kernel_path else table)
    return out


@torch.no_grad()
def propose(s: Settings, model: torch.nn.Module, inputs: np.ndarray, alphas: np.ndarray, device: str,
            pool: Executor | None, positions: np.ndarray | None = None, *, features: bool = False,
            tta: bool = False, measure: bool = True) -> dict[str, Any]:
    """Proposals of the frames ``positions`` of ``inputs``; ``frame`` numbers follow that order.

    Returns ``table``; with ``features`` the float32 decoder vectors in table order; with ``tta`` the table of the
    eight-view average and the number of pixels whose flow fell back to the identity view.

    .. code-block:: python

        propose(s, model, x, alphas, "cuda", pool)["table"]
    """
    positions = np.arange(len(inputs)) if positions is None else np.asarray(positions, np.int64)
    sigma, max_offset = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
    kernel_path = str(s.layout.measure / "kernels.npz") if measure else ""
    views = Views(device)
    waiting: list[tuple[dict[str, Any], torch.Tensor | None]] = []
    tables: dict[str, list[dict[str, np.ndarray]]] = {"table": [], "tta": []}
    vectors: list[np.ndarray] = []
    short = 0
    was = model.training
    model.eval()

    def submit(rows: np.ndarray, windows: np.ndarray, logits: torch.Tensor, flow: torch.Tensor) -> Any:
        job = (alphas[rows], windows, logits.cpu().numpy(), flow.cpu().numpy(), sigma, max_offset, kernel_path,
               s.r5["lattice"])
        return pool.submit(_decode, job) if pool else _decode(job)

    def collect() -> None:
        jobs, maps = waiting.pop(0)
        for name, job in jobs.items():
            part = job.result() if isinstance(job, Future) else job
            tables[name] += part
            if name == "table" and maps is not None:
                n = [len(t["anchor_row"]) for t in part]
                owner = torch.as_tensor(np.repeat(np.arange(len(n)), n), device=device)
                row, col = (torch.as_tensor(np.concatenate([t[k] for t in part]).astype(np.int64), device=device)
                            for k in ("anchor_row", "anchor_col"))
                vectors.append(maps[owner, :, row, col].float().cpu().numpy())

    for a in range(0, len(positions), BATCH):
        rows = positions[a:a + BATCH]
        windows = np.array(inputs[rows], np.float32)
        x = torch.from_numpy(windows)[:, None].to(device, non_blocking=True)
        angle = torch.as_tensor(alphas[rows].astype(np.float32), device=device)
        out = averaged(model, x, angle, views, float(s.r5["tta"]["min_flow_norm"]), 8 if tta else 1)
        jobs = {"table": submit(rows, windows, out["identity_logits"], out["identity_flow"])}
        if tta:
            jobs["tta"] = submit(rows, windows, out["logits"], out["flow"])
            short += out["short_flow"]
        waiting.append((jobs, out["features"] if features else None))
        while len(waiting) > PENDING:
            collect()
    while waiting:
        collect()
    model.train(was)
    result: dict[str, Any] = {"table": concat_frames(tables["table"], range(len(positions)))}
    if features:
        result["features"] = np.concatenate(vectors)
    if tta:
        result |= {"tta": concat_frames(tables["tta"], range(len(positions))), "short_flow_pixels": short}
    return result


def detect(s: Settings, model: torch.nn.Module, meas: np.ndarray, angle_mrad: float) -> pd.DataFrame:
    """Proposals of one raw measured frame from the frame and its convergence semiangle alone.

    .. code-block:: python

        detect(s, model, f["dataMeas"][:, :, t], 2.0)[["row", "col", "score"]]
    """
    inp = s.v2["inputs"]
    window = log_window(np.asarray(meas, np.float32), inp["log_offset"], inp["log_ceiling"])[None]
    device = str(next(model.parameters()).device)
    return propose(s, model, window, np.array([angle_mrad], np.float64), device, None)["table"]
