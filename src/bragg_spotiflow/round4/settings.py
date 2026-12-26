"""Round 4 configuration, output layout, access guards, code digests and completion receipts.

Everything is written below ``<runs>/<experiment_id>`` and, by the export, to ``reports/<experiment_id>``. The v2 run,
the A8 run and the Round 3 run are only read. Test inputs and test labels open only after the Round 4 lock.

.. code-block:: python

    s = load_settings()
    s.layout.root.name, s.layout.round3.name       # ('sf-bragg-round4-short', 'sf-bragg-round3')
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import PROJECT_ROOT, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round3.settings import Round3Layout, package_digest, require_open, utc
from bragg_spotiflow.round3.settings import load_settings as load_round3

__all__ = ["DEFAULT_ROUND4", "Settings", "arm_spec", "code_digest", "fit_name", "load_settings", "receipt",
           "require_open", "science_sha256", "utc", "write_receipt"]

DEFAULT_ROUND4 = PROJECT_ROOT / "configs" / "round4.yaml"

# Source files that decide a result, by the step they decide. A change makes the outputs of that step stale, and only
# that step: an export fix never asks for new training.
CODE = {
    "training": ("round4/data.py", "round4/models.py", "round4/coverage.py", "round4/consistency.py",
                 "round4/assets.py", "round4/training.py", "round4/predict.py", "loss.py", "targets.py",
                 "labels.py", "decode.py", "model.py", "train.py", "inputs.py", "round2/network.py",
                 "round2/objective.py", "round3/maxima.py", "round3/batches.py", "round3/frames.py"),
    "evaluation": ("round4/froc.py", "round4/scoring.py", "round4/selection.py", "round4/evaluate.py",
                   "round4/steps.py", "round4/controls.py", "round4/lock.py", "round3/scoring.py",
                   "round3/maxima.py", "a8/scoring.py", "matching.py", "metrics.py", "round3/diagnosis.py",
                   "round2/munshi.py"),
    "export": ("round4/examples.py", "round4/export.py", "round4/recount.py"),
}


@dataclass(frozen=True)
class Round4Layout(Round3Layout):
    """Round 4 outputs under ``root``; manifest and inputs under the v2 run; M0 under the Round 3 run.

    .. code-block:: python

        layout.protocol_path     # .../sf-bragg-round4-short/protocol.json
        layout.lock_path         # .../sf-bragg-round4-short/lock/lock.json
    """

    round3: Path = Path()

    @property
    def protocol_path(self) -> Path:
        return self.root / "protocol.json"

    @property
    def m0_path(self) -> Path:
        return self.root / "m0.json"

    @property
    def parent_path(self) -> Path:
        return self.root / "parent.json"

    @property
    def selection_path(self) -> Path:
        return self.root / "selection.json"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def stages(self) -> Path:
        return self.root / "stages"

    @property
    def examples(self) -> Path:
        return self.root / "examples"


@dataclass(frozen=True)
class Settings:
    """v2, Round 3 and Round 4 configurations, the layout, the A8 run and the portable export folder.

    The attribute names ``v2``, ``r3``, ``layout`` and ``a8_root`` let the Round 3 readers of manifest, labels and raw
    planes work unchanged.

    .. code-block:: python

        s = load_settings()
        s.r4["selection"]["ap_margin"], s.v2["train"]["lr"]
    """

    v2: dict[str, Any]
    r3: dict[str, Any]
    r4: dict[str, Any]
    layout: Round4Layout
    a8_root: Path
    package: Path
    config_path: Path


def load_settings(path: str | Path | None = None) -> Settings:
    """Read ``configs/round4.yaml`` (or ``BRAGG_ROUND4_CONFIG``) over the Round 3 and v2 configurations.

    ``v2_overrides``, ``r3_overrides`` and ``package`` are used by the smoke test only.

    .. code-block:: python

        s = load_settings()
    """
    path = Path(path or os.environ.get("BRAGG_ROUND4_CONFIG") or DEFAULT_ROUND4).resolve()
    with open(path) as fh:
        r4 = yaml.safe_load(fh)
    base = load_round3(PROJECT_ROOT / r4["round3"]["config"])
    v2, r3 = base.v2, base.r3
    for block, values in (r4.get("v2_overrides") or {}).items():
        v2[block] |= values
    for block, values in (r4.get("r3_overrides") or {}).items():
        r3[block] |= values
    runs = Path(v2["paths"]["runs_root"])
    layout = Round4Layout(runs / r4["experiment_id"], PROJECT_ROOT, runs / r3["source"]["experiment_id"],
                          runs / r4["round3"]["experiment_id"])
    a8_root = runs / r3["a8"]["experiment_id"]
    if layout.root in (layout.source, layout.round3, a8_root):
        raise ValueError("Round 4 must not write into an earlier run")
    package = Path(r4.get("package") or PROJECT_ROOT / "reports" / r4["experiment_id"])
    return Settings(v2, r3, r4, layout, a8_root, package, path)


def arm_spec(s: Settings, arm: str, parent: str | None = None) -> dict[str, Any]:
    """Resolved architecture and objective of an arm; M6 and M7 add their auxiliary term to the parent ``parent``.

    .. code-block:: python

        arm_spec(s, "M5")["fusion"]                  # 'gated'
        arm_spec(s, "M7", parent="M3")["consistency"]  # True
    """
    base = {"encoder": "unet", "condition": "none", "fusion": "equal", "levels": 4, "coverage": False,
            "consistency": False}
    if arm in s.r4["arms"]:
        return base | {k: v for k, v in s.r4["arms"][arm].items() if k != "parent"} | {"arm": arm, "base": arm}
    if arm in s.r4["stage2"]:
        if parent is None:
            raise ValueError(f"{arm} needs the frozen parent")
        return arm_spec(s, parent) | s.r4["stage2"][arm] | {"arm": arm, "base": parent}
    raise ValueError(f"unknown arm {arm!r}")


def fit_name(arm: str, seed: int) -> str:
    """Folder and file stem of one fit.

    .. code-block:: python

        fit_name("M4", 1)   # 'M4-s1'
    """
    return f"{arm}-s{int(seed)}"


def unit_name(kind: str, name: str, seed: int, split: str = "validation") -> str:
    """Receipt name of one step of a fit; the screen's receipts carry their own prefix.

    .. code-block:: python

        unit_name("score", "M3", 0, "screen")     # 'screen-score-M3-s0'
    """
    return f"{'screen-' if split == 'screen' else ''}{kind}-{fit_name(name, seed)}"


def epoch_of(s: Settings, split: str) -> int:
    """Training epoch of the models evaluated on a split (``screen``, ``validation`` or ``test``).

    .. code-block:: python

        epoch_of(s, "screen"), epoch_of(s, "test")     # (2, 4)
    """
    return int(s.r4["schedule"]["screen_epochs" if split == "screen" else "confirm_epochs"])


def science_sha256(s: Settings) -> str:
    """Hash of everything that defines the experiment: the three configurations without paths and resources.

    .. code-block:: python

        science_sha256(load_settings())
    """
    v2 = {k: v for k, v in s.v2.items() if k not in ("paths", "environment") and not k.startswith("_")}
    r3 = {k: s.r3[k] for k in ("source", "a8", "strength", "min_centers_for_weighting", "decode")}
    r4 = {k: v for k, v in s.r4.items() if k not in ("resources", "package", "v2_overrides", "r3_overrides")}
    return json_sha256({"v2": v2, "round3": r3, "round4": r4})


def code_digest(step: str) -> str:
    """Digest of the source files that decide the results of one step (:data:`CODE`).

    .. code-block:: python

        code_digest("training")[:12]
    """
    return package_digest(*CODE[step])


# ---------------------------------------------------------------------------------------------------------------------
# Completion receipts
# ---------------------------------------------------------------------------------------------------------------------


def write_receipt(s: Settings, name: str, step: str, outputs: Sequence[Path] = (),
                  record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Atomically record that a unit of work finished, with the hashes of what it wrote.

    .. code-block:: python

        write_receipt(s, "validate-M1-s0", "training", [maxima_path], {"frames": 6525})
    """
    rec = {"name": name, "utc": utc(), "science_sha256": science_sha256(s), "step": step,
           "code_sha256": code_digest(step), "record": dict(record or {}),
           "outputs": {str(Path(p).relative_to(s.layout.root)): {"sha256": sha256_file(p),
                                                                 "bytes": Path(p).stat().st_size} for p in outputs}}
    write_json(s.layout.stages / f"{name}.json", rec)
    return rec


def receipt(s: Settings, name: str, *, hashes: bool = False) -> dict[str, Any] | None:
    """The receipt of a finished unit, or ``None`` if it is missing, stale or its outputs changed.

    Sizes are always checked; ``hashes`` also re-hashes every output (used before the lock and the evaluation).

    .. code-block:: python

        if receipt(s, "validate-M1-s0") is None: ...
    """
    path = s.layout.stages / f"{name}.json"
    if not path.is_file():
        return None
    rec = read_json(path)
    if rec["science_sha256"] != science_sha256(s) or rec["code_sha256"] != code_digest(rec["step"]):
        return None
    for rel, meta in rec["outputs"].items():
        out = s.layout.root / rel
        if not out.is_file() or out.stat().st_size != meta["bytes"]:
            return None
        if hashes and sha256_file(out) != meta["sha256"]:
            return None
    return rec
