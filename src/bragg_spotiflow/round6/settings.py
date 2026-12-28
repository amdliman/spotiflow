"""Round 6 configuration, output layout, code digests and completion receipts.

The settings extend those of Round 5, so its readers, scorers and panel work unchanged; every output goes below
``<runs>/sf-bragg-round6``. The Round 5 run is only read.

.. code-block:: python

    s = load_settings()
    s.layout.root.name, s.r6["systems"]["MS16"][223]       # ('sf-bragg-round6', 0.05)
"""

from __future__ import annotations

import copy
import functools
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import PROJECT_ROOT, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round3.settings import package_digest, require_open, utc
from bragg_spotiflow.round5.settings import CODE as CODE5
from bragg_spotiflow.round5.settings import Round5Layout, fit_name
from bragg_spotiflow.round5.settings import Settings as Round5Settings
from bragg_spotiflow.round5.settings import load_settings as load_round5

__all__ = ["CODE", "DEFAULT_ROUND6", "Round6Layout", "Settings", "archive_settings", "code_digest", "fit_name",
           "load_settings", "receipt", "require_open", "science_sha256", "utc", "write_receipt"]

DEFAULT_ROUND6 = PROJECT_ROOT / "configs" / "round6.yaml"

_TRAINING = ("round6/grids.py", "round6/network.py", "round6/loss.py", "round6/training.py", *CODE5["training"])
_INFERENCE = ("round6/predict.py", "round4/models.py", "round5/measure.py", "inputs.py", "labels.py", "decode.py",
              "round3/maxima.py", "round3/frames.py")
_SCORING = ("round6/scoring.py", "round5/curves.py", "round5/scoring.py", "round5/measure.py", "round4/scoring.py",
            "round4/froc.py", "round3/scoring.py", "round3/diagnosis.py", "a8/scoring.py", "matching.py", "metrics.py")
# Source files that decide the result of a step. A change makes only the outputs of that step stale.
CODE = {
    "prepare": ("round6/diagnostics.py", "round6/reuse.py", *_TRAINING, *_INFERENCE),
    "training": _TRAINING,
    "inference": _INFERENCE,
    "evaluation": ("round6/evaluate.py", "round6/lock.py", *_SCORING),
    "export": ("round6/heatmaps.py", "round6/examples.py", "round6/figures.py", "round6/export.py",
               "round6/fields.py", "round6/recount.py"),
}


@dataclass(frozen=True)
class Round6Layout(Round5Layout):
    """Round 6 outputs under ``root``; ``round5`` is the read-only Round 5 run.

    .. code-block:: python

        layout.budget         # .../sf-bragg-round6-budget, shared by every run directory of this round
    """

    round5: Path = Path()

    @property
    def budget(self) -> Path:
        return self.root.parent / "sf-bragg-round6-budget"

    @property
    def diagnostics(self) -> Path:
        return self.root / "diagnostics"

    @property
    def statistics(self) -> Path:
        return self.root / "evaluation" / "statistics"

    @property
    def plan_path(self) -> Path:
        return self.root / "plan.json"


@dataclass(frozen=True)
class Settings(Round5Settings):
    """The settings of Round 5 with the Round 6 evaluation on top, and the Round 6 configuration ``r6``.

    .. code-block:: python

        s.r6["rules"]["pair_gain"], s.r5["evaluation"]["budget"]
    """

    r6: dict[str, Any]


def load_settings(path: str | Path | None = None) -> Settings:
    """Read ``configs/round6.yaml`` (or ``BRAGG_ROUND6_CONFIG``) over the earlier configurations.

    ``v2_overrides``, ``package`` and ``smoke`` are used by the miniature run only.

    .. code-block:: python

        s = load_settings()
    """
    path = Path(path or os.environ.get("BRAGG_ROUND6_CONFIG") or DEFAULT_ROUND6).resolve()
    with open(path) as fh:
        r6 = yaml.safe_load(fh)
    base = load_round5(PROJECT_ROOT / r6["round5"]["config"])
    v2, r4, r5 = base.v2, base.r4, copy.deepcopy(base.r5)
    for block, values in (r6.get("v2_overrides") or {}).items():
        v2[block] |= values
    # Scoring, examples and calibration of the earlier rounds read their settings from these two places.
    r5["evaluation"] = r5["evaluation"] | r6["evaluation"]
    r5["examples"] = r5["examples"] | r6["examples"]
    r4["evaluation"] = r4["evaluation"] | r5["evaluation"]
    runs = Path(v2["paths"]["runs_root"])
    old = base.layout
    layout = Round6Layout(runs / r6["experiment_id"], PROJECT_ROOT, old.source, old.round3, old.round4,
                          runs / r6["round5"]["experiment_id"])
    if layout.root in (old.source, old.round3, old.round4, layout.round5, base.a8_root):
        raise ValueError("Round 6 must not write into an earlier run")
    package = Path(r6.get("package") or PROJECT_ROOT / "reports" / r6["experiment_id"])
    return Settings(v2, base.r3, r4, r5, layout, base.a8_root, package, path, r6)


def archive_settings(s: Settings) -> Round5Settings:
    """The settings under which Round 5 ran, for reading its fits and receipts.

    .. code-block:: python

        archive_settings(s).layout.fits       # .../sf-bragg-round5/fits
    """
    return load_round5(PROJECT_ROOT / s.r6["round5"]["config"])


def science_sha256(s: Settings) -> str:
    """Hash of everything that defines the experiment: the configurations without paths and resources.

    .. code-block:: python

        science_sha256(load_settings())
    """
    v2 = {k: v for k, v in s.v2.items() if k not in ("paths", "environment") and not k.startswith("_")}
    r5 = {k: s.r5[k] for k in ("inner_split", "measurement", "evaluation", "examples")}
    r6 = {k: v for k, v in s.r6.items() if k not in ("resources", "package", "v2_overrides", "smoke")}
    return json_sha256({"v2": v2, "round3": {k: s.r3[k] for k in ("source", "a8", "decode")},
                        "conditioning": s.r4["conditioning"], "round5": r5, "round6": _text_keys(r6)})


def _text_keys(value: Any) -> Any:
    """Mappings with text keys: the grid sides are integers in the YAML file."""
    if isinstance(value, Mapping):
        return {str(k): _text_keys(v) for k, v in value.items()}
    return [_text_keys(v) for v in value] if isinstance(value, (list, tuple)) else value


@functools.lru_cache(maxsize=None)
def code_digest(step: str) -> str:
    """Digest of the source files that decide the results of one step (:data:`CODE`), read once per process.

    .. code-block:: python

        code_digest("training")[:12]
    """
    return package_digest(*sorted(set(CODE[step])))


def write_receipt(s: Settings, name: str, step: str, outputs: Sequence[Path] = (),
                  record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Atomically record that a unit of work finished, with the hashes of what it wrote.

    .. code-block:: python

        write_receipt(s, "inference-MS16-s0-validation", "inference", [path], {"frames": 6525})
    """
    rec = {"name": name, "utc": utc(), "science_sha256": science_sha256(s), "step": step,
           "code_sha256": code_digest(step), "record": dict(record or {}),
           "outputs": {str(Path(p).relative_to(s.layout.root)): {"sha256": sha256_file(p),
                                                                 "bytes": Path(p).stat().st_size} for p in outputs}}
    write_json(s.layout.stages / f"{name}.json", rec)
    return rec


def receipt(s: Settings, name: str, *, hashes: bool = False) -> dict[str, Any] | None:
    """The receipt of a finished unit, or ``None`` if it is missing, stale or its outputs changed.

    Sizes are always checked; ``hashes`` also re-hashes every output.

    .. code-block:: python

        if receipt(s, "prepare") is None: ...
    """
    path = s.layout.stages / f"{name}.json"
    if not path.is_file():
        return None
    rec = read_json(path)
    if rec["science_sha256"] != science_sha256(s) or rec["code_sha256"] != code_digest(rec["step"]):
        return None
    for rel, meta in rec["outputs"].items():
        out = s.layout.root / rel
        if not out.is_file() or out.stat().st_size != meta["bytes"] or (hashes and sha256_file(out) != meta["sha256"]):
            return None
    return rec
