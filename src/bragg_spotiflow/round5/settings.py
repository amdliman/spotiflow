"""Round 5 configuration, output layout, code digests and completion receipts.

Everything is written below ``<runs>/<experiment_id>`` and, by the export, to ``reports/<experiment_id>``. The v2, A8,
Round 3 and Round 4 runs are only read. Test inputs and test labels open only after the Round 5 lock.

.. code-block:: python

    s = load_settings()
    s.layout.root.name, s.r5["inner_split"]["head_families"]       # ('sf-bragg-round5', 67)
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import PROJECT_ROOT, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round3.settings import package_digest, require_open, utc
from bragg_spotiflow.round4.settings import Round4Layout
from bragg_spotiflow.round4.settings import load_settings as load_round4

__all__ = ["DEFAULT_ROUND5", "Round5Layout", "Settings", "code_digest", "detector_spec", "fit_name", "load_settings",
           "receipt", "require_open", "science_sha256", "utc", "write_receipt"]

DEFAULT_ROUND5 = PROJECT_ROOT / "configs" / "round5.yaml"

_SHARED = ("inputs.py", "labels.py", "decode.py", "targets.py", "round3/maxima.py", "round3/frames.py")
_SCORING = ("round5/curves.py", "round5/scoring.py", "round5/measure.py", "round4/scoring.py", "round4/froc.py",
            "round3/scoring.py", "round3/diagnosis.py", "a8/scoring.py", "matching.py", "metrics.py")
# Source files that decide the result of a step. A change makes only the outputs of that step stale.
CODE = {
    "measure": ("round5/data.py", "round5/measure.py", *_SHARED),
    "stability": ("round5/data.py", "round5/stability.py", "a8/rule.py", "a8/scoring.py", "a7.py"),
    "training": ("round5/data.py", "round5/targets.py", "round5/loss.py", "round5/mining.py", "round5/training.py",
                 "round5/measure.py", "round5/stability.py", "round4/models.py", "loss.py", "model.py", "train.py",
                 *_SHARED),
    "proposals": ("round5/predict.py", "round5/tta.py", "round5/lattice.py", "round5/measure.py", "round4/models.py",
                  *_SHARED),
    "heads": ("round5/heads.py", *_SCORING),
    "audit": ("round5/audit.py", "round5/targets.py", "round5/stability.py", *_SCORING),
    "evaluation": ("round5/audit.py", "round5/decisions.py", "round5/lock.py", "round5/evaluate.py", *_SCORING),
    "export": ("round5/examples.py", "round5/export.py", "round5/fields.py", "round5/recount.py"),
}


@dataclass(frozen=True)
class Round5Layout(Round4Layout):
    """Round 5 outputs under ``root``; ``round4`` is the read-only Round 4 run.

    .. code-block:: python

        layout.proposals      # .../sf-bragg-round5/proposals
    """

    round4: Path = Path()

    @property
    def split_path(self) -> Path:
        return self.root / "inner_split.csv"

    @property
    def measure(self) -> Path:
        return self.root / "measure"

    @property
    def stability(self) -> Path:
        return self.root / "stability"

    @property
    def audit(self) -> Path:
        return self.root / "audit"

    @property
    def proposals(self) -> Path:
        return self.root / "proposals"

    @property
    def scores(self) -> Path:
        return self.root / "scores"

    @property
    def heads(self) -> Path:
        return self.root / "heads"

    @property
    def decisions(self) -> Path:
        return self.root / "decisions"


@dataclass(frozen=True)
class Settings:
    """The v2 to Round 5 configurations, the layout, the A8 run and the portable export folder.

    ``v2``, ``r3``, ``r4``, ``layout`` and ``a8_root`` let the earlier rounds' readers and scorers work unchanged;
    ``r4["evaluation"]`` holds the Round 5 evaluation settings.

    .. code-block:: python

        s = load_settings()
        s.r5["rules"]["safeguard"], s.v2["train"]["lr"]
    """

    v2: dict[str, Any]
    r3: dict[str, Any]
    r4: dict[str, Any]
    r5: dict[str, Any]
    layout: Round5Layout
    a8_root: Path
    package: Path
    config_path: Path


def load_settings(path: str | Path | None = None) -> Settings:
    """Read ``configs/round5.yaml`` (or ``BRAGG_ROUND5_CONFIG``) over the earlier configurations.

    ``v2_overrides``, ``r3_overrides`` and ``package`` are used by the smoke test only.

    .. code-block:: python

        s = load_settings()
    """
    path = Path(path or os.environ.get("BRAGG_ROUND5_CONFIG") or DEFAULT_ROUND5).resolve()
    with open(path) as fh:
        r5 = yaml.safe_load(fh)
    base = load_round4(PROJECT_ROOT / r5["round4"]["config"])
    v2, r3, r4 = base.v2, base.r3, base.r4
    for target, key in ((v2, "v2_overrides"), (r3, "r3_overrides")):
        for block, values in (r5.get(key) or {}).items():
            target[block] |= values
    r4["evaluation"] = r4["evaluation"] | r5["evaluation"]
    r4 |= {"seeds": r5["seeds"], "angles": r5["angles"]}
    runs = Path(v2["paths"]["runs_root"])
    layout = Round5Layout(runs / r5["experiment_id"], PROJECT_ROOT, runs / r3["source"]["experiment_id"],
                          runs / r4["round3"]["experiment_id"], runs / r5["round4"]["experiment_id"])
    a8_root = runs / r3["a8"]["experiment_id"]
    if layout.root in (layout.source, layout.round3, layout.round4, a8_root):
        raise ValueError("Round 5 must not write into an earlier run")
    package = Path(r5.get("package") or PROJECT_ROOT / "reports" / r5["experiment_id"])
    return Settings(v2, r3, r4, r5, layout, a8_root, package, path)


def fit_name(name: str, seed: int) -> str:
    """File stem of a detector or ranking with its seed.

    .. code-block:: python

        fit_name("B0", 1)   # 'B0-s1'
    """
    return f"{name}-s{int(seed)}"


def detector_spec(s: Settings, name: str) -> dict[str, Any]:
    """Target width, optional penalty and parent of a detector; ``<A>+B1`` keeps the targets of ``A``.

    .. code-block:: python

        detector_spec(s, "A2+B1")["parent"]        # 'A2'
    """
    base, _, extra = name.partition("+")
    if base not in s.r5["detectors"] or (extra and extra != "B1"):
        raise ValueError(f"unknown detector {name!r}")
    spec = dict(s.r5["detectors"][base])
    if extra:
        spec |= {"penalty": s.r5["detectors"][extra]["penalty"], "parent": base}
    return {"penalty": None, "parent": None} | spec | {"name": name}


def science_sha256(s: Settings) -> str:
    """Hash of everything that defines the experiment: the configurations without paths and resources.

    .. code-block:: python

        science_sha256(load_settings())
    """
    v2 = {k: v for k, v in s.v2.items() if k not in ("paths", "environment") and not k.startswith("_")}
    r3 = {k: s.r3[k] for k in ("source", "a8", "decode")}
    r4 = {k: s.r4[k] for k in ("experiment_id", "conditioning", "evaluation")}
    r5 = {k: v for k, v in s.r5.items() if k not in ("resources", "package", "v2_overrides", "r3_overrides")}
    return json_sha256({"v2": v2, "round3": r3, "round4": r4, "round5": r5})


def code_digest(step: str) -> str:
    """Digest of the source files that decide the results of one step (:data:`CODE`).

    .. code-block:: python

        code_digest("training")[:12]
    """
    return package_digest(*sorted(set(CODE[step])))


def write_receipt(s: Settings, name: str, step: str, outputs: Sequence[Path] = (),
                  record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Atomically record that a unit of work finished, with the hashes of what it wrote.

    .. code-block:: python

        write_receipt(s, "proposals-B0-s0-validation", "proposals", [path], {"frames": 6525})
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

        if receipt(s, "measure") is None: ...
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
