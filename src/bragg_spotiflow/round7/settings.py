"""Round 7 configuration, output layout, code digests and completion receipts.

The settings extend those of Round 6, so the earlier readers, scorers and training step work unchanged on Round 7 data.
Every output goes below ``<runs>/sf-bragg-round7``; earlier runs and both archives are only read.

.. code-block:: python

    s = load_settings()
    s.layout.root.name, s.r7["training"]["pattern"]["Mixed"]       # ('sf-bragg-round7', ['U', 'Z', 'U', 'F'])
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
from bragg_spotiflow.round3.settings import package_digest, utc
from bragg_spotiflow.round6.settings import CODE as CODE6
from bragg_spotiflow.round6.settings import Round6Layout
from bragg_spotiflow.round6.settings import Settings as Round6Settings
from bragg_spotiflow.round6.settings import load_settings as load_round6

DEFAULT_ROUND7 = PROJECT_ROOT / "configs" / "round7.yaml"
KINDS = ("U", "Z", "F")
KIND_NAMES = {"U": "original", "Z": "zone", "F": "free"}
NAMESPACE = {"U": "unrotated_main", "Z": "rotated_main", "F": "rotated_main"}

_CENSUS = ("round7/settings.py", "round7/guard.py", "round7/census.py", "data.py")
_PREPARE = ("round7/integrity.py", "round7/panels.py", "round7/arrays.py", "round7/calibration.py", "round7/sampler.py",
            "round7/references.py", "round7/prepare.py", "a7.py", "labels.py", "inputs.py", "a8/rule.py",
            "a8/training_cache.py", "round5/measure.py", *_CENSUS)
_TRAINING = ("round7/sampler.py", "round7/training.py", "round7/arrays.py", *CODE6["training"])
_SCORING = ("round7/scoring.py", "round7/evaluate.py", "round7/decisions.py", "round6/scoring.py", "round5/curves.py",
            "round5/scoring.py", "round5/measure.py", "round4/scoring.py", "round4/froc.py", "round3/scoring.py",
            "round3/diagnosis.py", "a8/scoring.py", "matching.py", "metrics.py")
# Source files that decide the result of a step. A change makes only the outputs of that step stale.
CODE = {
    "census": _CENSUS,
    "prepare": _PREPARE,
    "training": _TRAINING,
    "inference": ("round7/predict.py", *CODE6["inference"]),
    "evaluation": _SCORING,
    "diagnostics": ("round7/diagnostics.py", "round7/controls.py", "round7/routing.py", "round7/post.py",
                    "round7/extensions.py", "round5/lattice.py", "round6/diagnostics.py", *_SCORING),
    "export": ("round7/tables.py", "round7/fields.py", "round7/figures.py", "round7/examples.py", "round7/answers.py",
               "round7/export.py", "round7/recount.py", "round7/reference.py"),
    # The frames of a schedule check, and its comparison.
    "extensions": ("round7/extensions.py", *_PREPARE),
    "comparison": ("round7/extensions.py", *_SCORING),
}


@dataclass(frozen=True)
class Round7Layout(Round6Layout):
    """Round 7 outputs under ``root``; ``base`` holds the two archives and ``lattice`` the lattice audit (read only).

    .. code-block:: python

        layout.budget         # .../sf-bragg-round7-budget, shared by every run directory of this round
    """

    base: Path = Path()
    lattice: Path = Path()

    @property
    def budget(self) -> Path:
        return self.root.parent / "sf-bragg-round7-budget"

    @property
    def stages(self) -> Path:
        return self.root / "receipts"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest"

    @property
    def measure(self) -> Path:                     # the name under which the Round 5 code looks for its kernels
        return self.root / "calibration"

    @property
    def accounting(self) -> Path:
        return self.root / "accounting"

    @property
    def references(self) -> Path:
        return self.root / "references"

    @property
    def pairs(self) -> Path:
        return self.root / "pairs"

    @property
    def matches(self) -> Path:
        return self.root / "matches"

    def fit_dir(self, config_id: str, seed: int) -> Path:
        return self.fits / config_id / f"seed-{int(seed)}"


@dataclass(frozen=True)
class Settings(Round6Settings):
    """The Round 6 settings with the Round 7 evaluation on top, the Round 7 configuration ``r7`` and the A8 rule.

    .. code-block:: python

        s.r7["rules"]["weak_gain"], s.rule["peak_z"]
    """

    r7: dict[str, Any]
    rule: dict[str, Any]

    def root(self, namespace: str) -> Path:
        """Folder of an archive by its namespace."""
        return self.layout.base / self.r7["data"]["roots"][namespace]


def load_settings(path: str | Path | None = None) -> Settings:
    """Read ``configs/round7.yaml`` (or ``BRAGG_ROUND7_CONFIG``) over the earlier configurations.

    ``v2_overrides``, ``package`` and ``smoke`` are used by the miniature run only.

    .. code-block:: python

        s = load_settings()
    """
    path = Path(path or os.environ.get("BRAGG_ROUND7_CONFIG") or DEFAULT_ROUND7).resolve()
    with open(path) as fh:
        r7 = yaml.safe_load(fh)
    base = load_round6(PROJECT_ROOT / r7["round6"]["config"])
    v2, r3, r4, r5 = (copy.deepcopy(x) for x in (base.v2, base.r3, base.r4, base.r5))
    for block, values in (r7.get("v2_overrides") or {}).items():
        v2[block] |= values
    r5["evaluation"] = r5["evaluation"] | r7["evaluation"]
    r4["evaluation"] = r4["evaluation"] | r5["evaluation"]
    # The seeds of the calibration samples belong to this round.
    r5["experiment_id"] = r7["experiment_id"]
    with open(PROJECT_ROOT / "configs" / "a8.yaml") as fh:
        rule = yaml.safe_load(fh)["rule"]
    runs, old = Path(v2["paths"]["runs_root"]), base.layout
    layout = Round7Layout(runs / r7["experiment_id"], PROJECT_ROOT, old.source, old.round3, old.round4, old.round5,
                          Path(os.environ.get("BRAGG_ROUND7_DATA") or r7["data"]["base"]),
                          Path(os.environ.get("BRAGG_ROUND7_LATTICE") or r7["data"]["lattice_audit"]))
    if layout.root in (old.source, old.round3, old.round4, old.round5, old.root, base.a8_root):
        raise ValueError("Round 7 must not write into an earlier run")
    package = Path(r7.get("package") or PROJECT_ROOT / "reports" / r7["experiment_id"])
    return Settings(v2, r3, r4, r5, layout, base.a8_root, package, path, base.r6, r7, rule)


def science_sha256(s: Settings) -> str:
    """Hash of everything that defines the experiment: the configurations without paths and resources.

    .. code-block:: python

        science_sha256(load_settings())
    """
    v2 = {k: v for k, v in s.v2.items() if k not in ("paths", "environment") and not k.startswith("_")}
    r5 = {k: s.r5[k] for k in ("measurement", "evaluation", "lattice", "penalty")}
    r7 = {k: v for k, v in s.r7.items() if k not in ("resources", "package", "v2_overrides", "smoke")}
    r7["data"] = {k: v for k, v in r7["data"].items() if k not in ("base", "lattice_audit")}
    return json_sha256(_text_keys({"v2": v2, "a8": s.rule, "conditioning": s.r4["conditioning"], "round5": r5,
                                   "round7": r7}))


def _text_keys(value: Any) -> Any:
    """Mappings with text keys: some keys are integers in the YAML files."""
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


def fit_name(arm: str, seed: int) -> str:
    """Name of a fit in receipts and tables.

    .. code-block:: python

        fit_name("Mixed", 1)       # 'Mixed-s1'
    """
    return f"{arm}-s{int(seed)}"


def main_fits(s: Settings) -> list[tuple[str, int]]:
    """The four fits of the primary comparison in training order: both arms of a seed, then the next seed.

    .. code-block:: python

        main_fits(s)[:2]       # [('Original', 0), ('Mixed', 0)]
    """
    return [(arm, int(k)) for k in s.r7["training"]["seeds"] for arm in s.r7["training"]["arms"]]


def write_receipt(s: Settings, name: str, step: str, outputs: Sequence[Path] = (),
                  record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Atomically record that a unit of work finished, with the hashes of what it wrote.

    .. code-block:: python

        write_receipt(s, "census", "census", [path], {"clean_parents": 346})
    """
    rec = {"name": name, "utc": utc(), "science_sha256": science_sha256(s), "step": step,
           "code_sha256": code_digest(step), "record": dict(record or {}), "job": os.environ.get("SLURM_JOB_ID"),
           "outputs": {str(Path(p).relative_to(s.layout.root)): {"sha256": sha256_file(p),
                                                                 "bytes": Path(p).stat().st_size} for p in outputs}}
    write_json(s.layout.stages / f"{name}.json", rec)
    return rec


def receipt(s: Settings, name: str, *, hashes: bool = False) -> dict[str, Any] | None:
    """The receipt of a finished unit, or ``None`` if it is missing, stale or its outputs changed.

    Sizes are always checked; ``hashes`` also re-hashes every output.

    .. code-block:: python

        if receipt(s, "census") is None: ...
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


__all__ = ["CODE", "DEFAULT_ROUND7", "KINDS", "KIND_NAMES", "NAMESPACE", "Round7Layout", "Settings", "code_digest",
           "fit_name", "load_settings", "main_fits", "receipt", "science_sha256", "utc", "write_receipt"]
