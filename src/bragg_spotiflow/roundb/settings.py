"""Round B configuration, output layout and completion receipts on top of an untouched Round 7 run.

``b.a`` are the settings of Round A: labels, inputs, calibration, schedule and reference fits are read through them.
``b.s`` are the same settings with an own output folder, so the scorers of Round 7 write below ``sf-bragg-roundb``
while they still read the references of Round A.

.. code-block:: python

    b = load_roundb()
    b.a.layout.root.name, b.s.layout.root.name       # ('sf-bragg-round7', 'sf-bragg-roundb')
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import PROJECT_ROOT, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round3.settings import package_digest, utc
from bragg_spotiflow.round7 import settings as S7
from bragg_spotiflow.round7.settings import Round7Layout, Settings

DEFAULT = PROJECT_ROOT / "configs" / "roundb.yaml"
ROUND = "sf-bragg-roundb"                        # the default experiment; its name also marks the budget of the round
_MODEL = ("roundb/training.py", "roundb/arms.py", *S7.CODE["training"])
_SET = ("roundb/setmodel.py", "roundb/setloss.py", "roundb/diffusion.py", *_MODEL)
_HEAD = ("roundb/headpart.py", *S7.CODE["prepare"])
_FROZEN = ("roundb/frozen.py", "round7/predict.py", "round5/heads.py", *_HEAD)
# Source files that decide the result of a step. A change makes only the outputs of that step stale.
CODE = {
    "parents": ("roundb/parents.py", *S7.CODE["census"]),
    "head": _HEAD,
    "context": ("roundb/context.py", *_MODEL),
    "bright": ("round5/mining.py", "round5/loss.py", "round5/measure.py", *_MODEL),
    "set": _SET,
    "ranking": _FROZEN,
    "refine": ("roundb/refine.py", *_FROZEN),
    "inference": ("roundb/infer.py", *_SET, *S7.CODE["inference"]),
    "evaluation": ("roundb/evaluate.py", *S7.CODE["evaluation"]),
}


@dataclass(frozen=True)
class RoundBLayout(Round7Layout):
    """Outputs below ``root``; everything that Round A froze is read from ``parent``, the root of Round A.

    .. code-block:: python

        layout.references, layout.scores      # (.../sf-bragg-round7/references, .../sf-bragg-roundb/scores)
    """

    parent: Path = Path()

    @property
    def budget(self) -> Path:
        """One record for all Round B experiments: another experiment_id does not bring new GPU-hours."""
        return self.root.parent / f"{ROUND}-budget"

    @property
    def manifest(self) -> Path:
        return self.parent / "manifest"

    @property
    def measure(self) -> Path:
        return self.parent / "calibration"

    @property
    def references(self) -> Path:
        return self.parent / "references"

    @property
    def pairs(self) -> Path:
        return self.parent / "pairs"


@dataclass(frozen=True)
class RoundB:
    """Settings of both rounds and the Round B configuration.

    .. code-block:: python

        b.cfg["context"]["arms"], b.root
    """

    a: Settings
    s: Settings
    cfg: dict[str, Any]
    path: Path

    @property
    def root(self) -> Path:
        return self.s.layout.root

    @property
    def seeds(self) -> list[int]:
        return [int(k) for k in self.cfg["reference"]["seeds"]]

    @property
    def head(self) -> Settings:
        """Settings under which only the reserved head families may be opened; outputs go to ``head-part``."""
        layout = Round7Layout(**{f.name: getattr(self.a.layout, f.name) for f in fields(Round7Layout)})
        r7 = self.a.r7 | {"census": self.a.r7["census"] | {"open_roles": ["head"]}}
        return replace(self.a, r7=r7, layout=replace(layout, root=self.root / "head-part"))


def read_config(path: Path) -> dict[str, Any]:
    """A Round B configuration; with ``base`` its blocks replace single settings of that configuration.

    Raises
    ------
    ValueError
        If a configuration with a ``base`` has no ``experiment_id`` of its own.

    .. code-block:: python

        read_config(PROJECT_ROOT / "configs" / "roundb_mixed.yaml")["reference"]["arm"]        # 'Mixed'
    """
    own = yaml.safe_load(path.read_text())
    if "base" not in own:
        return own
    base = read_config(PROJECT_ROOT / own.pop("base"))
    if own.get("experiment_id") in (None, base["experiment_id"]):
        raise ValueError(f"{path}: a changed protocol needs an experiment_id of its own")
    return base | {k: base[k] | v if isinstance(v, dict) and k in base else v for k, v in own.items()}


def check_decisions(cfg: Mapping[str, Any]) -> None:
    """Refuse a configuration that contradicts the PI's decisions of 2026-12-28 and 2026-12-29.

    All set detectors start from the trained reference encoder. Only R1 and R3 rank candidates: R2 reads the distance to
    a fitted lattice, and a lattice fit may only describe finished results. A reference arm other than that of Round A
    is an experiment of its own with a written rationale.

    Raises
    ------
    ValueError
        If the configuration asks for another start, another scorer or an unexplained reference arm.

    .. code-block:: python

        check_decisions(cfg)
    """
    if cfg["set"]["encoder_start"] != "reference":
        raise ValueError("set.encoder_start: D0 to D3 start from the trained reference encoder (PI, 2026-12-28)")
    if list(cfg["ranking"]["arms"]) != ["R1", "R3"]:
        raise ValueError("ranking.arms: only R1 and R3; the lattice feature R2 is rejected (PI, 2026-12-28)")
    chosen = cfg["reference"]
    if chosen["arm"] is not None and (cfg["experiment_id"] == ROUND or not chosen.get("rationale")):
        raise ValueError("reference.arm: another arm than that of Round A needs its own experiment_id and a rationale")


def load_roundb(path: str | Path | None = None) -> RoundB:
    """Read ``configs/roundb.yaml`` (or ``BRAGG_ROUNDB_CONFIG``) over the Round 7 configuration.

    .. code-block:: python

        b = load_roundb()
    """
    path = Path(path or os.environ.get("BRAGG_ROUNDB_CONFIG") or DEFAULT).resolve()
    cfg = read_config(path)
    check_decisions(cfg)
    a = S7.load_settings(os.environ.get("BRAGG_ROUND7_CONFIG") or PROJECT_ROOT / cfg["round7"])
    root = a.layout.root.parent / cfg["experiment_id"]
    if root == a.layout.root:
        raise ValueError("Round B must not write into Round A")
    known = {f.name: getattr(a.layout, f.name) for f in fields(Round7Layout)}
    layout = RoundBLayout(**known | {"root": root}, parent=a.layout.root)
    return RoundB(a, replace(a, layout=layout, package=PROJECT_ROOT / "reports" / cfg["experiment_id"]), cfg, path)


def science_sha256(b: RoundB) -> str:
    """Hash of everything that defines the results: Round A's science and this configuration without resources.

    .. code-block:: python

        science_sha256(load_roundb())
    """
    own = {k: v for k, v in b.cfg.items() if k != "resources"}
    return json_sha256({"round7": S7.science_sha256(b.a), "roundb": own})


def code_digest(step: str) -> str:
    """Digest of the source files behind a step (:data:`CODE`).

    .. code-block:: python

        code_digest("set")[:12]
    """
    return package_digest(*sorted(set(CODE[step])))


def write_receipt(b: RoundB, name: str, step: str, outputs: Sequence[Path] = (),
                  record: Mapping[str, Any] | None = None, after: Sequence[str] = ()) -> dict[str, Any]:
    """Record that a unit of work finished, with the hashes of what it wrote and of the resolved plan behind it.

    ``after`` names the finished units whose outputs it read. If one of them is repeated or becomes stale, so does this.

    .. code-block:: python

        write_receipt(b, "fit-attention-s0", "context", [checkpoint], {"updates": 4008})
    """
    rec = {"name": name, "utc": utc(), "science_sha256": science_sha256(b), "step": step,
           "code_sha256": code_digest(step), "plan_sha256": plan_sha256(b) if step != "parents" else None,
           "record": dict(record or {}), "job": os.environ.get("SLURM_JOB_ID"),
           "after": {n: _outputs_sha256(b, n) for n in after},
           "outputs": {str(Path(p).relative_to(b.root)): {"sha256": sha256_file(p), "bytes": Path(p).stat().st_size}
                       for p in outputs}}
    write_json(b.s.layout.stages / f"{name}.json", rec)
    return rec


def _outputs_sha256(b: RoundB, name: str) -> str | None:
    done = receipt(b, name)
    return None if done is None else json_sha256(done["outputs"])


def receipt(b: RoundB, name: str, *, hashes: bool = False) -> dict[str, Any] | None:
    """The receipt of a finished unit, or ``None`` if it is missing, stale, or its outputs or inputs changed.

    .. code-block:: python

        if receipt(b, "fit-attention-s0") is None: ...
    """
    path = b.s.layout.stages / f"{name}.json"
    if not path.is_file():
        return None
    rec = read_json(path)
    if rec["science_sha256"] != science_sha256(b) or rec["code_sha256"] != code_digest(rec["step"]) or (
            rec["step"] != "parents" and rec["plan_sha256"] != plan_sha256(b)):
        return None
    for rel, meta in rec["outputs"].items():
        out = b.root / rel
        if not out.is_file() or out.stat().st_size != meta["bytes"] or (hashes and sha256_file(out) != meta["sha256"]):
            return None
    # A unit whose input was repeated or is gone describes something that no longer exists.
    if any(sha is None or _outputs_sha256(b, n) != sha for n, sha in rec["after"].items()):
        return None
    return rec


def plan_sha256(b: RoundB) -> str | None:
    """Identity of the resolved plan: reference arm, its checkpoints and the query count.

    .. code-block:: python

        plan_sha256(b)
    """
    path = b.root / "plan.json"
    return read_json(path)["identity_sha256"] if path.is_file() else None


__all__ = ["CODE", "ROUND", "RoundB", "RoundBLayout", "check_decisions", "code_digest", "load_roundb", "plan_sha256",
           "read_config", "receipt", "science_sha256", "utc", "write_receipt"]
