"""Settings, output layout, code digests and completion receipts of the rotated detector study.

A :class:`Study` is a set of Round 7 settings whose identity, archive, roles and evaluation are replaced, so the
readers, label code, training step and scorers of the earlier rounds run on the rotated data without a change. Both
modes use it: ``compare`` (Run 1, detector-training and validation families) and ``confirm`` (Run 2, historical test
families, in an output tree of its own).

.. code-block:: python

    s = load_study()
    s.layout.root.name, sorted(s.r7["data"]["roots"])        # ('sf-bragg-rotated-r4-seed0', ['rotated_main'])
"""

from __future__ import annotations

import copy
import functools
import math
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
from bragg_spotiflow.roundb.settings import ROUND as LEDGER
from bragg_spotiflow.roundb.settings import RoundB

DEFAULT = PROJECT_ROOT / "configs" / "rotated.yaml"
MODES = ("compare", "confirm")
KINDS = ("Z", "F")
ARCHIVE = "rotated_main"                               # the only archive whose arrays may be opened
FITTED = ("spotiflow", "ordinary", "diffusion", "advanced")           # from simple to complex
CENTERS = FITTED[1:]
SHARED = "shared"                                      # the rotated-only Spotiflow from which all four continue
RAW = {k: f"{k}-raw" for k in FITTED}                  # name of the same list before the flow moves its positions
GPU_HOURS = 8.0                                        # cumulative limit of this study on the ledger of Round B
CPU_MINUTES = 60                                       # largest request for one CPU stage
SEED = 0                                               # the one training seed of the whole comparison
SCHEDULES = (*((4, further) for further in range(20, 3, -1)), (2, 4), (2, 3))     # (shared, further) passes, in order
# What the intervals mean with one training run per system. Both reports and the records of both runs say it.
ONE_SEED = ("Every system was trained once, with seed 0. All intervals describe the choice of material families for "
            "these fitted weights. How much the results vary between independent training runs is unknown.")
SAME_WEIGHTS = ("Run 2 scores the same frozen weights on other families. It cannot show whether another training seed "
                "would give the same result.")

_CENSUS = ("rotated/settings.py", "rotated/guard.py", "rotated/census.py", "round7/census.py", "round7/guard.py",
           "data.py")
_PREPARE = ("rotated/prepare.py", "rotated/integrity.py", "rotated/arrays.py", "rotated/calibration.py",
            "rotated/sampler.py", "rotated/capacity.py", "roundb/parents.py", "roundb/diffusion.py",
            "round7/integrity.py", "round7/arrays.py", "round7/panels.py", "round7/calibration.py",
            "round7/sampler.py", "round7/references.py", "round5/measure.py", "a7.py", "a8/rule.py",
            "a8/training_cache.py", "labels.py", "inputs.py", *_CENSUS)
_CENTERS = ("rotated/arms.py", "rotated/detector.py", "rotated/positions.py", "rotated/contrastive.py",
            "roundb/arms.py", "roundb/setmodel.py", "roundb/setloss.py", "roundb/diffusion.py")
_TRAINING = ("rotated/training.py", "rotated/sampler.py", *_CENTERS, *S7.CODE["training"])
_INFERENCE = ("rotated/predict.py", *_CENTERS, *S7.CODE["inference"])
_FCUNET = ("rotated/fcunet.py", "round3/fcunet_port.py", "round3/fcunet_tf.py", "round3/fcunet_checks.py",
           "round3/maxima.py", "round3/predict.py")
_SCHEDULE = ("rotated/plan.py", "rotated/timing.py")
_SCORING = ("rotated/tables.py", "rotated/scorecard.py", "rotated/decide.py", "rotated/evaluate.py", "metrics.py",
            "rotated/positions.py",
            *S7.CODE["evaluation"])
# Modules of earlier rounds that the files above import, but that no step of the study owns.
_SUPPORT = ("a8/cohort.py", "a8/settings.py", "config.py", "evaluate.py", "prepare.py", "round2/lineage.py",
            "round2/munshi.py", "round2/network.py", "round2/scoring.py", "round2/sources.py", "round2/training.py",
            "round3/fcunet.py", "round3/settings.py", "round4/data.py", "round4/settings.py", "round4/steps.py",
            "round5/predict.py", "round5/settings.py", "round6/gpu.py", "round6/settings.py", "round7/controls.py",
            "round7/prepare.py", "round7/routing.py", "round7/settings.py", "roundb/context.py", "roundb/headpart.py",
            "roundb/settings.py")
# Source files that decide the result of a step. A change makes only the outputs of that step stale. Code that only
# submits jobs or keeps the ledger is not listed: it cannot change a number, and what it may start is checked itself.
CODE = {"census": _CENSUS, "prepare": _PREPARE, "schedule": _SCHEDULE, "training": _TRAINING,
        "inference": _INFERENCE, "job": ("rotated/gpu.py", "round7/gpu.py"), "fcunet": _FCUNET, "support": _SUPPORT,
        "evaluation": _SCORING, "recount": ("rotated/recount.py", "rotated/recount_tables.py", "rotated/frozen.py",
                                            "round7/reference.py"),
        "export": ("rotated/report.py", "rotated/figures.py")}


@dataclass(frozen=True)
class RotatedLayout(Round7Layout):
    """Outputs of one mode below ``root``. All modes and experiments share the GPU ledger of Round B.

    .. code-block:: python

        layout.budget.name        # 'sf-bragg-roundb-budget'
    """

    @property
    def budget(self) -> Path:
        return self.root.parent / f"{LEDGER}-budget"

    @property
    def fcunet(self) -> Path:
        return self.root / "fcunet"

    @property
    def scored(self) -> Path:
        return self.root / "evaluation"


@dataclass(frozen=True)
class Study(Settings):
    """Round 7 settings for rotated data, the configuration ``cfg`` of the study and the mode.

    .. code-block:: python

        s.cfg["rules"]["gain"], s.mode, s.first.layout.root
    """

    cfg: dict[str, Any]
    mode: str
    catalogs: Path

    def root(self, namespace: str) -> Path:
        """Folder of an archive. ``unrotated_main`` only gives the catalog tables of parents and splits: no guard of
        the study knows that name, so no array below it can be opened."""
        return self.catalogs if namespace == "unrotated_main" else super().root(namespace)

    @property
    def seeds(self) -> list[int]:
        return [int(k) for k in self.cfg["training"]["seeds"]]

    @property
    def seed(self) -> int:
        """The one training seed; :func:`check_config` refuses any other number of seeds."""
        seed, = self.seeds
        return seed

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(self.r7["census"]["open_roles"])

    @property
    def first(self) -> Study:
        """The settings of Run 1, which holds every fit, calibration and choice that the confirmation reuses."""
        return self if self.mode == "compare" else _in_mode(self, "compare")

    @property
    def confirmation(self) -> Study:
        """The settings of Run 2. Having them opens nothing: see :func:`bragg_spotiflow.rotated.guard.authorized`."""
        return self if self.mode == "confirm" else _in_mode(self, "confirm")

    @property
    def centers(self) -> RoundB:
        """The study in the form that the decoder of Round B expects."""
        own = {k: v for k, v in self.cfg["set"].items() if k not in ("queries", "capacity", "start_check")}
        own["arms"] = {k: self.cfg["systems"][k] for k in CENTERS}
        return RoundB(self, self, {"experiment_id": self.cfg["experiment_id"], "set": own,
                                   "resources": self.cfg["resources"]}, self.config_path)


def _in_mode(s: Study, mode: str) -> Study:
    """The same study in another mode: other open roles, another output tree, the same ledger."""
    name = s.cfg["experiment_id"] + ("" if mode == "compare" else "-confirmation")
    roles = ["detector", "validation"] if mode == "compare" else [s.cfg["confirmation"]["role"]]
    r7 = s.r7 | {"census": s.r7["census"] | {"open_roles": roles}}
    package = s.package.parent / name
    return replace(s, mode=mode, r7=r7, package=package, layout=replace(s.layout, root=s.layout.root.parent / name))


def gpu_limit(hours: float) -> float:
    """A GPU limit in hours that the study allows: the whole 8 h of the ledger or less.

    Raises
    ------
    ValueError
        If it is not a number, not positive or above :data:`GPU_HOURS`.

    .. code-block:: python

        gpu_limit(6.5)        # 6.5
    """
    hours = float(hours)
    if not (math.isfinite(hours) and 0 < hours <= GPU_HOURS):
        raise ValueError(f"the GPU limit must be positive and at most {GPU_HOURS:g} GPU-hours, not {hours:g}")
    return hours


def minutes(walltime: str) -> float:
    """Minutes of a Slurm time ``HH:MM:SS``.

    .. code-block:: python

        minutes("00:45:00")        # 45.0
    """
    h, m, sec = (int(x) for x in walltime.split(":"))
    return 60 * h + m + sec / 60


def check_config(cfg: Mapping[str, Any]) -> None:
    """Refuse a configuration that contradicts the brief.

    Raises
    ------
    ValueError
        For another kind of view, a reserved role in the confirmation, a higher GPU or CPU limit, other matching radii,
        other angles in the probe decision, another clock length, another training seed or other schedules.

    .. code-block:: python

        check_config(cfg)
    """
    problems = {
        "data.kinds must be Z and F": tuple(cfg["data"]["kinds"]) != KINDS,
        "the confirmation may only open the historical test role": cfg["confirmation"]["role"] != "test",
        f"a CPU stage may ask for at most {CPU_MINUTES} minutes": not 0 < minutes(cfg["resources"]["cpu_walltime"])
        <= CPU_MINUTES,
        "sites are matched within 2, 1 and 0.5 px": [float(v) for v in cfg["evaluation"]["radii_px"]] != [2.0, 1.0, 0.5]
        or float(cfg["evaluation"]["match_px"]) != 2.0,
        "the probe decision uses 1 and 2 mrad": [int(a) for a in cfg["fcunet"]["probe_angles"]] != [1, 2],
        "one time per decoder evaluation": len(cfg["set"]["diffusion"]["times"]) != int(cfg["set"]["evaluations"]),
        "systems and their order are fixed": tuple(cfg["systems"]) != (*FITTED, "fcunet"),
        f"the study has one training seed, {SEED}": list(cfg["training"]["seeds"]) != [SEED],
        "the schedules and their order are fixed": not cfg.get("smoke") and SCHEDULES != tuple(
            tuple(p) for p in cfg["training"]["schedules"]),
        "at least 2,000 resamples": not cfg.get("smoke") and int(cfg["evaluation"]["bootstrap"]["draws"]) < 2000}
    wrong = [text for text, bad in problems.items() if bad]
    if wrong:
        raise ValueError("; ".join(wrong))
    gpu_limit(cfg["resources"]["gpu_hours_ceiling"])


def load_study(path: str | Path | None = None, mode: str = "compare") -> Study:
    """Read ``configs/rotated.yaml`` (or ``BRAGG_ROTATED_CONFIG``) over the Round 7 configuration.

    .. code-block:: python

        load_study(mode="confirm").roles        # ('test',)
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    path = Path(path or os.environ.get("BRAGG_ROTATED_CONFIG") or DEFAULT).resolve()
    cfg = yaml.safe_load(path.read_text())
    check_config(cfg)
    base = S7.load_settings(os.environ.get("BRAGG_ROUND7_CONFIG") or PROJECT_ROOT / cfg["round7"])
    r4, r5, r7 = (copy.deepcopy(x) for x in (base.r4, base.r5, base.r7))
    own = cfg["evaluation"]
    # The earlier scorers read their constants from these places.
    r5["evaluation"] |= {k: own[k] for k in ("budget", "fp_marks", "bootstrap", "min_valid_fraction")} | {
        "match_radius_px": own["match_px"], "sensitivity_match_px": own["radii_px"][1], "fp_band": own["band"],
        "pair_edges_px": own["pair_edges_px"], "pair_primary_px": own["pair_main_px"],
        "pair_max_px": own["pair_edges_px"][-1]}
    r4["evaluation"] |= r5["evaluation"]
    r5["experiment_id"] = r7["experiment_id"] = cfg["experiment_id"]        # names of the random streams
    r7["data"]["roots"] = {ARCHIVE: base.r7["data"]["roots"][ARCHIVE]}
    r7["resources"] |= cfg["resources"]
    # The original archive is described by its catalogs only, so its frames are not counted.
    r7["census"]["expected"].pop("frames_U", None)
    known = {f.name: getattr(base.layout, f.name) for f in fields(Round7Layout)}
    layout = RotatedLayout(**known | {"root": base.layout.root.parent / cfg["experiment_id"]})
    package = Path(cfg.get("package") or PROJECT_ROOT / "reports" / cfg["experiment_id"])
    s = Study(base.v2, base.r3, r4, r5, layout, base.a8_root, package, path, base.r6, r7, base.rule, cfg, "compare",
              base.root("unrotated_main"))
    return _in_mode(s, mode)


# ---------------------------------------------------------------------------------------------------------------------
# Receipts
# ---------------------------------------------------------------------------------------------------------------------


def science_sha256(s: Study) -> str:
    """Hash of everything that defines the results: the resolved earlier settings and this configuration.

    .. code-block:: python

        science_sha256(load_study())[:12]
    """
    own = {k: v for k, v in s.cfg.items() if k not in ("resources", "package", "smoke")}
    return json_sha256({"round7": S7.science_sha256(s), "study": own, "mode": s.mode, "decode": s.v2["decode"],
                        "fcunet": {k: v for k, v in s.r3["fcunet"].items() if k not in ("zip", "project", "python")}})


@functools.lru_cache(maxsize=None)
def code_digest(step: str) -> str:
    """Digest of the source files behind a step (:data:`CODE`), read once per process.

    .. code-block:: python

        code_digest("training")[:12]
    """
    return package_digest(*sorted(set(CODE[step])))


def write_receipt(s: Study, name: str, step: str, outputs: Sequence[Path] = (),
                  record: Mapping[str, Any] | None = None, after: Sequence[str] = ()) -> dict[str, Any]:
    """Record atomically that a unit of work finished, with the hashes of what it wrote.

    ``after`` names the finished units whose outputs it read. If one of them is repeated or becomes stale, so does
    this one.

    .. code-block:: python

        write_receipt(s, "fit-ordinary-s0", "training", [checkpoint], {"updates": 4008}, after=["fit-shared-s0"])
    """
    rec = {"name": name, "utc": utc(), "science_sha256": science_sha256(s), "step": step,
           "code_sha256": code_digest(step), "record": dict(record or {}), "job": os.environ.get("SLURM_JOB_ID"),
           "after": {n: _outputs_sha256(s, n) for n in after},
           "outputs": {str(Path(p).relative_to(s.layout.root)): {"sha256": sha256_file(p),
                                                                 "bytes": Path(p).stat().st_size} for p in outputs}}
    if None in rec["after"].values():
        raise RuntimeError(f"{name} was made from unfinished work: {rec['after']}")
    write_json(s.layout.stages / f"{name}.json", rec)
    return rec


def _outputs_sha256(s: Study, name: str) -> str | None:
    done = receipt(s, name)
    return None if done is None else json_sha256([done["outputs"], done["record"]])


def receipt(s: Study, name: str, *, hashes: bool = False) -> dict[str, Any] | None:
    """The receipt of a finished unit, or ``None`` if it is missing or stale, or its outputs or inputs changed.

    Sizes are always checked; ``hashes`` also hashes every output again.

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
    if any(_outputs_sha256(s, n) != sha for n, sha in rec["after"].items()):
        return None
    return rec


def finished(s: Study, name: str, *, hashes: bool = False) -> dict[str, Any]:
    """The receipt of a unit that must have finished.

    Raises
    ------
    RuntimeError
        If it is missing or stale.

    .. code-block:: python

        finished(s, "calibration")["record"]["sha256"]
    """
    rec = receipt(s, name, hashes=hashes)
    if rec is None:
        raise RuntimeError(f"{name} of {s.layout.root.name} is missing or stale")
    return rec


__all__ = ["ARCHIVE", "CENTERS", "CODE", "CPU_MINUTES", "DEFAULT", "FITTED", "GPU_HOURS", "KINDS", "MODES", "ONE_SEED",
           "RAW", "SAME_WEIGHTS", "SCHEDULES", "SEED", "SHARED", "RotatedLayout", "Study", "check_config",
           "code_digest", "finished", "gpu_limit", "load_study", "minutes", "receipt", "science_sha256", "utc",
           "write_receipt"]
