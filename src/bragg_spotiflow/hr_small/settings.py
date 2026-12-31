"""Settings, output layout and code digests of the comparison of three backbones.

An :class:`HRStudy` is a :class:`bragg_spotiflow.rotated.settings.Study` with another configuration and output tree, so
the census, the guard, the labels, the calibration and the scorers of the rotated study run on it unchanged. No file of
an earlier study was edited for this one: their digests protect frozen results. The steps of this study are added to
the table of code digests when this module is imported, and its receipts follow the rules of the rotated study.

There is no confirmation here. Test, reserved head and withheld families cannot be opened through this study.

.. code-block:: python

    s = load_study()
    s.layout.root.name, SYSTEMS        # ('sf-bragg-hr-small-s0-v1', ('spotiflow', 'hrformer_s', 'hrvmamba_s'))
"""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import PROJECT_ROOT
from bragg_spotiflow.rotated import settings as R
from bragg_spotiflow.rotated.settings import (
    ARCHIVE,
    KINDS,
    RotatedLayout,
    Study,
    code_digest,
    finished,
    minutes,
    receipt,
    science_sha256,
    utc,
    write_receipt,
)
from bragg_spotiflow.round7 import settings as S7
from bragg_spotiflow.round7.settings import Round7Layout

DEFAULT = PROJECT_ROOT / "configs" / "hr_small.yaml"
SYSTEMS = ("spotiflow", "hrformer_s", "hrvmamba_s")
BASE, CHALLENGERS = SYSTEMS[0], SYSTEMS[1:]
CONTRASTS = (("hrformer_s", BASE), ("hrvmamba_s", BASE), ("hrvmamba_s", "hrformer_s"))
RAW = {k: f"{k}-raw" for k in SYSTEMS}                 # name of the same candidates before the flow moves them
LEVELS = 4                                             # supervised heatmaps, also the outputs of every backbone
PASSES = tuple(range(22, 9, -1))
GPU_HOURS = 7.0                                        # cumulative limit of this study; no setting raises it
RULES = {"gain": 0.02, "guard": 0.01, "bright_fp": 0.0}
ONE_SEED = ("Every system was trained once, with seed 0. All intervals describe the choice of material families for "
            "these fitted weights. How much the results vary between independent training runs is unknown.")
SEEN = ("The validation families were used in earlier rounds, and all patterns are simulated. Nothing here is a "
        "confirmation, and transfer to experimental data is unknown.")

_MODEL = ("hr_small/settings.py", "hr_small/operators.py", "hr_small/layers.py", "hr_small/hrformer.py",
          "hr_small/hrvmamba.py", "hr_small/models.py", "hr_small/csrc/dcnv4/vision.cpp",
          "hr_small/csrc/dcnv4/dcnv4.h", *(f"hr_small/csrc/dcnv4/cuda/{x}" for x in (
              "common.h", "dcnv4_col2im_cuda.cuh", "dcnv4_cuda.cu", "dcnv4_cuda.h", "dcnv4_im2col_cuda.cuh")),
          *(f"hr_small/csrc/scan/{x}" for x in (
              "cub_extra.cuh", "reverse_scan.cuh", "selective_scan.h", "selective_scan_common.h", "static_switch.h",
              "uninitialized_copy.cuh")),
          *(f"hr_small/csrc/scan/cusoflex/{x}" for x in (
              "selective_scan_bwd_kernel_oflex.cuh", "selective_scan_core_bwd.cu", "selective_scan_core_fwd.cu",
              "selective_scan_fwd_kernel_oflex.cuh", "selective_scan_oflex.cpp", "selective_scan_oflex.h")),
          "round4/models.py", "round5/predict.py", "model.py")
# Source files behind each step, as in `rotated.settings.CODE`; the names must not collide with the ones there.
CODE = {
    "hr-prepare": ("hr_small/settings.py", "hr_small/prepare.py", "hr_small/candidates.py", "rotated/sampler.py",
                   "rotated/fcunet.py", "round5/data.py", "targets.py",
                   *R.CODE["prepare"]),
    "hr-model": _MODEL,
    "hr-schedule": ("hr_small/plan.py", "hr_small/timing.py", "hr_small/checks.py", "hr_small/normalization.py",
                    *_MODEL),
    "hr-training": ("hr_small/training.py", "hr_small/checks.py", "rotated/sampler.py", "rotated/positions.py", *_MODEL,
                    *S7.CODE["training"]),
    "hr-inference": ("hr_small/predict.py", "hr_small/normalization.py", "hr_small/agreement.py",
                     "rotated/positions.py", *_MODEL, *S7.CODE["inference"]),
    "hr-job": ("hr_small/gpu.py", "round7/gpu.py"),
    "hr-evaluation": ("hr_small/evaluate.py", "hr_small/misses.py", "hr_small/rules.py", *R.CODE["evaluation"]),
    "hr-unmatched": ("hr_small/unmatched.py", "a8/rule.py", "labels.py", "a7.py", "round5/measure.py"),
    "hr-recount": ("hr_small/recount.py", *R.CODE["recount"]),
    "hr-export": ("hr_small/report.py", "hr_small/figures.py", "rotated/report.py", "rotated/figures.py")}
R.CODE.update(CODE)


@dataclass(frozen=True)
class HRLayout(RotatedLayout):
    """Outputs of this study below ``root``, with a GPU record of its own beside it.

    .. code-block:: python

        layout.budget.name        # 'sf-bragg-hr-small-budget'
    """

    @property
    def budget(self) -> Path:
        return self.root.parent / "sf-bragg-hr-small-budget"

    @property
    def fcunet(self) -> Path:
        """Folder of the raw measured planes ``meas.npy``. The rotated recount and figures look for them here."""
        return self.root / "planes"


@dataclass(frozen=True)
class HRStudy(Study):
    """The rotated study's settings with the configuration of this one.

    .. code-block:: python

        s.cfg["backbone"]["widths"], s.first is s
    """

    @property
    def first(self) -> HRStudy:
        return self

    @property
    def confirmation(self) -> HRStudy:
        raise PermissionError("this study has no confirmation; a separate decision of the PI would need its own study")


def gpu_limit(hours: float) -> float:
    """A cumulative GPU limit in hours that this study allows: 7 h or less. The earlier studies keep their 8 h.

    Raises
    ------
    ValueError
        If it is not a number, not positive or above :data:`GPU_HOURS`.

    .. code-block:: python

        gpu_limit(6.5)        # 6.5
    """
    hours = float(hours)
    if not (math.isfinite(hours) and 0 < hours <= GPU_HOURS):
        raise ValueError(f"the GPU limit of this study must be positive and at most {GPU_HOURS:g} GPU-hours, not "
                         f"{hours:g}")
    return hours


def check_config(cfg: Mapping[str, Any]) -> None:
    """Refuse a configuration that contradicts the brief.

    Raises
    ------
    ValueError
        For other systems, sizes, seeds, passes, batches, radii or a higher GPU or CPU limit.

    .. code-block:: python

        check_config(cfg)
    """
    b, t, e, smoke = cfg["backbone"], cfg["training"], cfg["evaluation"], bool(cfg.get("smoke"))
    problems = {
        "data.kinds must be Z and F": tuple(cfg["data"]["kinds"]) != KINDS,
        "systems and their order are fixed": tuple(cfg["systems"]) != SYSTEMS,
        "the study has one training seed, 0": list(t["seeds"]) != [0],
        "both backbones are the published Small models": not smoke and (
            b["widths"], b["modules"], b["blocks"], b["stem"], b["drop_path"], b["hrformer_s"]["heads"],
            b["hrformer_s"]["window"], b["hrvmamba_s"]["ssm_ratio"], b["hrvmamba_s"]["mlp_ratio"]) != (
            [32, 64, 128, 256], [1, 4, 2], 2, 64, 0.1, [1, 2, 4, 8], 7, 2, 2),
        "the passes and their order are fixed": not smoke and tuple(t["passes"]) != PASSES,
        "the warm-up is linear from 1e-5 over 500 updates": not smoke and dict(t["warmup"]) != {
            "updates": 500, "start": 1e-5},
        "updates 0, 25, 250 and 499 are inspected": not smoke and not {0, 25, 250, 499} <= set(
            t["inspected"]["updates"]),
        "the normalization panel has 80 frames per view and angle": not smoke and int(
            cfg["panels"]["normalization"]["frames"]) != 80,
        "the decision rule is fixed": dict(cfg["rules"]) != RULES,
        "physical batches must divide 16": any(16 % n for n in t["batches"]) and not smoke,
        "the smallest batches are one frame": t["batches"][-1] != 1 or t["prediction_batches"][-1] != 1,
        "a CPU stage may ask for at most 60 minutes": not 0 < minutes(cfg["resources"]["cpu_walltime"]) <= 60,
        "sites are matched within 2, 1 and 0.5 px": [float(v) for v in e["radii_px"]] != [2.0, 1.0, 0.5]
        or float(e["match_px"]) != 2.0,
        "the angle diagnostic is a cyclic exchange": dict(cfg["film_swap"]) != {1: 2, 2: 4, 4: 1},
        "at least 2,000 resamples": not smoke and int(e["bootstrap"]["draws"]) < 2000}
    wrong = [text for text, bad in problems.items() if bad]
    if wrong:
        raise ValueError("; ".join(wrong))
    gpu_limit(cfg["resources"]["gpu_hours_ceiling"])


def load_study(path: str | Path | None = None) -> HRStudy:
    """Read ``configs/hr_small.yaml`` (or ``BRAGG_HR_SMALL_CONFIG``) over the Round 7 configuration.

    .. code-block:: python

        load_study().roles        # ('detector', 'validation')
    """
    path = Path(path or os.environ.get("BRAGG_HR_SMALL_CONFIG") or DEFAULT).resolve()
    cfg = yaml.safe_load(path.read_text())
    check_config(cfg)
    base = S7.load_settings(os.environ.get("BRAGG_ROUND7_CONFIG") or PROJECT_ROOT / cfg["round7"])
    r4, r5, r7 = (copy.deepcopy(x) for x in (base.r4, base.r5, base.r7))
    own = cfg["evaluation"]
    # The earlier scorers read their constants from these places, as in the rotated study.
    r5["evaluation"] |= {k: own[k] for k in ("budget", "fp_marks", "bootstrap", "min_valid_fraction")} | {
        "match_radius_px": own["match_px"], "sensitivity_match_px": own["radii_px"][1], "fp_band": own["band"],
        "pair_edges_px": own["pair_edges_px"], "pair_primary_px": own["pair_main_px"],
        "pair_max_px": own["pair_edges_px"][-1]}
    r4["evaluation"] |= r5["evaluation"]
    r5["experiment_id"] = r7["experiment_id"] = cfg["experiment_id"]
    r7["data"]["roots"] = {ARCHIVE: base.r7["data"]["roots"][ARCHIVE]}
    r7["resources"] |= cfg["resources"]
    r7["census"]["expected"].pop("frames_U", None)
    r7["census"]["open_roles"] = ["detector", "validation"]
    known = {f.name: getattr(base.layout, f.name) for f in fields(Round7Layout)}
    layout = HRLayout(**known | {"root": base.layout.root.parent / cfg["experiment_id"]})
    package = Path(cfg.get("package") or PROJECT_ROOT / "reports" / cfg["experiment_id"])
    return HRStudy(base.v2, base.r3, r4, r5, layout, base.a8_root, package, path, base.r6, r7, base.rule, cfg,
                   "compare", base.root("unrotated_main"))


def batched(s: HRStudy, size: int) -> HRStudy:
    """The study with another physical batch, for the loader and the training step only.

    Receipts must be written with the original: the physical batch is chosen by the GPU job and recorded there.

    .. code-block:: python

        batched(s, 4).v2["train"]["microbatch"]        # 4
    """
    return replace(s, v2=s.v2 | {"train": s.v2["train"] | {"microbatch": int(size)}})


__all__ = ["BASE", "CHALLENGERS", "CODE", "CONTRASTS", "DEFAULT", "GPU_HOURS", "KINDS", "LEVELS", "ONE_SEED", "PASSES",
           "RAW", "RULES", "SEEN", "SYSTEMS", "HRLayout", "HRStudy", "batched", "check_config", "code_digest",
           "finished", "gpu_limit", "load_study", "minutes", "receipt", "science_sha256", "utc", "write_receipt"]
