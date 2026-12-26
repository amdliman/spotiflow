"""Resource forecast, walltime request, GPU utilization and Slurm accounting (no torch import).

The forecast starts from Round 3's measured E4 cost and is replaced by the timings of the first GPU job. Idle GPU time
is the fraction of the 15 s ``nvidia-smi`` samples of a job with utilization below 5 %.

.. code-block:: python

    forecast(s, prior_timing(), 52350)["expected_gpu_hours"]
    request_seconds(s)                    # walltime the launcher asks for
    job_records(s)                        # one row per allocation, from sacct
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round2.ledger import used_seconds
from bragg_spotiflow.round4.settings import Settings, receipt, unit_name

# Round 3, E4 on an A100-SXM4-40GB: seconds per update and per 768-frame panel evaluation.
PRIOR_SECONDS_PER_UPDATE = 0.115
PRIOR_PANEL_SECONDS = 22.6
PREFLIGHT_HOURS = 0.3          # data checks, timed updates and the miniature GPU run
M0_HOURS = 0.1                # parity replay of both seeds and the panel curves of E4's epochs
VALIDATE_HOURS = 0.01         # one validation pass (Round 3: 16 s)
TEACHER_HOURS = 0.1           # per seed: parent predictions on all training frames and the sparse targets
CONTROLS_HOURS = 0.05
LATENCY_HOURS = 0.1           # the three timing sessions
TEST_HOURS = 0.02             # per checkpoint (Round 3: 36 s)
FIT_OVERHEAD_SECONDS = 60.0   # start-up, gradient norms, checkpoints and captures
ARCHITECTURE = {"M0": "M0", "M1": "M0", "M2": "M3", "M3": "M3", "M4": "M4", "M5": "M5"}


def prior_timing() -> dict[str, Any]:
    """Timing assumed before any GPU measurement (equal cost for every architecture).

    .. code-block:: python

        prior_timing()["seconds_per_update"]["M5"]     # 0.115
    """
    return {"seconds_per_update": dict.fromkeys(("M0", "M3", "M4", "M5"), PRIOR_SECONDS_PER_UPDATE),
            "panel_seconds": dict.fromkeys(("M0", "M3", "M4", "M5"), PRIOR_PANEL_SECONDS),
            "source": "Round 3 E4 measurements"}


def units(s: Settings, timing: Mapping[str, Any], n_train: int) -> list[dict[str, Any]]:
    """Every GPU unit of the experiment with its hours, its receipts and whether it only happens conditionally.

    Before the challenger is chosen its fits are priced as the slowest architecture, and the second teacher that only
    M7 needs is conditional.

    .. code-block:: python

        sum(u["hours"] for u in units(s, prior_timing(), 52350) if not u["conditional"])
    """
    per_epoch = n_train // int(s.v2["train"]["effective_batch"])
    screen, confirm = (int(s.r4["schedule"][k]) for k in ("screen_epochs", "confirm_epochs"))
    seconds, panel = timing["seconds_per_update"], timing["panel_seconds"]
    slowest = max(seconds, key=seconds.get)
    seed = int(s.r4["screen"]["seed"])
    pool = [*s.r4["arms"], *s.r4["stage2"]]
    chosen = read_json(s.layout.selection_path)["challenger"] if s.layout.selection_path.is_file() else None
    parent = read_json(s.layout.parent_path)["parent"] if s.layout.parent_path.is_file() else None

    def needs_teacher(arm: str) -> bool:
        return bool(s.r4["stage2"].get(arm, {}).get("consistency"))

    def fit_hours(arm: str | None, epochs: int) -> float:
        arch = ARCHITECTURE.get(arm, slowest)
        factor = 1.1 if arm is None or arm in s.r4["stage2"] else 1.0          # auxiliary terms
        return (epochs * (per_epoch * seconds[arch] * factor + panel[arch]) + FIT_OVERHEAD_SECONDS) / 3600.0

    out: list[dict[str, Any]] = []

    def add(name: str, hours: float, receipts: Sequence[str], conditional: bool = False) -> None:
        out.append({"unit": name, "hours": float(hours), "receipts": list(receipts), "conditional": conditional})

    add("preflight and data", PREFLIGHT_HOURS, ["preflight"])
    add("M0 replay and history", M0_HOURS, [f"history-M0-s{k}" for k in s.r4["seeds"]])
    add("screen M0", VALIDATE_HOURS, [unit_name("validate", "M0", seed, "screen")])
    for arm in pool:
        if arm != "M0":
            add(f"screen {arm}", fit_hours(arm, screen) + VALIDATE_HOURS,
                [unit_name(kind, arm, seed, "screen") for kind in ("fit", "validate")])
    if any(needs_teacher(a) for a in pool):
        add(f"teacher-s{seed}", TEACHER_HOURS, [f"teacher-s{seed}"])
    add("controls", CONTROLS_HOURS, [f"controls-{a}-s{seed}" for a in ("M2", "M3", "M5")])
    add("latency", LATENCY_HOURS, ["latency-final"])

    label = chosen or "winner"
    for k in s.r4["seeds"]:
        add(f"confirm {label}-s{k}", fit_hours(chosen, confirm - (screen if k == seed else 0)) + VALIDATE_HOURS,
            [f"fit-{chosen}-s{k}", f"validate-{chosen}-s{k}"])
        add(f"confirm M0-s{k}", VALIDATE_HOURS, [f"validate-M0-s{k}"])
    second_teacher = needs_teacher(chosen) or (chosen is None and any(map(needs_teacher,
                                                                       s.r4["screen"]["candidates"])))
    if second_teacher:
        for k in (k for k in s.r4["seeds"] if k != seed):
            hours = VALIDATE_HOURS + (0.0 if parent == "M0" else fit_hours(parent, screen))
            add(f"parent-s{k} and its teacher (if M7 wins)", hours + TEACHER_HOURS, [f"teacher-s{k}"],
                conditional=chosen is None)
    add("test inference", TEST_HOURS * 2 * len(s.r4["seeds"]),
        [f"test-{a}-s{k}" for a in ("M0", chosen) for k in s.r4["seeds"]])
    return out


def forecast(s: Settings, timing: Mapping[str, Any], n_train: int) -> dict[str, Any]:
    """Expected and worst-case GPU hours; they differ until it is known whether the winner needs a second teacher.

    .. code-block:: python

        forecast(s, prior_timing(), 52350)["worst_gpu_hours"]
    """
    rows = units(s, timing, n_train)
    return {"expected_gpu_hours": sum(u["hours"] for u in rows if not u["conditional"]),
            "worst_gpu_hours": sum(u["hours"] for u in rows), "units": rows,
            "ceiling_gpu_hours": ceiling_hours(s)}


def ceiling_hours(s: Settings) -> float:
    """The GPU cap in force: the last ``--gpu-hours`` of the launcher, else the configured one.

    .. code-block:: python

        ceiling_hours(s)      # 4.0
    """
    path = s.layout.root / "authorization.jsonl"
    if path.is_file() and (lines := path.read_text().splitlines()):
        return float(json.loads(lines[-1])["gpu_hours"])
    return float(s.r4["resources"]["gpu_hours_ceiling"])


def remaining(s: Settings) -> dict[str, float]:
    """GPU hours of the units without receipts, with measured timing once the first job has written it.

    .. code-block:: python

        remaining(s)["worst"]
    """
    path = s.layout.root / "preflight.json"
    timing = read_json(path)["timing"] if path.is_file() else prior_timing()
    expected = worst = 0.0
    for unit in units(s, timing, int(s.r4["resources"]["train_frames"])):
        if all(receipt(s, r) is not None for r in unit["receipts"]):
            continue
        worst += unit["hours"]
        expected += 0.0 if unit["conditional"] else unit["hours"]
    return {"expected": expected, "worst": worst}


def request_seconds(s: Settings, ceiling: float | None = None) -> dict[str, float]:
    """Walltime of the next GPU job: remaining worst case with margin, within the site limit and the ceiling.

    ``seconds`` is 0 when no GPU unit is left. Unused time of a shared job is not charged.

    .. code-block:: python

        request_seconds(s)["seconds"]
    """
    r = s.r4["resources"]
    ceiling = ceiling_hours(s) if ceiling is None else float(ceiling)
    used = used_seconds(s) / 3600.0
    left = remaining(s)
    if left["worst"] <= 0:
        return {"seconds": 0, "used_hours": used, "ceiling_hours": ceiling, **left}
    wanted = left["worst"] * float(r["walltime_margin"]) + float(r["reserve_minutes"]) / 60.0
    hours = min(wanted, float(r["max_job_hours"]), ceiling - used)
    # Whole quarter hours.
    seconds = math.ceil(hours * 4) * 900 if hours > 0 else 0
    return {"seconds": seconds, "used_hours": used, "ceiling_hours": ceiling, **left}


# ---------------------------------------------------------------------------------------------------------------------
# What the jobs actually used
# ---------------------------------------------------------------------------------------------------------------------


def utilization(path: Path) -> dict[str, Any]:
    """Summary of one job's ``nvidia-smi`` samples (``timestamp, utilization %, memory MiB, power W``).

    .. code-block:: python

        utilization(Path("gpu_util_123.csv"))["idle_fraction"]
    """
    util, memory = [], []
    for line in path.read_text().splitlines() if path.is_file() else []:
        parts = [p.strip() for p in line.split(",")]
        try:
            util.append(float(parts[1]))
            memory.append(float(parts[2]))
        except (IndexError, ValueError):
            continue
    if not util:
        return {"samples": 0, "idle_fraction": None, "mean_utilization": None, "peak_memory_MiB": None}
    return {"samples": len(util), "idle_fraction": sum(u < 5 for u in util) / len(util),
            "mean_utilization": sum(util) / len(util), "peak_memory_MiB": max(memory)}


def cpu_seconds(text: str) -> float | None:
    """Seconds of a Slurm duration ``[days-][hours:]minutes:seconds``.

    .. code-block:: python

        cpu_seconds("1-02:03:04")      # 93784.0
        cpu_seconds("03:04.500")       # 184.5
    """
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", text.strip())
    if not match:
        return None
    days, hours, minutes, seconds = match.groups()
    return int(days or 0) * 86400 + int(hours or 0) * 3600 + int(minutes) * 60 + float(seconds)


def submitted_jobs(s: Settings) -> list[dict[str, Any]]:
    """The jobs recorded by the launcher."""
    path = s.layout.logs / "jobs.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def sacct(ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Accounting of the given jobs: allocation fields from the job record, peak memory over its steps.

    Returns an empty dict where ``sacct`` is not available.

    .. code-block:: python

        sacct(["12345"])["12345"]["elapsed_seconds"]
    """
    if not ids:
        return {}
    command = ["sacct", "-j", ",".join(ids), "-P", "-n",
               "--format=JobID,JobName,State,ElapsedRaw,TotalCPU,AllocCPUS,MaxRSS,AllocTRES,ReqMem,Start,End,Submit"]
    try:
        text = subprocess.run(command, capture_output=True, text=True, timeout=120, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        fields = line.split("|")
        if len(fields) < 12:
            continue
        job = fields[0].split(".")[0]
        record = out.setdefault(job, {"max_rss": None})
        if fields[6]:
            rss = fields[6]
            scale = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}.get(rss[-1], 1)
            value = float(rss.rstrip("KMGT")) * scale
            record["max_rss"] = max(record["max_rss"] or 0.0, value)
        if "." in fields[0]:
            continue
        gpus = re.search(r"gres/gpu=(\d+)", fields[7])
        record |= {"name": fields[1], "state": fields[2], "elapsed_seconds": float(fields[3] or 0),
                   "total_cpu_seconds": cpu_seconds(fields[4]), "alloc_cpus": int(fields[5] or 0),
                   "gpus": int(gpus.group(1)) if gpus else 0, "alloc_tres": fields[7], "req_mem": fields[8],
                   "start": fields[9], "end": fields[10], "submit": fields[11]}
    return out


def job_records(s: Settings) -> list[dict[str, Any]]:
    """One row per submitted allocation; fields that Slurm has not settled yet are ``None``.

    .. code-block:: python

        job_records(s)[0]["gpuHours"]
    """
    submitted = submitted_jobs(s)
    records = sacct([str(j["job"]) for j in submitted])
    out = []
    for entry in submitted:
        job = str(entry["job"])
        r = records.get(job, {})
        finished = bool(r) and not r.get("state", "").startswith(("RUNNING", "PENDING"))
        elapsed = r.get("elapsed_seconds") if finished else None
        cpus, gpus, total = r.get("alloc_cpus"), r.get("gpus"), r.get("total_cpu_seconds")
        use = utilization(s.layout.logs / f"gpu_util_{job}.csv")
        charge = None
        if elapsed is not None:
            # Shared QOS: the fraction of a node (4 GPUs, or 256 hardware threads of a CPU node) times the hours.
            charge = (gpus / 4.0 if gpus else (cpus or 0) / 256.0) * elapsed / 3600.0
        out.append({
            "job": job, "name": entry.get("name"), "state": r.get("state"),
            "gpuHours": None if elapsed is None else (gpus or 0) * elapsed / 3600.0,
            "cpuHours": None if elapsed is None or total is None else total / 3600.0,
            "idle": use["idle_fraction"], "minutes": None if elapsed is None else elapsed / 60.0,
            "alloc_cpus": cpus, "gpus": gpus, "max_rss_bytes": r.get("max_rss"), "alloc_tres": r.get("alloc_tres"),
            "cpu_efficiency": (total / (elapsed * cpus)) if elapsed and total and cpus else None,
            "estimated_node_hours_charged": charge, "utilization": use,
            "submit": r.get("submit"), "start": r.get("start"), "end": r.get("end")})
    return out
