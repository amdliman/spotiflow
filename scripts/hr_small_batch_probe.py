"""Which physical batches of HRFormer-Small and HRVMamba-Small fit on one GPU, and how long training takes with them.

Every update still uses 16 frames, as in the study; the batch says how many of them pass the network at once. The model,
the loss, the data and the timed update are those of the study. The weights are thrown away, and nothing is written into
the folder of the study. ``slurm/hr_small_probe.sbatch`` runs one batch on each of the four GPUs of a node.

.. code-block:: bash

    python scripts/hr_small_batch_probe.py measure hrformer_s 4 OUT        # one batch on the visible GPU
    python scripts/hr_small_batch_probe.py table OUT [OUT ...]             # everything that was measured so far
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small import timing as M
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.settings import CHALLENGERS, HRStudy, load_study


def try_batch(s: HRStudy, system: str, data: T.FitData, batch: int, recompute: bool) -> dict[str, Any]:
    """Memory on the most crowded frames, then seconds per update; ``error`` says why a time is missing.

    .. code-block:: python

        try_batch(s, "hrformer_s", data, 4, False)["update"]["mean"]
    """
    policy = T.Policy(T.FP32, batch, 1, recompute)
    row = M.try_updates(s, system, data, policy, "cuda")
    if "error" not in row:
        try:
            arm, seen = M.time_updates(s, system, data, policy, "cuda")
            del arm
            row |= seen | {k: max(row[k], seen[k]) for k in ("peak_allocated_bytes", "peak_reserved_bytes")}
        except (M.FailedCheck, RuntimeError) as err:
            row |= {"fits": False, "error": "out of memory" if M.out_of_memory(err) else str(err)}
    M.clean("cuda")
    return row


def measure(system: str, batch: int, out: Path) -> None:
    """One batch as it is, and with recomputed blocks if the plain way leaves less than the reserve of the study.

    .. code-block:: python

        measure("hrvmamba_s", 8, Path("probe"))
    """
    s = load_study()
    O.load(s)
    T.configure(s)
    data, rows = T.fit_data(s), []
    for recompute in (False, True):
        rows.append(try_batch(s, system, data, batch, recompute) | {
            "gpu": torch.cuda.get_device_name(), "gpu_bytes": int(torch.cuda.mem_get_info()[1])})
        write_json(out / f"{system}-batch{batch:02d}.json", {"rows": rows})   # kept if the job ends early
        print(system, "batch", batch, "recompute", recompute, rows[-1].get("error", "measured"), flush=True)
        if rows[-1]["fits"]:
            break


def table(folders: Sequence[Path]) -> str:
    """All measurements as a Markdown table. The hours count training updates only, without the checks after a pass.

    .. code-block:: python

        print(table([Path("probe")]))
    """
    s = load_study()
    per_pass, passes = int(s.cfg["data"]["expected"]["updates_per_pass"]), max(s.cfg["training"]["passes"])
    head = ("Model", "Batch", "Blocks recomputed", "Result", "GPU memory (GB)", "s per update", "min per pass",
            f"h for {passes} passes", "Passes in 10 h")
    lines = [f"| {' | '.join(head)} |", "|---" * len(head) + "|"]
    for file in sorted(f for folder in folders for f in folder.glob("*-batch*.json")):
        for r in read_json(file)["rows"]:
            result = r.get("error") or ("fits" if r["fits"] else "runs, but too little memory is left")
            peak = r.get("peak_reserved_bytes")
            memory = f"{peak / 1e9:.1f} of {r['gpu_bytes'] / 1e9:.1f}" if peak else "–"
            pace = r["update"]["mean"] if "update" in r else None
            times = [f"{pace:.2f}", f"{pace * per_pass / 60:.1f}", f"{pace * per_pass * passes / 3600:.1f}",
                     f"{36000 / (pace * per_pass):.1f}"] if pace else ["–"] * 4
            lines.append(" | ".join([f"| {s.cfg['systems'][r['system']]['name']}", str(r["batch"]),
                                     "yes" if r["save_memory"] else "no", result, memory, *times]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "measure" and sys.argv[2] in CHALLENGERS:
        measure(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
    elif len(sys.argv) > 2 and sys.argv[1] == "table":
        print(table([Path(p) for p in sys.argv[2:]]))
    else:
        raise SystemExit(__doc__)
