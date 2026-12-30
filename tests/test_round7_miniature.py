"""Round 7 from a synthetic archive to the verified package, through the commands that the job scripts call.

The fixture runs the complete miniature once (about ten minutes on 12 threads) and stops its GPU stage in the middle of
the second fit with the signal that Slurm sends before the time limit.

.. code-block:: bash

    OMP_NUM_THREADS=12 python -m pytest tests/test_round7_miniature.py
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from bragg_spotiflow.config import load_config, read_json, sha256_file

pytestmark = pytest.mark.slow
COMMAND = [sys.executable, "-m", "bragg_spotiflow.round7"]
POST = ("run", "post", "--workers", "8")


class Miniature:
    """A synthetic run in ``home`` and the commands that act on it.

    .. code-block:: python

        code, text = Miniature(tmp_path).call("run", "prepare")
    """

    def __init__(self, home: Path) -> None:
        self.home, self.logs = home / "mini", home
        self.root, self.package = self.home / "runs" / "sf-bragg-round7", self.home / "package"
        self.env = os.environ | {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8"), "CUDA_VISIBLE_DEVICES": "",
                                 "BRAGG_SPOTIFLOW_RUNS": str(home / "none"),              # no child sees the real runs
                                 "SPOTIFLOW_CACHE_DIR": load_config()["paths"]["checkpoint_cache"]}
        code, text = self.call("make-smoke", str(self.home))
        assert code == 0, text
        lines = [line.removeprefix("export ").split("=", 1) for line in text.splitlines() if line.startswith("export ")]
        self.env |= dict(lines)

    def call(self, *arguments: str, stop_at: str | None = None) -> tuple[int, str]:
        """Exit code and output of one command; it gets ``SIGUSR1`` ten seconds after ``stop_at`` was printed."""
        log = self.logs / f"{time.time_ns()}.log"
        with open(log, "w") as fh:
            job = subprocess.Popen([*COMMAND, *arguments], env=self.env, stdout=fh, stderr=subprocess.STDOUT)
        if stop_at is not None:
            while job.poll() is None and stop_at not in log.read_text():
                time.sleep(0.5)
            time.sleep(10)
            job.send_signal(signal.SIGUSR1)
        return job.wait(), log.read_text()

    def digests(self) -> dict[str, str]:
        """Hashes of the final weights, the two decision files and all receipts but those of the package.

        ``run post`` always builds the package again and checks it, so the receipts of these steps get a new time.
        """
        files = [*self.root.glob("receipts/*.json"), *self.root.glob("fits/*/*/pass-4.pt"),
                 self.root / "decisions.json", self.root / "branches.json"]
        names = {str(f.relative_to(self.root)) for f in files} - {"receipts/branches.json", "receipts/verified.json"}
        return {name: sha256_file(self.root / name) for name in names}

    def finished(self) -> str:
        """What the launcher would no longer submit for this run."""
        code = ("from bragg_spotiflow.round7.launch import finished; from bragg_spotiflow.round7.settings import "
                "load_settings; print(finished(load_settings(), ['main']))")
        return subprocess.run([sys.executable, "-c", code], env=self.env, capture_output=True, text=True,
                              check=True).stdout.strip()


@pytest.fixture(scope="module")
def mini(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Miniature]:
    run = Miniature(tmp_path_factory.mktemp("round7"))
    gpu = ("run", "gpu", "--device", "cpu", "--gpu-hours", "3")
    code, text = run.call("run", "prepare", "--workers", "8")
    assert code == 0, text
    code, text = run.call(*gpu, stop_at="fit-Mixed-s0: start")
    assert code == 75, text
    state = read_json(run.root / "fits" / "Mixed" / "seed-0" / "status.json")
    assert state["status"] == "paused" and state["reason"] == "signal" and state["update"] < state["horizon"]
    code, text = run.call(*POST)                                      # an incomplete comparison is never evaluated
    assert code != 0 and "is not complete" in text and not (run.root / "decisions.json").exists()
    code, text = run.call(*gpu)
    assert code == 0 and "fit-Original-s0: start" not in text, text   # the finished fit is not repeated
    code, text = run.call(*POST)
    assert code == 0, text
    yield run


def test_the_resumed_miniature_ends_in_a_verified_package(mini: Miniature) -> None:
    code, text = mini.call("check-smoke")
    assert code == 0, text
    checked = read_json(mini.package / "metadata" / "verification.json")
    assert checked["problems"] == [] and checked["verified"]
    fits = [read_json(p) for p in sorted(mini.root.glob("fits/*/*/done.json"))]
    assert [(f["arm"], f["seed"]) for f in fits] == [("Mixed", 0), ("Mixed", 1), ("Original", 0), ("Original", 1)]
    first = {(f["arm"], f["seed"]): f["init"] for f in fits}
    assert first["Mixed", 0] == first["Original", 0] != first["Mixed", 1] == first["Original", 1]


def test_the_same_commands_find_nothing_left_to_do(mini: Miniature) -> None:
    before = mini.digests()
    for arguments in (("run", "prepare", "--workers", "8"), ("run", "gpu", "--device", "cpu"), POST):
        code, text = mini.call(*arguments)
        assert code == 0 and "fit-" not in text, text
    assert mini.digests() == before
    assert mini.finished() == "{'prepare': True, 'gpu': True, 'post': True}"         # the launch command queues nothing


def test_a_changed_rule_or_a_damaged_file_is_not_used(mini: Miniature) -> None:
    config, before = Path(mini.env["BRAGG_ROUND7_CONFIG"]), mini.digests()
    text = config.read_text()
    changed = yaml.safe_load(text)
    changed["rules"]["weak_gain"] = 0.001
    config.write_text(yaml.safe_dump(changed, sort_keys=False))
    try:
        for arguments in (("run", "gpu", "--device", "cpu"), POST):
            code, said = mini.call(*arguments)
            assert code == 3 and "stale" in said, said
    finally:
        config.write_text(text)
    table = next(mini.root.glob("manifest/primary.parquet"))
    original = table.read_bytes()
    table.write_bytes(original + b"x")
    try:
        code, said = mini.call(*POST)
        assert code == 3 and "unfinished preparation: labels" in said, said
    finally:
        table.write_bytes(original)
    assert mini.digests() == before
