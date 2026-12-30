"""Shared fixtures: configuration, the earlier project's reference modules (loaded read-only by path), availability.

Before the first test, :mod:`write_guard` closes everything outside the temporary folder of the session for writing.

.. code-block:: bash

    python -m pytest -m "not slow and not gpu"
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from bragg_spotiflow.config import load_config

sys.path.insert(0, str(Path(__file__).parent / "guard"))
import write_guard  # noqa: E402


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    """Allow writes in the temporary folder of this session only, and in the report file that the caller asked for."""
    base = config._tmp_path_factory.getbasetemp()
    real = Path(load_config()["paths"]["runs_root"]).resolve()
    if real == base.resolve() or real in base.resolve().parents:
        raise pytest.UsageError(f"the temporary folder {base} lies in the real runs folder")
    report = config.getoption("xmlpath", None)
    write_guard.install([base, *([report] if report else [])])
    write_guard.wrap_compiled_writers()


@pytest.fixture(scope="session")
def cfg() -> dict[str, Any]:
    """The experiment configuration (environment overrides applied)."""
    return load_config()


def load_by_path(name: str, path: Path) -> ModuleType:
    """Import one source file as a standalone module without importing its package.

    .. code-block:: python

        det = load_by_path("ref_detection", Path(".../detection.py"))
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def reference_pkg(cfg: dict[str, Any]) -> Path:
    """Source directory of the earlier project's package (read-only); skips when absent."""
    root = Path(cfg["paths"]["a7_reference_source"]).parent
    if not root.is_dir():
        pytest.skip("earlier project's reference source is not available")
    return root


@pytest.fixture(scope="session")
def ref_detection(reference_pkg: Path) -> ModuleType:
    """Reference decode, ranked matcher and AP (``detection.py``)."""
    return load_by_path("ref_detection", reference_pkg / "detection.py")


@pytest.fixture(scope="session")
def ref_v3(reference_pkg: Path) -> ModuleType:
    """Reference strength weights and ranked levels (``v3/metrics.py``)."""
    return load_by_path("ref_v3_metrics", reference_pkg / "v3" / "metrics.py")


@pytest.fixture(scope="session")
def data_root(cfg: dict[str, Any]) -> Path:
    """The read-only dataset root; skips data tests when it is absent."""
    root = Path(cfg["paths"]["data_root"])
    if not (root / cfg["data"]["catalog"]).is_file():
        pytest.skip("dataset not available")
    return root


@pytest.fixture(scope="session")
def weights_available(cfg: dict[str, Any]) -> bool:
    """Skips when the official checkpoints are not cached (tests never download)."""
    for name in cfg["model"]["pretrained"]:
        if not (Path(cfg["paths"]["checkpoint_cache"]) / "models" / name / "best.pt").is_file():
            pytest.skip(f"checkpoint {name} not cached")
    return True
