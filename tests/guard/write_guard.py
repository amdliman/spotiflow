"""Keeps every write of the tests inside temporary folders, also in worker and child processes.

On 2026-12-29 a test helper wrote synthetic frames over a real label cache, because one path of the real settings was
not replaced (``reports/sf-bragg-rotated-preflight/a8_cache_incident.md``). Two layers prevent that now:

- :func:`fresh_folder` is called by the helpers that write synthetic data. The folder must be new, inside the temporary
  area, and free of ``..`` and of links that lead out of it.
- :func:`install` adds an audit hook to the process. It resolves the destination of every write before the file is
  opened, created, renamed or removed, and stops the test if it lies outside the temporary area. Child interpreters
  install the same hook through ``sitecustomize.py`` in this folder. A child that runs this project's code gets no real
  runs folder, and Slurm commands that create or change jobs must be fakes from the temporary area.

.. code-block:: python

    install([tmp_path])
    fresh_folder(tmp_path / "a8" / "training_cache" / "train")
"""

from __future__ import annotations

import functools
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOTS = "BRAGG_TEST_WRITE_ROOTS"                       # allowed folders, inherited by child processes
RUNS = "BRAGG_SPOTIFLOW_RUNS"
WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# Position of the paths in the arguments of an audit event, and of the folder descriptors they may be relative to.
CHANGES = {"os.mkdir": ((0, 2),), "os.rmdir": ((0, 1),), "os.remove": ((0, 1),), "os.rename": ((0, 2), (1, 3)),
           "os.link": ((0, 2), (1, 3)), "os.symlink": ((1, 2),), "os.truncate": ((0, None),), "os.chmod": ((0, 2),),
           "os.utime": ((0, 3),), "shutil.rmtree": ((0, None),)}
ITSELF = ("os.rmdir", "os.remove", "os.rename", "os.link", "os.symlink")     # act on a link and not on its target
SLURM = ("sbatch", "srun", "salloc", "scancel", "scontrol")                 # those that create or change a job
CACHES = ("__pycache__", ".pytest_cache")
_installed = False
_tools: list[Path] = []                                # filled by :func:`install`


class OutsideTemporary(PermissionError):
    """A test tried to write outside its temporary folders."""


def allowed() -> list[Path]:
    """The folders in which tests may write.

    .. code-block:: python

        allowed()[0]        # the base folder of this pytest session
    """
    return [Path(p) for p in os.environ.get(ROOTS, "").split(os.pathsep) if p]


def _tool_folders() -> list[Path]:
    """Places of Python tools that never hold data of a study.

    The search for the temporary folder writes a file under a lock, so this must not run within the hook.
    """
    home, scratch = Path.home(), os.environ.get("SCRATCH")
    return [Path("/dev"), Path("/proc"), Path(tempfile.gettempdir()).resolve(), home / ".cache",
            home / ".config" / "matplotlib", *([Path(scratch).resolve() / ".cache"] if scratch else [])]


def inside(path: str | os.PathLike[str], itself: bool = False) -> bool:
    """Whether the real destination lies in the temporary area; ``itself`` does not follow a link at the end.

    .. code-block:: python

        inside(tmp_path / "x")        # True
    """
    p = Path(path)
    real = Path(os.path.realpath(p.parent)) / p.name if itself else Path(os.path.realpath(p))
    return any(real == r or r in real.parents for r in (*allowed(), *_tools)) or \
        any(part in CACHES for part in real.parts)


def refuse_outside(path: str | os.PathLike[str], what: str, itself: bool = False) -> None:
    """Raise :class:`OutsideTemporary` unless the destination lies in the temporary area.

    .. code-block:: python

        refuse_outside(target, "open for writing")
    """
    if not inside(path, itself):
        raise OutsideTemporary(f"tests may not {what} outside their temporary folders: {path}")


_made: set[str] = set()                          # folders that `fresh_folder` created in this process


def fresh_folder(path: str | os.PathLike[str]) -> Path:
    """Create and return a new folder for synthetic data; a folder that this function made may be written again.

    Raises
    ------
    OutsideTemporary
        If the path contains ``..`` or leads, also through a link, out of the temporary area of this session.
    FileExistsError
        If something else is already there: synthetic data never replace a cache of another origin.

    .. code-block:: python

        out = fresh_folder(cache_directory(s, "train"))
    """
    path = Path(path)
    real = Path(os.path.realpath(path))
    if ".." in path.parts or not any(r in real.parents for r in allowed()):
        raise OutsideTemporary(f"synthetic data may not go to {path}")
    if str(real) in _made and not path.is_symlink():
        return path
    if os.path.lexists(path):
        raise FileExistsError(f"{path} exists; synthetic data never replace it")
    path.mkdir(parents=True)
    _made.add(str(real))
    return path


def _absolute(path: Any, folder: Any) -> str | None:
    """A path of an audit event as text, or ``None`` for an open descriptor."""
    if isinstance(path, int) or path is None:
        return None
    path = os.fsdecode(path)
    if isinstance(folder, int) and folder >= 0 and not os.path.isabs(path):
        return os.path.join(os.path.realpath(f"/proc/self/fd/{folder}"), path)
    return path


def _child(arguments: Any, environment: Any) -> None:
    """Refuse the real scheduler, and code of this project that would write to a runs folder outside the temporary area.
    """
    words = [os.fsdecode(a) for a in ([arguments] if isinstance(arguments, (str, bytes)) else arguments)]
    env = os.environ if environment is None else environment
    if words and Path(words[0]).name in SLURM:
        program = shutil.which(words[0], path=env.get("PATH"))
        if program is not None and not inside(program):
            raise OutsideTemporary(f"tests may not call the real scheduler: {words[:4]}")
    if not any("bragg_spotiflow" in w or f"slurm{os.sep}" in w for w in words):
        return
    runs = env.get(RUNS)
    if not runs or not inside(runs):
        raise OutsideTemporary(f"a child process needs a temporary {RUNS}, not {runs or 'the real one'}: {words[:4]}")


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if event == "open":
        path, _, flags = args
        if isinstance(flags, int) and flags & WRITES and (path := _absolute(path, None)) is not None:
            refuse_outside(path, "open for writing")
    elif event in CHANGES:
        for k, folder in CHANGES[event]:
            path = _absolute(args[k], None if folder is None or folder >= len(args) else args[folder])
            # `mkdir(exist_ok=True)` on an existing folder changes nothing.
            if path is not None and not (event == "os.mkdir" and os.path.isdir(path)):
                refuse_outside(path, event.split(".")[1], event in ITSELF)
    elif event == "subprocess.Popen":
        _child(args[1], args[3])


def _wrap(owner: Any, name: str, position: int, keyword: str, reads: Callable[..., bool] = lambda *a, **k: False
          ) -> None:
    """Check the path of a writer that opens its file in compiled code, where no audit event is raised."""
    original = getattr(owner, name)

    @functools.wraps(original)
    def checked(*args: Any, **kwargs: Any) -> Any:
        target = args[position] if len(args) > position else kwargs.get(keyword)
        if isinstance(target, (str, os.PathLike)) and not reads(*args, **kwargs):
            refuse_outside(target, "write")
        return original(*args, **kwargs)

    setattr(owner, name, checked)


def wrap_compiled_writers() -> None:
    """Check the paths of ``torch.save``, HDF5 files and Parquet tables.

    .. code-block:: python

        wrap_compiled_writers()
    """
    import h5py
    import pandas as pd
    import pyarrow.parquet as pq
    import torch

    _wrap(torch, "save", 1, "f")
    _wrap(h5py.File, "__init__", 1, "name", lambda self, name, mode="r", *a, **k: mode == "r")
    _wrap(pd.DataFrame, "to_parquet", 1, "path")
    _wrap(pq.ParquetWriter, "__init__", 1, "where")


def install(roots: Sequence[str | os.PathLike[str]] | None = None) -> None:
    """Guard this process and its children; ``roots`` are the allowed folders (default: inherited).

    An audit hook cannot be removed, so the guard stays until the process ends.

    .. code-block:: python

        install([config._tmp_path_factory.getbasetemp()])
    """
    global _installed
    if roots is not None:
        os.environ[ROOTS] = os.pathsep.join(os.path.realpath(r) for r in roots)
        here = str(Path(__file__).resolve().parent)
        others = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != here]
        os.environ["PYTHONPATH"] = os.pathsep.join([here, *others])
    if not _installed:
        _tools[:] = _tool_folders()
        sys.addaudithook(_hook)
        _installed = True
