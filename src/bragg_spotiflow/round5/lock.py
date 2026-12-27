"""The protocol frozen before training and the one lock written before any test input or label is opened.

.. code-block:: python

    freeze_protocol(s, content)
    write_lock(s, content)["content_sha256"]
    verify_lock(s)["content"]["systems"]
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round5.settings import CODE, Settings, code_digest, science_sha256, utc

# Steps whose code decides what is measured on test.
LOCKED_CODE = ("training", "proposals", "heads", "evaluation")


def freeze_protocol(s: Settings, content: Mapping[str, Any]) -> dict[str, Any]:
    """Write ``protocol.json`` once; an existing one must have the same science, training code and inputs.

    Raises
    ------
    RuntimeError
        If anything that identifies the run changed: start another experiment instead.

    .. code-block:: python

        freeze_protocol(s, {"inputs": fingerprints, "environment": env})
    """
    identity = {"science_sha256": science_sha256(s), "training_code_sha256": code_digest("training"),
                "inputs": content["inputs"]}
    path = s.layout.protocol_path
    if path.is_file():
        old = read_json(path)
        changed = [k for k in identity if old["identity"].get(k) != identity[k]]
        if changed:
            raise RuntimeError(f"protocol.json was frozen for another {changed}; use a new experiment_id")
        return old
    record = {"identity": identity, "identity_sha256": json_sha256(identity), "created_utc": utc(),
              "code": code_revision(s.layout.project), "code_digests": {k: code_digest(k) for k in CODE},
              **{k: v for k, v in content.items() if k != "inputs"}}
    write_json(path, record)
    return record


def write_lock(s: Settings, content: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze everything the test evaluation depends on; ``content["files"]`` maps names to paths to be hashed.

    Raises
    ------
    RuntimeError
        If a lock with another content exists.

    .. code-block:: python

        write_lock(s, {"systems": [...], "files": {"B0-s0": path}, "cutoffs": {...}})
    """
    files = {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in sorted(content["files"].items())}
    body = dict(content) | {"files": files, "science_sha256": science_sha256(s),
                            "code_sha256": {k: code_digest(k) for k in LOCKED_CODE},
                            "protocol_sha256": read_json(s.layout.protocol_path)["identity_sha256"]}
    path = s.layout.lock_path
    if path.is_file():
        old = read_json(path)
        if old["content_sha256"] != json_sha256(body):
            raise RuntimeError("the lock exists with another content; test data may have been read under it")
        return old
    record = {"content": body, "content_sha256": json_sha256(body), "created_utc": utc(),
              "code": code_revision(s.layout.project)}
    write_json(path, record)
    return record


def verify_lock(s: Settings) -> dict[str, Any]:
    """The lock, after checking its own hash, the present science and code and every locked file.

    Raises
    ------
    PermissionError
        If the lock is missing or anything it covers changed.

    .. code-block:: python

        verify_lock(s)["content_sha256"]
    """
    path = s.layout.lock_path
    if not path.is_file():
        raise PermissionError("no Round 5 lock: the test split stays closed")
    record = read_json(path)
    content = record["content"]
    problems = []
    if json_sha256(content) != record["content_sha256"]:
        problems.append("the lock content does not match its hash")
    if content["science_sha256"] != science_sha256(s):
        problems.append("the configuration changed")
    problems += [f"the {k} code changed" for k in LOCKED_CODE if content["code_sha256"][k] != code_digest(k)]
    for name, entry in content["files"].items():
        if not Path(entry["path"]).is_file() or sha256_file(entry["path"]) != entry["sha256"]:
            problems.append(f"{name} changed")
    if problems:
        raise PermissionError("the lock does not verify: " + "; ".join(problems))
    return record
