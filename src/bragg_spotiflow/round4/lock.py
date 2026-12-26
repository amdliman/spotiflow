"""The protocol frozen before training and the one lock frozen before any test input is opened.

.. code-block:: python

    freeze_protocol(s, content)                       # before the first fit; later calls must agree
    write_lock(s, content)                            # once; test data open only while it verifies
    verify_lock(s)["content"]["selected"]["challenger"]
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round4.settings import Settings, code_digest, science_sha256, utc


def freeze_protocol(s: Settings, content: Mapping[str, Any]) -> dict[str, Any]:
    """Write ``protocol.json`` once; an existing protocol must have the same science, training code and inputs.

    Raises
    ------
    RuntimeError
        If anything that identifies the run changed: start a new experiment instead.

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
              "code": code_revision(s.layout.project), **{k: v for k, v in content.items() if k != "inputs"}}
    write_json(path, record)
    return record


def frozen(path: Path, content: Mapping[str, Any]) -> dict[str, Any]:
    """Write a decision record once (M0, parent, challenger); a different later decision is an error.

    .. code-block:: python

        frozen(s.layout.parent_path, {"parent": "M3", "rows": rows})
    """
    body = {k: v for k, v in content.items() if k != "created_utc"}
    if path.is_file():
        old = read_json(path)
        if old["content_sha256"] != json_sha256(body):
            raise RuntimeError(f"{path.name} already records another decision; it is never replaced")
        return old
    record = {**body, "created_utc": utc(), "content_sha256": json_sha256(body)}
    write_json(path, record)
    return record


def write_lock(s: Settings, content: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze the final lock: everything the test evaluation depends on.

    .. code-block:: python

        write_lock(s, {"checkpoints": {...}, "cutoffs": {...}, "selected": {...}})["content_sha256"]
    """
    body = dict(content) | {"science_sha256": science_sha256(s), "evaluation_code_sha256": code_digest("evaluation"),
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
    """The lock, after checking its own hash, the present science and analysis code and every locked file.

    Raises
    ------
    PermissionError
        If the lock is missing or anything it covers changed.

    .. code-block:: python

        verify_lock(s)["content_sha256"]
    """
    path = s.layout.lock_path
    if not path.is_file():
        raise PermissionError("no Round 4 lock: the test split stays closed")
    record = read_json(path)
    content = record["content"]
    problems = []
    if json_sha256(content) != record["content_sha256"]:
        problems.append("the lock content does not match its hash")
    if content["science_sha256"] != science_sha256(s):
        problems.append("the configuration changed")
    if content["evaluation_code_sha256"] != code_digest("evaluation"):
        problems.append("the analysis code changed")
    for name, entry in content["checkpoints"].items():
        if not Path(entry["path"]).is_file() or sha256_file(entry["path"]) != entry["sha256"]:
            problems.append(f"checkpoint {name} changed")
    if problems:
        raise PermissionError("the lock does not verify: " + "; ".join(problems))
    return record
