"""The protocol frozen before the first fit and the lock written before any test image or label is opened.

.. code-block:: python

    freeze_protocol(s, inputs, environment)
    write_lock(s, content)["content_sha256"]
    verify_lock(s)["content"]["fits"]
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round6.grids import coefficients
from bragg_spotiflow.round6.settings import CODE, Settings, code_digest, science_sha256, utc

LOCKED_CODE = ("training", "inference", "evaluation")          # steps whose code decides what is measured on test


def freeze_protocol(s: Settings, inputs: Mapping[str, Any], environment: Mapping[str, Any]) -> dict[str, Any]:
    """Write ``protocol.json`` once: science, training code, data digests, metrics and decision rules.

    Raises
    ------
    RuntimeError
        If the run was frozen for something else and has started training.

    .. code-block:: python

        freeze_protocol(s, {"labels": digests}, environment_report(s.v2))
    """
    identity = {"science_sha256": science_sha256(s), "training_code_sha256": code_digest("training"),
                "inputs": dict(inputs)}
    path = s.layout.protocol_path
    if path.is_file():
        old = read_json(path)
        changed = [k for k in identity if old["identity"].get(k) != identity[k]]
        if not changed:
            return old
        if any(s.layout.fits.glob("*/fit.json")):
            raise RuntimeError(f"protocol.json was frozen for another {changed} and fits exist; use a new "
                               "experiment_id")
    record = {"identity": identity, "identity_sha256": json_sha256(identity), "created_utc": utc(),
              "code": code_revision(s.layout.project), "code_digests": {k: code_digest(k) for k in CODE},
              "environment": dict(environment), "coefficients": {
                  k: {str(side): c for side, c in coefficients(s.r6, k).items()} for k in s.r6["systems"]},
              "evaluation": s.r5["evaluation"], "rules": s.r6["rules"], "plans": s.r6["plans"]}
    write_json(path, record)
    return record


def write_lock(s: Settings, content: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze everything the test evaluation depends on; ``content["files"]`` maps names to paths to be hashed.

    Raises
    ------
    RuntimeError
        If a lock with another content exists.

    .. code-block:: python

        write_lock(s, {"fits": [["MS4", 0]], "files": {"MS4-s0": path}, "cutoffs": {...}})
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
        If the lock is missing or anything it covers changed: the test split stays closed.

    .. code-block:: python

        verify_lock(s)["content_sha256"]
    """
    path = s.layout.lock_path
    if not path.is_file():
        raise PermissionError("no Round 6 lock: the test split stays closed")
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


__all__ = ["freeze_protocol", "verify_lock", "write_lock"]
