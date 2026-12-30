"""The immutable manifest of Run 1 and its checks before and during Run 2.

The manifest is written by the last CPU step of Run 1, after the recount agreed. It names every weight file, scale,
cutoff, recipe and digest of code and settings, and in the same record the whole decision: the selected pipeline, the
claims, both possible confirmations with their controls, contrasts and omissions, and whether FCU-Net takes part. The
decision is derived again from the verified effects by the fixed rules, so no field of the manifest is taken on trust.
The launcher locks one confirmation, by its cost alone, before any test array is read. Anything that changed since then
stops Run 2.

.. code-block:: python

    freeze(s)["contents"]["decision"]["selected"]
    lock(s, seconds_left=2600)["systems"]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.prepare import PACKAGES, _version
from bragg_spotiflow.rotated import decide as D
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.guard import MANIFEST, authorized
from bragg_spotiflow.rotated.settings import CODE, FITTED, SHARED, Study, code_digest, finished, science_sha256, utc
from bragg_spotiflow.rotated.training import check_forks
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.settings import fit_name

STEPS = ("census", "integrity", "calibration", "references", "capacity", "schedule", "protocol", "plan",
         "fcunet-reference", "fcunet-acceptance", "fcunet-list", "choices", "decisions", "recount")
"""Finished units whose records enter the manifest beside the fits."""
RULE = "the full confirmation if its forecast fits the GPU balance, otherwise the minimum"


def decision(s: Study) -> dict[str, Any]:
    """What Run 1 decided and what Run 2 may test, derived from the effects in ``decisions.json`` by the fixed rules.

    Raises
    ------
    RuntimeError
        If the file states another verdict, selection or confirmation than its own effects give.

    .. code-block:: python

        decision(s)["confirmation"]["minimum"]["contrasts"]
    """
    from bragg_spotiflow.rotated.evaluate import fcunet_reason  # it imports this module

    s = s.first
    record, reason = read_json(s.layout.root / "decisions.json"), fcunet_reason(s)
    rules, least, verdicts = s.cfg["rules"], float(s.cfg["evaluation"]["min_valid_fraction"]), {}
    for pair in D.CONTRASTS:
        known = record["comparisons"][" - ".join(pair)]
        closed = known["primary"] is None or (reason and D.FCUNET in pair)
        verdicts[pair] = {"verdict": "unresolved", "passed": False} if closed else D.verdict(
            known["primary"], known["guards"], rules, least)
    selected = D.select(verdicts, record["primary_scores"])["selected"]
    own = {"selected": selected, "claims": {" - ".join(k): v["verdict"] for k, v in verdicts.items()},
           "confirmation": D.confirmation_sets(selected, record["primary_scores"], verdicts, not reason)}
    stated = {"selected": record["selected"], "confirmation": record["confirmation"],
              "claims": {k: v["verdict"] for k, v in record["comparisons"].items()}}
    wrong = [k for k in own if json_sha256(own[k]) != json_sha256(stated[k])]
    if wrong or record["fcunet_reason"] != reason:
        raise RuntimeError(f"decisions.json contradicts the fixed rules in {', '.join(wrong) or 'the use of FCU-Net'}")
    return own | {"fcunet": {"eligible": not reason, "reason": reason}, "controls": D.CONTROLS,
                  "contrasts": D.CONTRASTS, "rule": RULE}


def contents(s: Study) -> dict[str, Any]:
    """Everything that Run 2 may not find changed, read from the files of Run 1 as they are now.

    Raises
    ------
    RuntimeError
        If a unit of Run 1 is missing, stale or altered.

    .. code-block:: python

        contents(s)["fits"]["ordinary-s0"]
    """
    from bragg_spotiflow.rotated.evaluate import choices_of  # it imports this module

    s = s.first
    fits = {fit_name(k, seed): finished(s, f"fit-{fit_name(k, seed)}", hashes=True) for seed in s.seeds
            for k in (SHARED, *FITTED)}
    units = {k: finished(s, k, hashes=True) for k in STEPS}
    return {
        "experiment_id": s.cfg["experiment_id"], "science_sha256": science_sha256(s),
        "confirmation_science_sha256": science_sha256(s.confirmation),
        "code": {k: code_digest(k) for k in CODE if k != "export"}, "versions": {k: _version(k) for k in PACKAGES},
        "fits": {k: v["record"]["checkpoint_sha256"] for k, v in fits.items()},
        "units": {k: json_sha256([v["outputs"], v["record"]]) for k, v in units.items()},
        "calibration_sha256": sha256_file(s.layout.measure / "kernels.npz"),
        "fcunet_weights_sha256": sha256_file(s.layout.fcunet / "weights.npz"),
        "choices": choices_of(s), "decision": decision(s), "plan": units["plan"]["record"]["plan"],
        "queries": units["capacity"]["record"]["queries"]["value"], "seeds": s.seeds}


def changes(record: Mapping[str, Any], now: Mapping[str, Any]) -> list[str]:
    """Parts of a manifest that differ from the present ``contents`` of Run 1. Undefined values equal each other.

    .. code-block:: python

        changes(read_json(path), contents(s))        # []
    """
    old = record.get("contents", {})
    wrong = [k for k in sorted({*old, *now}) if json_sha256(old.get(k)) != json_sha256(now.get(k))]
    if set(record) != {"created_utc", "contents", "contents_sha256"}:
        wrong.append("the fields of the manifest")
    if json_sha256(old) != record.get("contents_sha256"):
        wrong.append("the digest of the manifest")
    return wrong


def freeze(s: Study) -> dict[str, Any]:
    """Check the paired design and write the manifest once; a later call only compares it with the files.

    Raises
    ------
    Blocked
        If the fits of a seed did not share their start, or an existing manifest no longer fits its files. It is never
        replaced here: whoever wants to freeze Run 1 again moves the old one away, which voids an authorization.

    .. code-block:: python

        freeze(s)["contents"]["decision"]["confirmation"]["full"]["systems"]
    """
    wrong = [f"seed {k}: {text}" for k in s.seeds for text in check_forks(
        {x: read_json(s.layout.fit_dir(x, k) / "done.json") for x in (SHARED, *FITTED)})]
    if wrong:
        raise Blocked("the paired design is broken: " + "; ".join(wrong))
    path, now = s.layout.root / MANIFEST, contents(s)
    if path.is_file():
        old = read_json(path)
        if changed := changes(old, now):
            raise Blocked(f"Run 1 was frozen before and differs now in {', '.join(changed)}. The manifest is not "
                          f"replaced; move {path} away to freeze this result instead")
        return old
    write_json(path, {"created_utc": utc(), "contents": now, "contents_sha256": json_sha256(now)})
    return read_json(path)


def verify_frozen(s: Study) -> dict[str, Any]:
    """The manifest behind an authorized confirmation, after comparing all of it with the files of Run 1.

    Raises
    ------
    Blocked
        If any weight, scale, choice, code or package changed.

    .. code-block:: python

        verify_frozen(s.confirmation)["contents"]["decision"]["selected"]
    """
    authorized(s)
    return unchanged(s)


def unchanged(s: Study) -> dict[str, Any]:
    """The manifest of Run 1, or :class:`Blocked` if any of it differs from what the files give now.

    .. code-block:: python

        unchanged(s)["contents"]["decision"]["confirmation"]
    """
    path = s.first.layout.root / MANIFEST
    if not path.is_file():
        raise Blocked("Run 1 is not finished: it has no frozen manifest")
    record = read_json(path)
    try:
        now = contents(s)
    except RuntimeError as err:
        raise Blocked(f"the frozen Run 1 is stale: {err}") from None
    if changed := changes(record, now):
        raise Blocked(f"the frozen Run 1 changed in {', '.join(changed)}; Run 2 stays closed")
    return record


def lock(s: Study, seconds_left: float) -> dict[str, Any]:
    """The confirmation that the GPU balance allows: all five pipelines, or the locked minimum.

    Raises
    ------
    Blocked
        If not even the minimum fits; Run 1 then stays exploratory.

    .. code-block:: python

        lock(s, 3000.0)["kind"]        # 'full' or 'minimum'
    """
    sets: Mapping[str, Any] = unchanged(s)["contents"]["decision"]["confirmation"]
    whole = P.forecast(s.confirmation, (0, 0), "confirm")
    need = {}
    for kind in ("full", "minimum"):
        # The forecast covers all trained systems; what the minimum leaves out is taken off.
        less = sum(u["seconds"] for u in whole["units"] if u.get("system") in FITTED
                   and u["system"] not in sets[kind]["systems"])
        need[kind] = whole["with_margin"] - less * float(s.cfg["resources"]["margin"])
        if need[kind] <= seconds_left:
            return dict(sets[kind]) | {"kind": kind, "needed_seconds": need[kind], "seconds_left": seconds_left}
    raise Blocked(f"the smallest confirmation needs {need['minimum'] / 3600:.2f} GPU-h, but only "
                  f"{seconds_left / 3600:.2f} h are left; Run 1 stays exploratory")


__all__ = ["RULE", "STEPS", "changes", "contents", "decision", "freeze", "lock", "unchanged", "verify_frozen"]
