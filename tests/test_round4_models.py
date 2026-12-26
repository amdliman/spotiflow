"""Architecture invariants, the label-free inference path, coverage targets and consistency targets."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest
import torch
from round4_helpers import probe_disk

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.model import build_model
from bragg_spotiflow.round4.consistency import REASONS, consistency_loss, teacher_frame, unique_detections
from bragg_spotiflow.round4.coverage import IGNORE, class_weights, coverage_classes, coverage_sum, footprint
from bragg_spotiflow.round4.models import build_detector, build_readout
from bragg_spotiflow.round4.predict import detect
from bragg_spotiflow.round4.settings import arm_spec, load_settings


@pytest.fixture(scope="module")
def s() -> Any:
    return load_settings()


def inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    x = torch.rand(1, 1, 256, 256)
    probe = torch.from_numpy(probe_disk(5.0))[None, None]
    return x, torch.tensor([2.0]), probe


def run(model: torch.nn.Module, x: torch.Tensor, angle: torch.Tensor, probe: torch.Tensor, **kw: Any
        ) -> dict[str, Any]:
    with torch.no_grad():
        vector = model.embed_probe(probe) if model.needs_probe else None
        return model.eval()(x, angle, vector, supervised=1, **kw)[0]


def test_shared_initial_states_and_identities(s: Any) -> None:
    x, angle, probe = inputs()
    reference, _ = build_model(s.v2, "random", 0)
    with torch.no_grad():
        want = reference.eval()(x)
    models = {arm: build_detector(s, arm_spec(s, arm), 0) for arm in ("M0", "M2", "M3", "M4", "M5")}
    m0 = run(models["M0"], x, angle, probe)
    assert torch.equal(m0["heatmaps"][0], want["heatmaps"][0]) and torch.equal(m0["flow"], want["flow"])
    for arm in ("M2", "M3"):                       # conditioning starts as the identity
        assert torch.equal(run(models[arm], x, angle, probe)["heatmaps"][0], m0["heatmaps"][0])
    m4 = run(models["M4"], x, angle, probe)
    assert torch.equal(run(models["M5"], x, angle, probe)["heatmaps"][0], m4["heatmaps"][0])
    weights = models["M5"].gate_weights
    assert torch.allclose(weights.sum(1), torch.ones_like(weights[:, 0]), atol=1e-6)
    with torch.no_grad():                          # once the FiLM layers move, angle and probe matter
        for name, p in models["M3"].named_parameters():
            if "film" in name:
                p.add_(0.05)
    moved = run(models["M3"], x, angle, probe)["heatmaps"][0]
    assert not torch.equal(moved, run(models["M3"], x, torch.tensor([4.0]), probe)["heatmaps"][0])
    other = torch.from_numpy(probe_disk(9.0))[None, None]
    assert not torch.equal(moved, run(models["M3"], x, angle, other)["heatmaps"][0])


def test_disabled_heads_and_detached_strength_get_no_gradient(s: Any) -> None:
    x, angle, _ = inputs()
    model = build_detector(s, arm_spec(s, "M1"), 0).train()
    out, features = model(x, angle, None, supervised=2)
    build_readout(s, 0)(features.detach()).sum().backward()
    assert all(p.grad is None for p in model.parameters())           # the readout trains on detached features
    sum(h.sum() for h in out["heatmaps"]).backward()
    unused = [n for n, p in model.named_parameters() if p.grad is None]
    assert any("heads.2" in n for n in unused) and any("heads.3" in n for n in unused)
    assert not any("down_blocks" in n for n in unused)


def test_deployment_takes_only_measurement_probe_and_angle() -> None:
    assert list(inspect.signature(detect).parameters) == ["s", "model", "head", "meas", "probe", "angle_mrad",
                                                          "threshold"]


def test_coverage_keeps_the_orientation_of_an_asymmetric_footprint() -> None:
    probe = np.zeros((256, 256))
    probe[100:105, 100] = 1.0           # an L: down, then right at the bottom
    probe[104, 101:104] = 1.0
    fp = footprint(probe, 0.5)
    assert fp.pixels == 8
    total = coverage_sum(np.array([fp.centroid]), fp)
    np.testing.assert_allclose(total, (probe > 0).astype(float), atol=1e-9)          # no flip, no transpose
    shifted = coverage_sum(np.array([[fp.centroid[0] + 20.25, fp.centroid[1] - 7.5]]), fp)
    assert shifted.sum() == pytest.approx(8.0)
    rows, cols = np.nonzero(shifted)
    assert (shifted * np.mgrid[:256, :256][0]).sum() / 8 == pytest.approx((np.nonzero(probe)[0].mean()) + 20.25)
    assert rows.min() >= 120 and cols.min() >= 92
    edge = coverage_sum(np.array([[0.0, 100.0]]), fp)
    assert 0 < edge.sum() < 8 and edge[-5:].sum() == 0                                # clipped, never wrapped


def test_coverage_classes_and_ignored_pixels() -> None:
    fp = footprint(probe_disk(3.0), 0.5)
    everywhere = np.ones((256, 256), bool)
    centers = np.array([[50.0, 50.0], [50.0, 52.0], [50.0, 54.0], [50.0, 53.0]])
    classes = coverage_classes(centers, np.empty((0, 2)), fp, everywhere)
    assert classes[50, 52] == 3 and classes[50, 47] == 1 and classes[10, 10] == 0
    assert set(np.unique(classes)) <= {0, 1, 2, 3}
    masked = coverage_classes(centers, np.array([[50.0, 80.0]]), fp, geometric_mask(4.0))
    assert masked[50, 80] == IGNORE and masked[128, 128] == IGNORE and masked[50, 50] != IGNORE
    weights = class_weights([9000, 900, 90, 0], 5.0)
    assert weights[3] == 0 and weights[2] / weights[0] == pytest.approx(5.0)
    assert (weights * np.array([9000, 900, 90, 0])).sum() / 9990 == pytest.approx(1.0)


def views() -> dict[int, dict[str, np.ndarray]]:
    refs = np.array([[60.0, 60.0], [60.0, 90.0], [90.0, 60.0], [90.0, 90.0]])
    empty = np.empty((0, 2))

    def view(det: list[list[float]], score: list[float], unresolved: np.ndarray = empty) -> dict[str, np.ndarray]:
        return {"refs": refs, "unresolved": unresolved, "det": np.array(det), "score": np.array(score)}

    return {1: view([[60.3, 60.0], [60.0, 90.4], [90.0, 60.2], [90.0, 59.8]], [2.0, 1.0, 5.0, 5.0]),
            2: view([[60.0, 61.5]], [9.0]),
            4: view([[60.0, 60.4], [60.0, 90.0], [90.0, 90.0]], [2.0, 3.0, 4.0],
                    np.array([[90.5, 90.0]]))}


def test_teacher_sources_are_rejected_for_the_right_reasons() -> None:
    cfg = dict(load_settings().r4["consistency"]) | {"ignore_radius_px": 2.0}
    targets, reason = teacher_frame(views(), 2, geometric_mask(2.0), np.zeros((256, 256), bool), cfg)
    names = [REASONS[r] for r in reason]
    # Site 0: equal scores at 1 and 4 mrad, the smaller angle wins; site 1: the higher score (4 mrad) wins.
    assert names[:2] == ["supported", "supported"] and targets["source"].tolist() == [1, 4]
    np.testing.assert_allclose(targets["target"], [[60.3, 60.0], [60.0, 90.0]], atol=1e-6)
    # Site 2 has two detections within 1 px at 1 mrad; site 3 is unresolved in the 4 mrad view and unmatched at 1.
    assert names[2] == "no_unique_detection" and names[3] in ("no_unique_detection", "unresolved_near_site")
    # The destination is never its own source: its detection 1.5 px away changes nothing.
    assert 2 not in targets["source"]
    assert unique_detections(np.array([[5.0, 5.0], [5.0, 6.0]]), np.array([[5.0, 5.5]]), 1.0).tolist() == [-1, -1]


@pytest.mark.parametrize("target", [(61.0, 60.0), (60.0, 61.0)])
def test_consistency_loss_follows_sign_and_axis_and_ignores_the_teacher(target: tuple[float, float]) -> None:
    logits = torch.full((1, 1, 256, 256), -20.0)
    logits[0, 0, int(target[0]), int(target[1])] = 20.0
    logits.requires_grad_(True)
    batch = {"cons_ref": torch.tensor([[60, 60]]), "cons_target": torch.tensor([target]).requires_grad_(False),
             "cons_mask": torch.tensor([2**25 - 1]), "cons_batch": torch.tensor([0])}
    assert consistency_loss(logits, batch, 1.0, 0.5, 1.0).item() < 1e-6             # identical location
    mirrored = batch | {"cons_target": 120.0 - batch["cons_target"]}
    loss = consistency_loss(logits, mirrored, 1.0, 0.5, 1.0)
    assert loss.item() == pytest.approx((2.0 - 0.25) / 2, abs=1e-4)                  # 2 px off along one axis
    loss.backward()
    assert logits.grad is not None and mirrored["cons_target"].grad is None
    empty = {k: v[:0] for k, v in batch.items()}
    assert consistency_loss(logits, empty, 0.0, 0.5, 1.0).item() == 0.0
