"""The four-grid loss of the study: pixel weights, masks, split batches, and equality with the earlier training path."""

from __future__ import annotations

import math

import pytest
import torch
from hr_small_helpers import copied, sliced, small_batch, tiny_study

from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy
from bragg_spotiflow.loss import denominators, merge_denominators
from bragg_spotiflow.round4.models import Detector
from bragg_spotiflow.round5.loss import detector_loss
from bragg_spotiflow.round5.predict import ARCHITECTURE

POLICY = T.Policy("fp32", 2, 2)


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> HRStudy:
    return tiny_study(tmp_path_factory.mktemp("loss"))


@pytest.fixture
def arm(s: HRStudy) -> T.Arm:
    return T.Arm(s, "spotiflow", 100, "cpu", POLICY)


def flat(y: float, logit: float, error: float = 0.5, valid: float = 1.0, side: int = 8
         ) -> tuple[dict, dict[str, torch.Tensor]]:
    """Outputs and targets that are constant over every grid; the first flow component is off by ``error``."""
    z = [torch.full((1, 1, side >> k, side >> k), logit, requires_grad=True) for k in range(4)]
    batch = {f"heatmap_lv{k}": torch.full_like(z[k], y).detach() for k in range(4)}
    batch |= {f"valid_lv{k}": torch.full_like(z[k], valid).detach() for k in range(4)}
    batch["flow"] = torch.zeros(1, 3, side, side)
    flow = torch.zeros(1, 3, side, side)
    flow[:, 0] = error
    return {"heatmaps": z, "flow": flow.requires_grad_(), "extra": {}}, batch


@pytest.mark.parametrize(("y", "logit", "weight"), [
    (0.0, -1.0, 1), (0.0, 0.01, 11), (0.01, -1.0, 11), (0.01, 0.01, 11), (0.0, 0.0, 1), (0.0099, 0.0099, 1)])
def test_the_pixel_weight_follows_target_and_raw_logit(arm: T.Arm, y: float, logit: float, weight: int) -> None:
    """The limit holds for the logit itself: a logit of 0, half a probability, is not above 0.01."""
    out, batch = flat(y, logit)
    terms = arm.losses(out, batch, denominators(batch, 4))
    bce = math.log1p(math.exp(logit)) - y * logit
    assert float(terms["raw_256"]) == pytest.approx(weight * bce, rel=1e-5)
    assert float(terms["flow"]) == pytest.approx(weight * 0.5 / 3, rel=1e-5)             # same weight, mean over 3
    assert [float(terms[f"raw_{n}"]) for n in (128, 64, 32)] == pytest.approx([bce] * 3, rel=1e-5)     # no weight
    assert float(terms["loss"]) == pytest.approx(weight * (bce + 0.5 / 3) + bce * (1 / 4 + 1 / 16 + 1 / 64), rel=1e-5)


def test_a_confident_background_pixel_weighs_on_heatmap_and_flow(arm: T.Arm) -> None:
    out, batch = flat(0.0, -2.0, error=0.0)
    with torch.no_grad():
        out["heatmaps"][0][0, 0, 2, 3], out["flow"][0, :, 2, 3] = 3.0, torch.tensor([0.3, 0.0, 0.0])
        out["flow"][0, :, 5, 5] = torch.tensor([0.3, 0.0, 0.0])
    terms = arm.losses(out, batch, denominators(batch, 4))
    assert float(terms["flow"]) == pytest.approx((11 + 1) * 0.3 / (3 * 64), rel=1e-5)
    terms["loss"].backward()
    g = out["flow"].grad[0, 0]
    assert float(g[2, 3] / g[5, 5]) == pytest.approx(11)


def test_masked_pixels_have_no_gradient_and_empty_masks_no_loss(arm: T.Arm) -> None:
    out, batch = flat(0.5, 1.0)
    for k in range(4):
        batch[f"valid_lv{k}"][..., 0] = 0
    arm.losses(out, batch, denominators(batch, 4))["loss"].backward()
    for v in (*out["heatmaps"], out["flow"]):
        assert not v.grad[..., 0].any()
    assert all(v.grad[..., 1:].any() for v in (*out["heatmaps"][:3], out["flow"][:, :1])if v.shape[-1] > 1 and
               v.grad is not None)
    out, batch = flat(0.5, 1.0, valid=0.0)
    terms = arm.losses(out, batch, denominators(batch, 4))
    terms["loss"].backward()
    assert float(terms["loss"]) == 0 and not out["flow"].grad.any() and not out["heatmaps"][0].grad.any()


def test_the_means_belong_to_the_whole_update(arm: T.Arm) -> None:
    """Images with unequal, and with empty, masks give the same loss and gradient in any split."""
    batch = small_batch(4)
    batch["valid_lv0"][1] = 0                                        # one image without a valid pixel on any grid
    for k in (1, 2, 3):
        batch[f"valid_lv{k}"][1] = 0
    assert len({float(v.sum()) for v in batch["valid_lv0"]}) == 4
    z = {"heatmaps": [torch.randn_like(batch[f"heatmap_lv{k}"].float()) for k in range(4)], "extra": {},
         "flow": torch.nn.functional.normalize(torch.randn_like(batch["flow"].float()), dim=1)}
    found = []
    for sizes in ((4,), (2, 2), (1, 1, 1, 1), (3, 1)):
        parts = sliced(batch, *sizes)
        den = merge_denominators([denominators(p, 4) for p in parts])
        own = {"heatmaps": [v.clone().requires_grad_() for v in z["heatmaps"]], "flow": z["flow"].clone(
            ).requires_grad_()}
        total, at = 0.0, 0
        for p, n in zip(parts, sizes, strict=True):
            out = {"heatmaps": [v[at:at + n] for v in own["heatmaps"]], "flow": own["flow"][at:at + n], "extra": {}}
            loss = arm.losses(out, p, den)["loss"]
            loss.backward()
            total, at = total + float(loss), at + n
        found.append((total, [v.grad for v in (*own["heatmaps"], own["flow"])]))
    for total, grads in found[1:]:
        assert total == pytest.approx(found[0][0], rel=1e-6)
        assert all(torch.allclose(a, b, atol=1e-9) for a, b in zip(grads, found[0][1], strict=True))


@pytest.mark.parametrize("system", SYSTEMS)
def test_accumulated_gradients_equal_those_of_one_batch(s: HRStudy, system: str) -> None:
    """With fixed statistics and no random layers; in training mode only the batch normalization makes a difference."""
    batch, arm = small_batch(4), T.Arm(s, system, 100, "cpu", POLICY)

    def gradients(sizes: tuple[int, ...]) -> torch.Tensor:
        parts = sliced(batch, *sizes)
        den = merge_denominators([denominators(p, 4) for p in parts])
        arm.model.zero_grad(set_to_none=True)
        for p in parts:
            arm.losses(arm.forward(p), p, den)["loss"].backward()
        return torch.cat([p.grad.flatten() for p in arm.model.parameters() if p.grad is not None])

    arm.model.eval()
    whole, split = gradients((4,)), gradients((2, 2))
    assert float((whole - split).norm() / whole.norm()) < 1e-4
    arm.model.train()
    for m in arm.model.modules():                                                     # leave out the random layers
        if type(m).__name__ in ("DropPath", "Dropout"):
            m.eval()
    whole, split = gradients((4,)), gradients((2, 2))
    apart = float((whole - split).norm() / whole.norm())
    assert (apart > 1e-3) if any(isinstance(m, torch.nn.BatchNorm2d) for m in arm.model.modules()) else apart < 1e-4


def test_the_unet_trains_exactly_as_before(s: HRStudy, arm: T.Arm) -> None:
    """Outputs, loss, gradients and one update of the detector and loss of the earlier rounds on the same tensors."""
    batch = small_batch(2)
    old = Detector(s, ARCHITECTURE, 0).train()
    missing = set(old.state_dict()) - set(arm.model.state_dict())
    assert missing and all(k.startswith(("net._post.heads.4", "net._post.last_convs.4")) for k in missing)
    old.load_state_dict(arm.model.state_dict() | {k: old.state_dict()[k] for k in missing})
    lc, t = s.v2["loss"], s.v2["train"]
    optimizer = torch.optim.AdamW([p for k, p in old.named_parameters() if k not in missing], lr=t["lr"],
                                  betas=tuple(t["betas"]), weight_decay=t["weight_decay"])
    before = copied(arm.model.state_dict())
    new = arm.step([batch], 0)
    out = old(batch["img"], batch["angle"], None, supervised=4)
    out = out[0] if isinstance(out, tuple) else out
    own = {"heatmaps": out["heatmaps"][:4], "flow": out["flow"]}
    terms = detector_loss(own, batch, denominators(batch, 4), float(lc["pos_weight"]), float(lc["positive_threshold"]))
    terms["loss"].backward()
    for g in optimizer.param_groups:
        g["lr"] = arm.optimizer.param_groups[0]["lr"]
    optimizer.step()
    assert new["loss"] == float(terms["loss"].detach()) and new["flow"] == float(terms["flow"].detach())
    after = old.state_dict()
    for k, v in arm.model.state_dict().items():
        assert torch.equal(v, after[k]), k
    assert any(not torch.equal(v, before[k]) for k, v in arm.model.state_dict().items())


@pytest.mark.parametrize("system", SYSTEMS)
def test_every_system_learns_a_small_pattern(s: HRStudy, system: str) -> None:
    """Two images at the learning rate of the study: the sites stand out in evaluation mode. The weights are dropped."""
    batch, arm = small_batch(2, 32, seed=3), T.Arm(s, system, 150, "cpu", POLICY)
    losses = [arm.step([batch], k)["loss"] for k in range(150)]
    with torch.no_grad():
        z = arm.model.eval()(batch["img"], batch["angle"])["heatmaps"][0]
    valid = batch["valid_lv0"].bool()
    on, off = z[valid & (batch["heatmap_lv0"] > 0.6)], z[valid & (batch["heatmap_lv0"] < 0.01)]
    assert losses[-1] < 0.2 * losses[0] and float(on.mean()) > float(off.mean()) + 1.0
