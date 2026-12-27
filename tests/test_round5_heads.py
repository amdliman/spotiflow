"""Candidate heads of Round 5: identity at the start, isolation of frames, permutation, labels and context swap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from round5_helpers import tiny_round5

from bragg_spotiflow.round5 import heads as H
from bragg_spotiflow.round5.settings import Settings

COUNTS = (7, 0, 120, 1, 61)


def proposals(seed: int = 0, counts: tuple[int, ...] = COUNTS) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Random candidates of five frames (one empty) with equal scores among them."""
    rng = np.random.default_rng(seed)
    parts = []
    for f, n in enumerate(counts):
        cells = rng.choice(64 * 64, n, replace=False)
        anchor = np.column_stack(np.divmod(cells, 64)) * 3 + 20
        score = np.sort(np.round(rng.normal(0, 2, n), 1))[::-1]
        part = pd.DataFrame({"frame": f, "site": np.arange(n), "anchor_row": anchor[:, 0], "anchor_col": anchor[:, 1],
                             "row": anchor[:, 0] + rng.uniform(-0.5, 0.5, n),
                             "col": anchor[:, 1] + rng.uniform(-0.5, 0.5, n), "score": score.astype(np.float32),
                             "I": rng.uniform(0, 0.1, n), "C": rng.normal(0, 0.01, n), "valid_I": rng.random(n) > 0.1,
                             "lattice_px": np.where(rng.random(n) > 0.5, rng.uniform(0, 5, n), np.nan)})
        part["valid_C"] = part["valid_I"] & (rng.random(n) > 0.1)
        part.loc[~part["valid_I"], "I"] = np.nan
        part.loc[~part["valid_C"], "C"] = np.nan
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    return table, rng.normal(0, 1, (len(table), 32)).astype(np.float32), np.array([1, 2, 4, 1, 2], float)[:len(counts)]


def trained(s: Settings, kind: str, features: int) -> H.Head:
    """A head whose last layer no longer returns zero."""
    head = H.build_head(s, kind, 0, features)
    torch.manual_seed(9)
    torch.nn.init.normal_(head.leave.weight, std=0.5)
    return head.eval()


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Settings, H.Tokens, H.Standardizer]:
    s = tiny_round5(tmp_path)
    tokens = H.Tokens.build(*proposals(), offset=7.55e-5)
    return s, tokens, H.Standardizer.fit(tokens)


def width(stats: H.Standardizer, tokens: H.Tokens, kind: str) -> int:
    return stats.apply(tokens, slice(0, 1), kind == "R2").shape[1]


def test_parameters_match_and_scores_start_as_the_raw_logits(setup) -> None:
    s, tokens, stats = setup
    sizes = {}
    for kind in H.HEADS:
        head = H.build_head(s, kind, 0, width(stats, tokens, kind))
        sizes[kind] = H.parameters(head)
        assert np.array_equal(H.score_tokens(s, head, tokens, stats, "cpu"), tokens.logit)
    assert abs(sizes["R3"] - sizes["R1"]) <= s.r5["heads"]["parameter_tolerance"] * sizes["R1"]
    # R1 and R3 read the same inputs; only R2 also gets the lattice residual and its flag.
    assert width(stats, tokens, "R1") == width(stats, tokens, "R3") == width(stats, tokens, "R2") - 2


@pytest.mark.parametrize("kind", H.HEADS)
def test_frames_are_scored_alone_whatever_their_batch(setup, kind: str) -> None:
    s, tokens, stats = setup
    head = trained(s, kind, width(stats, tokens, kind))
    together = head(H.make_batch(s, tokens, stats, [0, 1, 2, 3, 4], kind, "cpu")).detach().numpy()
    alone = np.concatenate([head(H.make_batch(s, tokens, stats, [f], kind, "cpu")).detach().numpy()
                            for f in range(5)])
    shuffled = head(H.make_batch(s, tokens, stats, [4, 2, 0], kind, "cpu")).detach().numpy()
    np.testing.assert_allclose(together, alone, atol=2e-5)
    parts = [alone[tokens.offsets[f]:tokens.offsets[f + 1]] for f in (4, 2, 0)]
    np.testing.assert_allclose(shuffled, np.concatenate(parts), atol=2e-5)
    assert np.abs(together - tokens.logit).max() > 0.1
    np.testing.assert_allclose(H.score_tokens(s, head, tokens, stats, "cpu"), together, atol=2e-5)


@pytest.mark.parametrize("kind", H.HEADS)
def test_candidate_order_does_not_matter(setup, kind: str) -> None:
    s, _, stats = setup
    table, vectors, alphas = proposals()
    head = trained(s, kind, 37 if kind != "R2" else 39)
    rng = np.random.default_rng(4)
    order = np.concatenate([rng.permutation(np.flatnonzero(table["frame"].to_numpy() == f)) for f in range(5)])
    scores = [H.score_tokens(s, head, H.Tokens.build(t.reset_index(drop=True), v, alphas, 7.55e-5), stats, "cpu")
              for t, v in ((table, vectors), (table.iloc[order], vectors[order]))]
    np.testing.assert_allclose(scores[1], scores[0][order], atol=3e-5)


def test_partner_lists_are_the_prescribed_ones(setup) -> None:
    _, tokens, _ = setup
    a, b = tokens.offsets[2:4]
    index, mask = H.neighbours(*(torch.from_numpy(v[a:b]) for v in (tokens.anchor, tokens.position, tokens.logit)),
                               32, 16)
    position, anchor, logit = tokens.position[a:b], tokens.anchor[a:b], tokens.logit[a:b]
    top = sorted(range(b - a), key=lambda k: (-logit[k], *anchor[k]))[:16]
    for i in range(b - a):
        d = np.hypot(*(position.astype(np.float64) - position[i]).T)
        near = sorted((k for k in range(b - a) if k != i), key=lambda k: (d[k], *anchor[k]))[:32]
        assert index[i][mask[i]].tolist() == [i, *near, *(k for k in top if k != i and k not in near)]


def test_labels_ignore_absorbed_and_duplicate_candidates_and_frames_weigh_the_same(setup) -> None:
    target = torch.tensor([1, 0, 0, -1, 1, -1, -1])
    score = torch.tensor([0.3, -0.2, 1.0, 9.0, 0.5, 7.0, 8.0], requires_grad=True)
    loss = H.head_loss(score, target, [4, 1, 2], 2.0)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    expected = (bce(score[:3], torch.tensor([1.0, 0, 0])) + bce(score[4:5], torch.tensor([1.0]))) / 2
    assert loss.item() == pytest.approx(expected.item())
    loss.backward()
    assert score.grad[[3, 5, 6]].abs().sum() == 0
    empty = H.head_loss(torch.zeros(3, requires_grad=True), torch.full((3,), -1), [3], 1.0)
    empty.backward()
    assert empty.item() == 0


def test_fit_is_reproducible_and_heads_share_the_frame_order(setup) -> None:
    s, tokens, stats = setup
    s.r5["heads"] |= {"epochs": 3, "frames_per_batch": 2}
    target = np.where(tokens.logit > 0, 0, 1).astype(np.int8)        # the reverse of the raw ranking
    target[::9] = -1
    torch.use_deterministic_algorithms(True, warn_only=True)
    for kind in ("R1", "R3"):
        head, history = H.fit_head(s, kind, 0, tokens, target, stats, "cpu")
        again, _ = H.fit_head(s, kind, 0, tokens, target, stats, "cpu")
        assert all(torch.equal(a, b) for a, b in zip(head.state_dict().values(), again.state_dict().values(),
                                                     strict=True))
        assert len(history) == 3 and history["loss"].iloc[-1] < history["loss"].iloc[0]


def test_context_swap_changes_partners_only(setup) -> None:
    s, tokens, stats = setup
    head = trained(s, "R3", width(stats, tokens, "R3"))
    normal = H.score_tokens(s, head, tokens, stats, "cpu")
    same, _ = H.disrupted_scores(s, head, tokens, stats, np.arange(5), "cpu")
    np.testing.assert_allclose(same, normal, atol=3e-5)              # a frame as its own donor changes nothing
    donor = np.array([3, -1, 4, 0, 2])
    swapped, coverage = H.disrupted_scores(s, head, tokens, stats, donor, "cpu")
    assert coverage["frames_with_donor"] == 4 and np.abs(swapped - normal).max() > 1e-3
    a, b = tokens.offsets[3:5]
    np.testing.assert_allclose(swapped[a:b], normal[a:b], atol=3e-5)       # a single candidate has no partner
    alone = H.isolated_scores(s, head, tokens, stats, "cpu")
    assert np.abs(alone - normal).max() > 1e-3


def test_donors_share_the_angle_but_never_the_family() -> None:
    frames = pd.DataFrame({"frame_id": [f"f{k}" for k in range(8)], "family": [0, 0, 1, 1, 2, 2, 3, 3],
                           "alpha_mrad": [1, 2] * 4})
    counts = np.array([10, 20, 11, 50, 30, 21, 0, 18])
    donor = H.donors(frames, counts, "x")
    assert donor.tolist()[:4] == [2, 5, 0, 5]
    for i, d in enumerate(donor):
        assert frames["alpha_mrad"][i] == frames["alpha_mrad"][d] and frames["family"][i] != frames["family"][d]


def test_forbidden_metadata_never_enters_the_features() -> None:
    table, vectors, alphas = proposals()
    plain = H.Tokens.build(table, vectors, alphas, 7.55e-5)
    marked = table.assign(status_label=1, thickness_A=500, family_id="x", strength=3.0, ref=7)
    other = H.Tokens.build(marked, vectors, alphas, 7.55e-5)
    for name in ("values", "bits", "lattice", "logit", "angle", "position"):
        np.testing.assert_array_equal(getattr(plain, name), getattr(other, name))
    # Neither an absolute position nor the anchor is a feature: 1 logit, 2 statistics, 32 decoder channels.
    assert plain.values.shape[1] == 35
