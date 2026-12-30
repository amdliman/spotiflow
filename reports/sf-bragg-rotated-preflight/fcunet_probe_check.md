# FCU-Net probe check: measurements and the chance of passing

> **Decided.** Revision 3 of the brief sets `fcunet.probe_angles: [1, 2]`, before any validation result. All three angles are still measured
> and shown with the verdict of the old rule. The technical input checks still cover 1, 2 and 4 mrad, and every scored frame gets its own
> probe. A failed probe check at 1 or 2 mrad leaves the comparisons with FCU-Net without a verdict and changes nothing for the learned
> systems. The page below was written before this decision.

**Result.** With the declared settings, `fcunet.probe_angles: [1, 2, 4]`, the released FCU-Net passes the probe check with a
probability of about 0.20. The uncertainty is large: 0.04 to 0.50 (95%). If the check fails, Run 1 still scores FCU-Net and prints
its numbers and intervals, but every comparison with FCU-Net gets the decision `unresolved`. All other comparisons are unaffected.
The setting has not been changed.

## What is checked

FCU-Net gets two images, the measured pattern and the probe, and returns a map of the projected potential. The check asks whether
the map fits the true potential (`dataPots`) better with the frame's own probe than with the probe of another semiangle. The
measure is the correlation of the map, averaged over five seeded dropout passes, with `dataPots` inside the beam geometry.
`probe_gain` is the correlation with the own probe minus that with the other one.

| Item | Setting | Source |
|---|---|---|
| Other probe | 1 mrad → 4 mrad, 2 → 4, 4 → 1 | `WRONG_ALPHA`, `src/bragg_spotiflow/round3/frames.py` |
| Rule 1 | more than half of the panel frames of **every** angle have a gain above zero, and the median gain is above zero | `src/bragg_spotiflow/rotated/fcunet.py`, lines 172 to 177 |
| Rule 2 | at least 0.75 of **all** panel frames have a gain above zero | same |
| Limits | 0.50 and 0.75, unchanged since Round 3 | `configs/round3.yaml`, `fcunet.accept` |
| Panel | 36 detector-training frames, 12 per angle | `configs/rotated.yaml`, `fcunet.panel` |
| Panel cells | Z at 20, 140, 380 Å and F at 60, 260, 500 Å | same |
| Frames per cell and angle | 1 from the most crowded quarter (accepted A8 sites), 1 from the rest, by ID hash | `cell_panel`, `src/bragg_spotiflow/round3/frames.py` |

## Measurements

Both tables use detector-training views only, each from a different family within its kind. The network is the 32-bit PyTorch
port of the release. In the rehearsal the port agreed with the release to a relative difference of 1.3e-5.

**`probe.csv`**: 288 frames of 48 views (24 Z at 140 and 380 Å, 24 F at 60 and 260 Å), all angles.

| Semiangle | Frames | Better with the own probe | Median gain |
|---|---|---|---|
| 1 mrad | 96 | 0.906 | 0.087 |
| 2 mrad | 96 | 0.927 | 0.083 |
| 4 mrad | 96 | 0.625 | 0.013 |

**`probe4.csv`**: 432 frames of 72 views (36 Z, 36 F; 4 of them are also in the first table), 4 mrad only, six thicknesses. Better with
the own probe: 0.521, median gain 0.003.

| Thickness | F, not crowded | F, crowded | Z, not crowded | Z, crowded |
|---|---|---|---|---|
| 20 Å | 0.19 | 0.00 | 0.15 | 0.00 |
| 60 Å | 0.33 | 0.11 | 0.48 | 0.11 |
| 140 Å | 0.41 | 0.33 | 0.70 | 0.44 |
| 260 Å | 0.63 | 0.33 | 0.78 | 0.56 |
| 380 Å | 0.81 | 0.56 | 0.85 | 0.56 |
| 500 Å | 0.78 | 0.44 | 0.85 | 0.67 |

At 4 mrad the map hardly depends on which probe it gets. The preference is close to a coin flip on average, and in thin or crowded
patterns the wrong probe often fits better. The two tables differ mainly because they cover different thicknesses: in the four
cells that both hold, the shares are 0.625 and 0.562.

## The calculation

`pass_probability.py` computes the probability exactly, without simulation; its output is `pass_probability.txt`.

1. Each of the twelve 4 mrad panel frames gets the measured share of its own stratum (kind, thickness, crowded or not). In
   panel order these are 0.15, 0.00, 0.70, 0.44, 0.85, 0.56, 0.33, 0.11, 0.63, 0.33, 0.78, 0.44, with a mean of 0.444.
2. The number of better frames is a sum of independent trials with these shares. Rule 1 needs at least 7 of 12. That has the
   probability 0.211. With 7 or more gains above zero the median is above zero too, so the second half of rule 1 adds nothing.
3. The frames at 1 and 2 mrad use the shares 0.906 and 0.927. Their own rule 1 is almost always met.
4. Rule 2 needs at least 27 of 36. Together with rule 1 at every angle: **0.204**.

| Variant | 4 mrad alone | All probe checks |
|---|---|---|
| **Declared panel** | 0.211 | **0.204** |
| Crowded quarter taken over Z and F together (first estimate, by simulation: about 0.21) | 0.207 | 0.200 |
| 1 and 2 mrad always pass | 0.211 | 0.211 |
| All six thicknesses, 24 frames per angle | 0.245 | 0.238 |
| All six thicknesses, 96 frames per angle | 0.155 | 0.154 |

Whole views were drawn again 1,000 times, because the six thicknesses of a view are not independent. The central 95% of the
probability is 0.044 to 0.498.

**A larger panel does not help.** The average share at 4 mrad is about one half, so more frames make a failure more certain.

## Assumptions

- The twelve frames are treated as independent. The panel prefers different families, so this is close to true.
- The other probe in `probe4.csv` is the 1 mrad probe of the same view, while the study takes the probe of the first 1 mrad panel
  frame. This makes no difference: in the rehearsal's 18 stacks all probes of one angle were identical bit by bit.
- `probe.csv` has no Z frames at 20 Å and no F frames at 500 Å. If the shares at 1 and 2 mrad are lower in thin patterns, the
  result falls. If they are higher, it rises to 0.211 at most.
- A stratum holds 27 ordinary or 9 crowded frames, so single shares are uncertain by up to 0.17 (standard error).

## What the check says about the study

- Round 3 passed the same rules on unrotated frames (fraction 0.889; 1.0, 1.0 and 0.667 per angle).
- The rehearsal panel (6 frames, 2 per angle) gave 1.0, 1.0 and 0.5. Rule 1 failed at 4 mrad; every other input and port check passed.
- The check is meant to find input errors, such as swapped or misplaced probes. At 1 and 2 mrad it can. At 4 mrad a correct input
  gives almost the same answer as a wrong one, so a failure there does not show an input error.
- **Open decision for the PI:** keep `[1, 2, 4]`, or use `[1, 2]` before the launch. Under `[1, 2]` the 4 mrad numbers are still
  computed and saved, but do not decide. The outcome on the declared panel will be known after the CPU preparation of Run 1.

## Reproduce

```bash
python reports/sf-bragg-rotated-preflight/pass_probability.py           # needs only the two tables
```

The tables come from `as_run/probe_check.py` and `as_run/probe_check_4mrad.py`. These need the rotated archive, the released
weights and a rehearsal folder (`as_run/rehearsal.py prep`).
