# Round 7: do native views at other orientations find more weak Bragg disks?

Status: verified. An independent recount from the saved detections agrees with every number compared.

**Keep the repeated original view. Reason: a gain of the useful size is excluded.** Weak disks found: repeated original view 3.6 %, mixed native views 5.0 %: +1.4 points (95 % interval +0.8 points to +1.9 points; seeds +1.3 points, +1.5 points; no single family changes the result).

## Answers

| Question | Methods | Result | Uncertainty | Based on | Answer |
|---|---|---|---|---|---|
| At equal false positives, how many more weak disks are found if two repeated views are replaced by two native simulations? | mixed native views against repeated original view | repeated original view 3.6 %, mixed native views 5.0 %: +1.4 points | 95 % interval +0.8 points to +1.9 points; seeds +1.3 points, +1.5 points; no single family changes the result | 402,415 Z + 392,843 F sites, 5,550 frames, 37 families | Keep the repeated original view. Reason: a gain of the useful size is excluded. |
| Which crystals and views can be compared without distorted lattices or shared families? | no comparison of methods | 214 of 629 training crystals and 37 of 87 validation crystals keep a valid original, zone and free view | complete count, no sampling | 210 training families, 48,150 frames; 37 validation families, 8,325 frames | The comparison covers cubic, orthorhombic, tetragonal crystals. It says nothing reliable about hexagonal, monoclinic, triclinic, trigonal crystals: training or validation lacks them. |
| Is the change present on zone views? | mixed native views against repeated original view | repeated original view 5.6 %, mixed native views 6.1 %: +0.5 points | 95 % interval -0.6 points to +1.4 points; seeds +0.5 points, +0.5 points | 402,415 Z sites, 2,775 frames, 37 families | The data show no clear difference for weak disks on zone views. |
| Is the change present on free views? | mixed native views against repeated original view | repeated original view 1.5 %, mixed native views 3.8 %: +2.3 points | 95 % interval +1.9 points to +2.6 points; seeds +2.2 points, +2.4 points | 392,843 F sites, 2,775 frames, 37 families | Mixed views find more weak disks on free views. |
| What happens on the original views? | mixed native views against repeated original view | repeated original view 27.8 %, mixed native views 19.0 %: -8.7 points | 95 % interval -13.9 points to -4.0 points; seeds -9.4 points, -8.1 points | 392,255 U sites, 2,775 frames, 37 families | Mixed views find fewer weak disks on original views. |
| Do clearly visible disks suffer? | mixed native views against repeated original view | repeated original view 64.3 %, mixed native views 84.3 %: +20.0 points | 95 % interval +16.4 points to +23.7 points; seeds +17.9 points, +22.0 points | 89,803 Z + 62,571 F sites, 5,550 frames, 37 families | Mixed views find more visible disks on zone and free views. A loss of more than 1 point is excluded. |
| Do bright true disks suffer? | mixed native views against repeated original view | repeated original view 38.1 %, mixed native views 53.3 %: +15.3 points | 95 % interval +13.3 points to +17.6 points; seeds +14.2 points, +16.4 points | 193,869 Z + 130,556 F sites, 5,550 frames, 37 families | Mixed views find more bright true disks on zone and free views. A loss of more than 1 point is excluded. |
| At equal recall of all sites, how many bright detections are false? | mixed native views against repeated original view | repeated original view 4.08, mixed native views 3.09: 31 % fewer per frame (difference -0.99 per frame) | 95 % interval 19 % fewer to 45 % fewer; seeds 28 % fewer, 35 % fewer | 1,611,278 Z + 1,572,838 F sites, 5,550 frames, 37 families | At equal recall, mixed views give fewer bright false detections. |
| Are both disks of a close pair found, 2.5 to 4 px apart? | mixed native views against repeated original view | repeated original view 0.0 %, mixed native views 0.1 %: +0.1 points | 95 % interval +0.04 points to +0.1 points; seeds +0.1 points, +0.04 points | 177,792 Z + 103,218 F pairs, 5,550 frames, 36 families | Mixed views find more complete close pairs on zone and free views. |
| At which step are weak disks lost? | mixed native views against repeated original view | no candidate within 2 px: repeated original view 61.8 % and 60.5 %; mixed native views 57.5 % and 54.7 %. Found: repeated original view 3.7 % and 3.5 %; mixed native views 5.0 % and 5.0 % | values of the two seeds; no family interval was computed for this diagnostic | 402,415 Z + 392,843 F sites, 5,550 frames, 37 families | Most weak disks are lost for this reason: no candidate within 2 px, with both methods. |
| Do candidates near weak disks show more than chance? | mixed native views against repeated original view | Weak disks with a candidate within 2 px: repeated original view 37.6 % and 38.9 %; mixed native views 41.3 % and 44.3 %. The same with random points: repeated original view 28.7 % and 29.7 %; mixed native views 31.4 % and 32.4 % | values of the two seeds; no family interval was computed for this diagnostic | fixed panel of 192 zone and free frames | More than half of this coverage could be chance, so it overstates what a better ranking could recover. |
| Are weak disks detected more often than background of the same frame? | mixed native views against repeated original view | A listed detection within 2 px of a weak disk: repeated original view 3.8 % and 3.7 %; mixed native views 5.2 % and 5.2 %; of a matched background place: repeated original view 0.7 % and 0.7 %; mixed native views 0.7 % and 0.8 % | values of the two seeds; no family interval was computed for this diagnostic | 710,844 weak sites with a background place | Yes, with both methods and seeds. Recall of weak disks above the visibility limit: repeated original view 69.9 % and 64.0 %; mixed native views 84.0 % and 83.9 %; below it: repeated original view 3.6 % and 3.5 %; mixed native views 5.0 % and 4.9 %. |
| Does the detector complete a lattice where A8 sees no site? | mixed native views against repeated original view | Empty nodes with a detection: repeated original view 7.9 % and 7.4 %; mixed native views 7.2 % and 5.9 %; places in the gaps: repeated original view 0.7 % and 0.7 %; mixed native views 1.1 % and 0.8 %. Recall on minus off the lattice at equal brightness, crowding and angle: repeated original view +12.6 points and +12.5 points; mixed native views +11.9 points and +9.1 points | values of the two seeds; no family interval was computed for this diagnostic | 52 of 192 panel frames have a fitted lattice | Detections occur more often at empty lattice nodes than in the gaps. The detector completes the pattern there, or A8 leaves real reflections out. |
| Does the predicted offset improve the centers? | mixed native views against repeated original view | Median center error of the same detections, integer peak: repeated original view 0.60 px and 0.59 px; mixed native views 0.50 px and 0.49 px; corrected: repeated original view 0.47 px and 0.46 px; mixed native views 0.40 px and 0.41 px. Change of the recall within 1 px: repeated original view +0.4 points and +0.4 points; mixed native views -0.01 points and +0.02 points | values of the two seeds; no family interval was computed for this diagnostic | up to 506,693 matched detections per fit | The offset reduces the center error in every fit. |
| Can a fixed number of queries hold all disks of a frame? | numbers of queries, before any set decoder is trained | 300 queries: at most 54.0 % of the sites, 76.1 % of the frames overflow; 2400 queries: 100.0 % and 0.0 % | exact counts of the frames in use | 48,150 detector-training frames | 1,300 queries per frame are the smallest tabulated number that can cover 99 % of the sites. |
| Which single comparison should come next? | later comparisons, none was run | candidate formation supported; candidate ranking supported; bright errors supported; set detector unresolved; subpixel refinement unsupported | a route needs its minimum benefit in both seeds | diagnostics of the fits with the repeated original view | Test candidate formation next. Reason: weak sites: plausible benefit of 5.7 and 5.1 points in the two seeds, minimum 3; close pairs: plausible benefit of only 0.3 and 0.1 points, below the minimum of 5. |
| Do more native views per crystal help further? | all eligible zone and free views in turn against mixed native views | not run | cost if it were run: 0.31 GPU-hours expected, 0.43 with margin | no data | Not run: Mixed is not adopted (primary result: keep the reference). |
| Does the result change with twice the training? | mixed native views, eight passes against repeated original view, eight passes | not run | cost if it were run: 1.11 GPU-hours expected, 1.38 with margin | no data | Not run: weak recall and held-out loss do not both improve from pass 3 to 4 in Original-s0, Mixed-s0, Original-s1. |

## How to read the table

- **Repeated original view:** The training shows the original view (U) of a crystal in all four passes.
- **Mixed native views:** The training shows the original view (U) in two passes, a stored zone view (Z) in one and a stored free view (F) in one.
- Both trainings use the same crystals, number of updates, learning rates and initial weights.
- **Recall** is the share of accepted A8 sites that are found within 2 px while 50 detections per frame are false. Results are means of zone (Z) and free (F) views and of two seeds unless a row says otherwise. U is the original view.
- **Weak disks** are the weakest quarter of the accepted sites of a frame.
- **Intervals** come from 2,000 draws of whole material families. They do not describe other training seeds.
- A change in recall is given in percentage points.

## Main figures

![Mixed minus Original with 95 % family intervals](figures/differences.png)

Mixed minus Original with 95 % family intervals. Values at 50 FP per frame are interpolated between two real lists. The useful gain applies to the first row, the safeguard to visible and bright true sites. Bright false positives are compared at the recall that both Original seeds reach.

![Recall against counted false positives per frame](figures/recall_curves.png)

Recall against counted false positives per frame. Lines join real lists. Large markers are the real lists at the cutoff frozen over U, Z and F together.

![First reason why weak sites are missed](figures/site_outcomes.png)

First reason why weak sites are missed. Counts are those of the longest real list with at most 50 FP per frame in each kind of view.

## Losses, disagreements and unsupported results

- Weak sites on original views lose 8.7 points of recall.
- Weak sites on 4 mrad original views lose 8.7 points of recall.
- Bright true sites on 4 mrad original views lose 5.0 points of recall.
- Disagreement: original views change against zone and free views.
- What happens on the original views? Mixed views find fewer weak disks on original views.

## Limits

- Developmental result on validation families that earlier rounds have seen. The interval describes the choice of material families, given these two trained seeds.
- All patterns are simulated. Nothing here measures performance on experimental data.
- The archive says whether a view is a zone or a free view. The crystal axes that were written are not known.
- Orientations of the free views are not claimed to be uniformly random.
- A crystal is left out if its stored cell has a changed metric. That does not prove the other cells right.
- 817 of the 1,000 archived supercells lack atoms and six structure files hold one corrupted coordinate. These defects were known before and are limits here, not reasons for exclusion.
- A false positive is a detection without an accepted A8 site. A8 alone cannot identify forbidden reflections or dynamical scattering.
- The input window constants 7.55e-5 and 2.02 come from an earlier round. Clipped pixels are listed per angle.
- The score is a ranking score, not a calibrated probability.

## Proposed, not run

- Test candidate formation next. Reason: weak sites: plausible benefit of 5.7 and 5.1 points in the two seeds, minimum 3; close pairs: plausible benefit of only 0.3 and 0.1 points, below the minimum of 5.
- Mixed-wide: Mixed is not adopted (primary result: keep the reference) (expected cost 0.31 GPU-hours).
- Eight-pass: weak recall and held-out loss do not both improve from pass 3 to 4 in Original-s0, Mixed-s0, Original-s1 (expected cost 1.11 GPU-hours).

## Costs

- 0.66 of at most 6 GPU-hours are charged. All timed GPU units took 76.9 min.
- CPU time of the CPU jobs: post 4.17 h, prepare 4.69 h.
- Speed: 142 training frames and 352 inferred frames per second. The inference includes the decoder.
- Median delay for one frame on NVIDIA A100-SXM4-40GB: 1.0 mrad: network 4.7 ms, plane to list 11.2 ms; 2.0 mrad: network 4.7 ms, plane to list 12.2 ms; 4.0 mrad: network 4.7 ms, plane to list 13.0 ms.
- Peak memory: GPU 7.1 GB allocated, 8.2 GB reserved; host of the GPU job 30.8 GB with file cache; largest CPU process 17.5 GB.
- Scratch: 42.7 GB in 2,738 files.

## Files

- [Scientific record](record.md): identity, data, settings, all main numbers and figures
- [Meaning and unit of every table column](schema.csv)
- [All questions with raw numbers and evidence](metadata/questions.json)
- [Decision record](metadata/decisions.json) and [later comparisons](metadata/branches.json)
- [Index of the files on scratch](tables/scratch_index.csv.gz)
