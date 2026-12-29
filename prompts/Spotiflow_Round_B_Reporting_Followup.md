# Round B follow-up before the Mixed context run

Reviewed [commit 62850c8](https://github.com/amdliman/spotiflow/commit/62850c8627c69bf4fbda634e3b5ebd21f85b3a07). The planned attention versus convolution experiment can proceed after two narrow reporting corrections. Keep the data, models, optimization, scoring thresholds, budget, and Round A results unchanged.

## 1. Show the actual stage conclusion and suppress stale results

[The status command](https://github.com/amdliman/spotiflow/blob/62850c8627c69bf4fbda634e3b5ebd21f85b3a07/src/bragg_spotiflow/roundb/launch.py#L186-L219) reads the first comparison from every saved decision file. For context, that comparison is attention versus the matched CNN. The [stage conclusion](https://github.com/amdliman/spotiflow/blob/62850c8627c69bf4fbda634e3b5ebd21f85b3a07/src/bragg_spotiflow/roundb/evaluate.py#L503-L518) also requires attention to beat unchanged Mixed. The [documented rule](https://github.com/amdliman/spotiflow/blob/62850c8627c69bf4fbda634e3b5ebd21f85b3a07/README.md#L546-L548) is correct.

I exercised the current status and conclusion functions with synthetic decisions and stubbed job and receipt state. The first comparison said `adopt` and the comparison against Mixed said `keep the reference`. The saved conclusion correctly had `replace_reference=false`. The status command still printed `adopt` under decisions, even with the postprocessing step marked unfinished. This is a reporting issue. No real result is implied.

- Show the named primary comparison and its recommendation separately from the saved stage conclusion. Include the effective baseline name, candidate, `replace_reference`, and reason. Use the existing conclusion without recalculating adoption or changing thresholds.
- Show a stage decision as current only with a valid plan and a current `evaluated-<stage>` receipt. If missing or stale, show pending or stale and omit any old recommendation. Preserve the read-only behavior of status.
- Apply the same rule when assembling the [combined report](https://github.com/amdliman/spotiflow/blob/62850c8627c69bf4fbda634e3b5ebd21f85b3a07/src/bragg_spotiflow/roundb/work.py#L496-L509). Loading every old JSON file can reintroduce stale results. Show a diffusion eligibility result only if based on the current, verified set evaluation. Keep the existing eligibility rules.
- Add focused CPU tests for a win against the matched CNN only, a win against both controls, and stale or missing evaluation records after a changed upstream output. Check that the combined report and status agree. No retraining is needed for these tests.

## 2. Clarify how convergence angle enters the models

[The response](https://github.com/amdliman/spotiflow/blob/62850c8627c69bf4fbda634e3b5ebd21f85b3a07/reports/sf-bragg-roundb/review_response.md#L57-L73) overstates the scope of the FiLM test. Both context detectors use trainable FiLM. The later R1 and R3 ranking heads use the frozen detector **and** a separate learned angle embedding. [Round B passes the angle to the scorers](https://github.com/amdliman/spotiflow/blob/62850c8627c69bf4fbda634e3b5ebd21f85b3a07/src/bragg_spotiflow/roundb/frozen.py#L160-L199), and [the scorer concatenates its angle embedding with the features](https://github.com/amdliman/spotiflow/blob/62850c8627c69bf4fbda634e3b5ebd21f85b3a07/src/bragg_spotiflow/round5/heads.py#L269-L289).

Correct the wording in the response and any equivalent claims. State which models and outputs the zero-FiLM checks actually covered. Preserve the identical angle access of both ranking heads. No model change or extra ablation is requested.

## Verification and launch scope

- Run the affected CPU tests and the Round B suite. Commit and push the reporting changes to `round-b` without merging.
- Repeat the no-submission preflight for `--stages context --config configs/roundb_mixed.yaml --gpu-hours 4`. Confirm Mixed, both seeds, only the attention and matched CNN fits, one shared GPU job and its dependent CPU scoring job. Check no duplicate launch is active. The four hours cap the entire round.
- Follow the PI's chat instruction for submission. This document alone does not authorize a job. Leave all subsequent stages and decoder timing unchanged. If approved, report the commit, verification and job IDs. After scoring, summarize attention versus matched CNN and attention versus unchanged Mixed, including weak and visible-weak recall, bright false detections at both operating points, per-angle results and actual GPU usage.
