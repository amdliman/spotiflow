"""Schema of all tables of the run and of its package: what one row is, and unit and meaning of every column.

A table is known by a short name that does not depend on the fit, the part, the radius or the copy in the package:
``matches/Mixed-s0_primary_1px.parquet`` is ``matches``. Pixels are detector pixels of 0.02 1/angstrom. Fractions run
from 0 to 1. An empty cell is an undefined value, never zero.

.. code-block:: python

    table_of("tables/effects.csv.gz"), describe("effects", "low")[0]        # ('effects', 'as the quantity')
"""

from __future__ import annotations

import fnmatch
import re

Entry = tuple[str, str]                                # unit, meaning
_ALIAS = {
    "scores/counts": "frozen_cutoffs", "scores/curve": "curves", "scores/points": "operating_points",
    "scores/expanded": "additional_views", "diagnostics/sites": "site_outcomes", "diagnostics/pairs": "pair_outcomes",
    "diagnostics/lattice_fixed": "lattice_fits", "manifest/attrition": "eligibility",
    "manifest/attrition_metadata": "eligibility", "manifest/registration": "registration_depths",
    "manifest/label_agreement": "label_agreement_depths", "manifest/frames": "all_frames",
    **{f"manifest/{k}": "frames" for k in ("train", "primary", "additional", "wide")},
    **{f"manifest/{k}": "panels" for k in ("progress", "diagnostic", "snapshots", "training")},
    **{f"manifest/{k}": "views" for k in ("views", "final_views", "pilot")},
    **{f"manifest/{k}": "allow_list" for k in ("allowed_scan", "allowed_eligible")},
    "references/frames": "frames", "fits/history": "learning_curves", "fits/trace": "training_trace"}


def table_of(path: str) -> str:
    """Short name of a table from its path below the run or the package.

    .. code-block:: python

        table_of("scores/Mixed-s0_primary_points.parquet")        # 'operating_points'
    """
    folder, _, file = path.rpartition("/")
    top, name = folder.split("/")[0], re.sub(r"\.(parquet|csv|csv\.gz)$", "", file)
    if top in ("matches", "proposals", "pairs"):
        return top
    if folder == "references/sites":
        return "label_sites"
    if top == "recount" or name.startswith(("effects_", "extension_")):
        return "effects"
    short = re.sub(r"^.+?-s\d+_", "", name)                                    # one file per fit
    if top in ("scores", "references"):
        short = re.sub(r"^(primary|additional|train)(-unmatched)?_", "", short)
        if top == "scores" and short == "families" and short != name:
            return "family_counts"
    return _ALIAS.get(f"{top}/{short}", short)


# What one row of a table is.
ROWS = {
    # Cohort
    "eligibility": "views with one outcome, per role, crystal system and kind; 'all' rows are unique totals",
    "crystal_systems": "one role and crystal system, original specimens only",
    "coverage_by_role": "one part and kind of view", "open_views": "one stored view of an open role",
    "views": "one catalogued view, with the reasons that exclude it",
    "excluded_parents": "one original specimen that the lattice audit flags; it leaves with all its views",
    "parents": "one original specimen", "extra_unrotated": "one UUID folder that the catalog does not know",
    "stacks": "one HDF5 stack", "stack_checks": "one opened stack", "planes": "one measured plane and its potential",
    "integrity": "one opened view", "duplicates": "one view that repeats a measured plane of another view",
    "near_duplicates": "one pair of views of a parent", "allow_list": "one stack that may be opened",
    "registration": "one role, kind, pair of angles and depth",
    "all_frames": "one frame of any role, never opened if closed",
    "registration_depths": "one view, pair of angles and depth", "input_window": "one role, kind and angle",
    "frames": "one input frame; 'frame' is its position in every table of the part",
    "panels": "one frame of a fixed panel", "triplets": "one retained parent and depth with its place in the cycle",
    "dropped_triplets": "one parent and depth left out so that all passes have equal counts",
    # Labels and measurement
    "label_sites": "one candidate site of a view and depth", "label_statistics": "one part, kind, angle and depth band",
    "label_agreement": "one role, kind and angle", "label_agreement_depths": "one view, depth and angle",
    "calibration": "one angle", "support": "one part, group of sites, kind and angle",
    "sites": "one accepted A8 site of a frame; its position is the number that 'ref', 'a', 'b' and 'site' refer to",
    "measured": "one accepted site, in the order of the sites", "unresolved": "one unresolved A8 site of a frame",
    "pairs": "one unordered pair of accepted sites up to 5 px apart",
    # Results
    "proposals": "one raw maximum, in rank order within its frame", "matches": "one surviving detection in rank order",
    "operating_points": "one group at one false-positive rate, interpolated between two real cutoffs",
    "frozen_cutoffs": "the real list at one frozen cutoff in one scope", "curves": "one real cutoff of a ranked list",
    "effects": "one effect of the new against the reference data in one scope",
    "omitted_families": "one judged recall in one scope, Mixed minus Original, with one family left out",
    "families": "one material family of the validation", "family_counts": "one family at the pooled operating point",
    "family_recalls": "one family, group, kind and fit at the pooled operating point",
    "family_changes": "one family in one scope, Mixed minus Original",
    "family_balanced": "one group, kind and seed; every family with such sites counts the same",
    "additional_views": "one group, kind, fit and set of validation views",
    "multiplicities": "one bootstrap row: first every family once, then the draws, then one row without each family",
    "learning_curves": "one training pass of a fit; pass 0 is before training",
    "training_trace": "one optimizer update",
    # Diagnostics
    "outcomes": "sites of one group, kind and angle at one kind of cutoff, by what happened to them",
    "detections": "detections of one kind and angle at one kind of cutoff",
    "coverage": "one decoding stage, tolerance, kind and angle",
    "ideal_coverage": "the same for the decoded training target, which is the perfect prediction",
    "chance": "coverage on the diagnostic panel against random points of the same number",
    "site_outcomes": "one accepted site, in the order of the sites", "pair_facts": "one pair, independent of any fit",
    "pair_outcomes": "one pair, in the order of the pairs", "pair_summary": "close pairs of one division and kind",
    "site_transitions": "sites with one outcome under Original and one under Mixed",
    "pair_transitions": "close pairs with one outcome under Original and one under Mixed",
    "valleys": "one close pair on the diagnostic panel",
    "flow_errors": "one population and level of matched detections",
    "flow_changes": "complete matching with integer peaks and after the correction, one kind and tolerance",
    "center_errors": "matched detections in one bin of center error",
    "synthetic_single": "one analytic center through target and decoder",
    "synthetic_pairs": "one analytic pair through target and decoder",
    "contrast": "weak sites in one frozen contrast band", "visibility": "weak sites above or below one contrast",
    "background": "one weak site and its background places",
    "background_balance": "weak sites and their background places, medians",
    "proximity": "how often a candidate lies near weak sites and near their background places",
    "bright": "one surviving bright detection", "bright_counts": "bright detections at the common recall",
    "bright_partners": "one bright false detection and the bright true one matched to it",
    "bright_balance": "one feature of the matched bright detections",
    "penalty": "what a protected penalty on bright errors could reach, one kind",
    "lattice_fits": "one frame of the diagnostic panel", "lattice_recall": "sites near and off a fitted lattice",
    "lattice_nodes": "empty nodes of a fitted lattice and places in its gaps",
    "capacity": "one number of queries and division of the training frames",
    "capacity_counts": "sites per training frame in one division",
    "training_counts": "one frame of the fixed panel of training frames",
    "matching_cost": "one timed assignment with synthetic coordinates",
    "memory": "one number of queries, by arithmetic and not measured",
    # Costs and package
    "gpu_units": "one unit of a GPU job", "cpu_steps": "one step of a CPU job", "jobs": "one Slurm job of this round",
    "latency": "one angle, one frame at a time; in the run folder one timed frame",
    "scratch_index": "one file that a receipt vouches for", "figures": "one figure", "examples": "one example case",
    "bright_pairs": "one detection shown in the figure of matched bright detections",
    "plane_alignment": "one view shown in the figure of the three potential planes",
    "training_snapshots": "one frame whose maps were kept during training"}

_COUNT: Entry = ("count", "")
_SHARE = "fraction"
GROUPS = {
    "all": "all accepted sites", "weak": "weak sites: the weakest quarter of the accepted sites of a frame",
    "visible_weak": "weak sites with a contrast above the frozen background 99th percentile",
    "below_cutoff_weak": "weak sites with a contrast at or below it", "undefined_weak": "weak sites without a contrast",
    "visible": "sites with a contrast above the frozen background 99th percentile",
    "bright_ref": "bright true sites: intensity at or above the training 90th percentile of the angle",
    "strong_quarter": "the strongest quarter of the sites of a frame",
    "strong_decile": "the strongest tenth of the sites of a frame",
    "pair_primary": "close pairs, 2.5 to below 4 px, both centers recovered",
    "pair_all": "pairs up to 5 px, both centers recovered", "pair_*": "pairs of this separation in px, both recovered",
    "weak_*=*": "weak sites of this division", "*=*": "sites of this division"}
FALSE = {
    "fp": "counted false positives", "bright_fp": "bright false positives: training 90th percentile of intensity",
    "brightest_fp": "very bright false positives: training 99th percentile of intensity",
    "bright_C_fp": "false positives above the training 90th percentile of contrast",
    "undefined_fp": "false positives without a valid intensity"}
OUTCOMES = {
    "found": "matched by a detection of the list", "matched_elsewhere": "the detection in reach went to another site",
    "below_cutoff": "its candidate lies below the cutoff", "suppressed_by_nms": "only suppressed maxima reach it",
    "moved_by_refinement": "the correction moves its maximum out of reach", "no_raw_maximum": "no raw maximum in reach"}
_FAMILY_COUNTS = {
    "*_total": ("count", "denominator of the group"), "frames": ("count", "frames of the family"),
    **{k: ("count", f"{v} in the family, interpolated like the pooled point") for k, v in FALSE.items()},
    **{k: ("count", f"found: {v}") for k, v in GROUPS.items()}}

FIELDS: dict[str, dict[str, Entry]] = {
    # ------------------------------------------------------------------------------------------------------- cohort
    "eligibility": {
        "outcome": ("name", "before: all catalogued; kept: used; otherwise the first reason that removes the views"),
        "stacks": ("count", "HDF5 stacks"), "triplets": ("count", "views times depths with all three angles"),
        "frames": ("count", "stacks times depths")},
    "crystal_systems": {
        "*_before": ("count", "in the archive, before any exclusion"), "*_used": ("count", "in the paired comparison")},
    "coverage_by_role": {"part": ("name",
    "train, primary, additional; -unmatched: validation parents that lack Z or F")},
    "excluded_parents": {}, "extra_unrotated": {},
    "stacks": {"file_present": ("boolean", "the file exists"), "sidecar_ok": ("boolean", "the side table names it"),
               "recipe_ok": ("boolean", "nominal simulation settings")},
    "stack_checks": {
        "probe_row": ("px", "center of the stored probe"), "probe_col": ("px", "center of the stored probe"),
        "probe_radius_px": ("px", "radius of a disk with the area above half maximum"),
        "probe_digest": ("hash", "SHA-256 of the probe"), "probe_sum": ("fraction", "sum of the probe"),
        "window_histogram": ("count", "pixels in 20 equal bins of the fixed input window"),
        "empty_potential": ("count", "depths without any potential")},
    "planes": {"meas_sum": ("fraction", "sum of the measured plane")},
    "integrity": {
        "view_digest": ("hash", "SHA-256 of all planes"),
        "shift_px": ("px", "largest median offset between the planes"),
        "displacement_px": ("px", "largest median distance of strong peaks between the planes"),
        "assessed_depths": ("count", "depths with enough strong peaks"),
        "registration": ("text", "reason if a frozen cutoff is exceeded"),
        "outcome": ("name", "duplicate or conflict"), "copy_of": ("id", "view that it repeats"),
        "technical": ("text", "technical reasons")},
    "duplicates": {"outcome": ("name", "duplicate or conflict"), "copy_of": ("id", "view that it repeats"),
                   "planes": ("count", "repeated planes")},
    "near_duplicates": {
        "first": ("id", "view"), "second": ("id", "other view; it is left out in the sensitivity analysis"),
        "kinds": ("name", "kinds of the two views"), "parallel": ("boolean", "requested zone directions are parallel"),
        "correlation": ("correlation", "of the two patterns without the beam"),
        "candidate": ("boolean", "correlation above the frozen limit")},
    "registration*": {
        "pair": ("mrad", "the two angles whose potential planes are compared"), "views": ("count", "views"),
        "assessed": ("count or boolean", "enough strong peaks to compare"),
        "shift_*": ("px", "offset between the planes"), "correlation*": ("correlation", "between the planes"),
        "peaks": ("count", "strong peaks used"), "within_1px": (_SHARE, "strong peaks that agree within 1 px"),
        "displacement_*": ("px", "distance between the same strong peaks"),
        "peak_shift_*": ("px", "median signed displacement of the strong peaks")},
    "input_window": {
        "planes": ("count", "planes"), "clipped_pixels": ("count", "pixels above the ceiling of the window"),
        "largest_value": ("fraction of the beam", "largest measured value"),
        "clipped_share": (_SHARE, "of all pixels"),
        "share_from_*": (_SHARE, "of the pixels in this 5 % step of the input window")},
    "all_frames": {}, "frames": {
        "ignored_px": ("count", "pixels without training loss"), "peaks": ("count", "accepted sites"),
        "unresolved": ("count", "unresolved sites"), "accepted_sites": ("count", "accepted sites")},
    "triplets": {"phase": ("index", "position of the four views at pass 0")}, "dropped_triplets": {}, "panels": {},
    "allow_list": {}, "open_views": {}, "parents": {
        "split": ("name", "frozen split of the earlier rounds"), "distorted": ("boolean", "flagged by the audit"),
        "composition": ("text", "reduced composition that defines the family")},
    "views": {
        "identity_ok": ("boolean", "row number, UUID and parent agree"), "present": ("boolean", "folder exists"),
        "registry_candidates": ("count", "parents that the registry allows"), "stacks": ("count", "stacks of the view"),
        "note": ("text", "remark"), "complete": ("boolean", "three stacks with nominal settings"),
        "reason": ("name", "metadata reasons against the view"), "later_reason": ("name", "reasons after opening it"),
        "view_key": ("hash", "SHA-256 that orders the views"), "distorted": ("boolean", "parent flagged by the audit"),
        "composition": ("text", "reduced composition that defines the family")},
    # --------------------------------------------------------------------------------------------------- labels, scales
    "label_sites": {
        "order": ("index", "order of detection"), "height": ("potential", "peak height"),
        "ring_median": ("potential", "median on the ring around it"),
        "ring_spread": ("potential", "spread on the ring"),
        "label": ("code", "class of the site: background, unresolved or accepted"),
        "reason": ("code", "rule that decided"), "dip": ("score", "drop between it and its neighbor"),
        "neighbor_site": ("index", "nearest stronger site"), "radius_px": ("px", "distance from the beam"),
        "eligible_*": ("boolean", "outside beam and border at this angle")},
    "label_statistics": {
        "band": ("index", "depth band: 20-100, 120-300, 320-500 angstrom"),
        "empty_frames": ("count", "frames without an accepted site"),
        "crowded_max": ("count", "largest sites per frame"),
        "z_*": ("score", "quantiles of the A8 score"), "spacing_*": ("px", "distance to the nearest accepted site"),
        "sites_per_frame": ("count/frame", "accepted sites"),
        "unresolved_share": (_SHARE, "unresolved among all sites that are not background")},
    "label_agreement*": {
        "depths": ("count", "views times depths"), "peaks": ("count", "accepted sites of the mean plane"),
        "single_peaks": ("count", "accepted sites of one stored plane alone"),
        "found*": (_SHARE, "accepted sites that one stored plane alone confirms within the tolerance"),
        "distance_px*": ("px", "distance to its nearest site")},
    "calibration": {
        "disk_radius_px": ("px", "radius of a disk with the area of the probe above half maximum"),
        "nominal_radius_px": ("px", "semi-angle over wavelength and reciprocal pixel size, for comparison"),
        "disk_area_px": ("px", "pixels of the probe above half maximum"),
        "smallest_area_px": ("px", "smallest such area among the distinct training probes"),
        "largest_area_px": ("px", "largest such area among the distinct training probes"),
        "probe_files": ("count", "original training files whose probe was used"),
        "distinct_probes": ("count", "different normalized probes in these files"),
        "stacks": ("count", "opened stacks of the angle, all roles and kinds"),
        "other_probe_stacks": ("count", "opened stacks with a probe that no training file has: radius not verified"),
        "visible_threshold_C": ("contrast", "background 99th percentile that defines visible"),
        "I_p*": ("fraction of the beam", "percentile of the mean 3 x 3 intensity on U training frames"),
        "control_C_p*": ("contrast", "percentile over background pixels of U training frames"),
        "C_p*": ("contrast", "percentile over all sampled pixels of U training frames")},
    "support": {
        "group": ("name", "group of sites"), "effective_families": ("count", "1 / sum of squared family shares"),
        "largest_share": (_SHARE, "sites from the largest family")},
    "sites": {
        "ordinal": ("index", "order of the site in its frame"), "weight": ("score", "strength of the site"),
        "weak": ("boolean", "weakest quarter of the frame"), "strong": ("boolean", "strongest tenth of the frame"),
        "overlap": ("boolean", "nearest neighbor closer than a nominal disk diameter"),
        "radius_px": ("px", "distance from the beam"), "measured_I": ("fraction of the beam", "I at its nearest pixel"),
        "measured_C": ("contrast", "C at its nearest pixel"),
        **{k: ("boolean", v) for k, v in GROUPS.items() if "*" not in k and k not in ("all", "weak")
           and "pair" not in k}},
    "measured": {}, "unresolved": {"ordinal": ("index", "order of the site in its frame"),
                                   "reason": ("code", "rule that decided")},
    "pairs": {"a": ("index", "first site"), "b": ("index", "second site"),
              "bin": ("index", "0: below 2, 1: 2-2.5, 2: 2.5-3, 3: 3-4, 4: 4-5 px")},
    # --------------------------------------------------------------------------------------------------------- results
    "proposals": {
        "status": ("code", "0 corrected; 1 correction too long, 2 not finite, 3 outside: these keep the integer peak"),
        "score": ("logit", "unchanged logit of the finest heatmap"),
        "suppressor_2": ("index", "stronger maximum below 2 px that removes it, -1 if it survives"),
        "flow_*": ("vector", "raw flow vector at the peak")},
    "matches": {
        "status": ("code", "0 true, 1 counted false positive, 2 ignored next to an unresolved site"),
        "ref": ("index", "matched site, -1 without"),
        "unresolved": ("index", "unresolved site that absorbs it, -1 without"),
        "dist": ("px", "distance to the matched site"),
        "duplicate": ("boolean", "false positive within the tolerance of a site that is already taken"),
        "near_duplicate": ("boolean", "close to a detection of higher score"),
        "refinement": ("code", "status of the correction, see proposals")},
    "operating_points": {
        "group": ("name", "group of sites, pairs or false positives; ap: average precision; division=level"),
        "total": ("count", "eligible sites or pairs; false positives have none"),
        "value": ("fraction or count/frame", "at this false-positive rate, interpolated"),
        "value_*": ("fraction or count/frame", "at the real cutoffs below and above the rate"),
        "fp_low": ("count/frame", "false positives at the last cutoff at or below the rate"),
        "fp_high": ("count/frame", "false positives at the first cutoff at or above it"),
        "fraction": (_SHARE, "place between the two cutoffs"), "score_*": ("logit", "the two cutoffs")},
    "frozen_cutoffs": {
        "cutoff_from": ("name", "views that set the cutoff at 50 false positives per frame: U, Z and F pooled, or U"),
        "cutoff": ("logit", "a detection counts if its score is at least this"),
        "tp": ("count", "true positives"), "fp": ("count", "counted false positives"), "fn": ("count", "sites missed"),
        "ignored": ("count", "detections absorbed by unresolved sites"),
        "undefined_I_fp": ("count", "false positives without a valid intensity"),
        "bright_fp": ("count", "bright false positives"),
        **{f"{k}_{x}": ("count", f"{y}{GROUPS[k]}") for x, y in (("sites", ""), ("found", "found: "))
           for k in ("weak", "visible_weak", "visible", "bright_ref", "strong_quarter")}},
    "curves": {
        "weak": (_SHARE, "recall of weak sites"), "all": (_SHARE, "recall of all sites"),
        "bright_fp": ("count/frame", "bright false positives"), "pair_primary": (_SHARE, "close pairs recovered"),
        "score": ("logit", "the cutoff")},
    "effects": {
        "quantity": ("name", "<group>@<false positives per frame>, @recall: at the common recall, _1px: 1 px matching"),
        "measure": ("name", "difference: new minus reference; reduction: 1 - new / reference"),
        "new": ("name", "training data of the new fits"), "reference": ("name", "training data they are compared with"),
        "new_seed?": ("as the quantity", "value of the new fit of this seed"),
        "reference_seed?": ("as the quantity", "value of the reference fit of this seed"),
        "effect_seed?": ("as the quantity", "effect within this seed"),
        "delta": ("as the quantity", "mean effect of the seeds"),
        "low": ("as the quantity", "2.5th percentile of the paired family bootstrap"),
        "high": ("as the quantity", "97.5th percentile of the paired family bootstrap"),
        "valid": ("count", "draws with a defined value"), "draws": ("count", "bootstrap draws"),
        "omitting_one_family_*": ("as the quantity", "range of the mean effect without one family"),
        "note": ("text", "descriptive comparisons decide nothing"), "families": ("count", "families that contribute")},
    "omitted_families": {
        "quantity": ("name", "<group>@<false positives per frame>"),
        "effect_seed?": (_SHARE, "change of recall in this seed"), "delta": (_SHARE, "mean of the seeds"),
        "low": (_SHARE, "2.5th percentile of the draws without this family"),
        "high": (_SHARE, "97.5th percentile of the draws without this family"),
        "valid": ("count", "of these draws, those with a defined value"),
        "draws": ("count", "bootstrap draws that do not contain this family"),
        "families": ("count", "families that still contribute"),
        "action": ("name", "what the declared rule recommends without this family")},
    "families": {}, "family_counts": _FAMILY_COUNTS,
    "family_recalls": {"found": ("count", "found sites, interpolated like the pooled point"),
                       "total": ("count", "sites of the family"), "recall": (_SHARE, "found per total")},
    "family_changes": {"seed?": (_SHARE, "change of weak recall in this seed"), "delta": (_SHARE, "mean of the seeds")},
    "family_balanced": {
        "Original": (_SHARE, "mean recall over families"), "Mixed": (_SHARE, "mean recall over families"),
        "difference": (_SHARE, "Mixed minus Original"), "families_without_sites": ("count", "families left out")},
    "additional_views": {
        "views": ("name", "set of validation views; repeats are views that nearly equal another one"),
        "views_used": ("count", "views"), "pooled": ("fraction or count/frame", "every site counts the same"),
        "balanced": (_SHARE, "mean over views, then parents, then families"),
        "supported_*": ("count", "with at least one such site"), "views_without_sites": ("count", "left out")},
    "multiplicities": {"*": ("count", "how often the family of this column is drawn")},
    "learning_curves": {
        "*raw_*": ("loss", "heatmap loss of one output side without its weight"),
        "*_auxiliary": ("loss", "weighted sum of the coarser heatmap losses"), "*_flow*": ("loss", "flow loss"),
        "*_heatmap*": ("loss", "weighted sum of all heatmap losses"),
        "*_reference": ("loss", "loss of the finest output"),
        "*_loss*": ("loss", "total; val: progress panel, by kind of view"),
        "val_weak50*_supported": ("boolean", "the panel reaches 50 false positives per frame"),
        "val_weak50*": (_SHARE, "weak recall at 50 false positives per frame on the progress panel"),
        "val_fp_at_logit0*": ("count/frame", "false positives with a probability of at least 0.5"),
        "val_maxima_per_frame": ("count/frame", "raw maxima"), "images_per_second": ("1/s", "training frames"),
        "gpu_peak*_bytes": ("B", "peak GPU memory so far, allocated or reserved")},
    "training_trace": {
        "raw_*": ("loss", "heatmap loss of one output side without its weight"), "flow": ("loss", "flow loss"),
        "heatmap": ("loss", "weighted sum of all heatmap losses"), "reference": ("loss", "loss of the finest output"),
        "auxiliary": ("loss", "weighted sum of the coarser heatmap losses"), "loss": ("loss", "total")},
    # ----------------------------------------------------------------------------------------------------- diagnostics
    "outcomes": {
        **{k: ("count", v) for k, v in OUTCOMES.items()}, "moved_in": ("count", "in reach only after the correction"),
        "several_choices": ("count", "more than one listed detection in reach")},
    "detections": {
        "maxima": ("count", "raw maxima"), "suppressed": ("count", "removed by a stronger one below 2 px"),
        "detections": ("count", "detections of the list"), "true": ("count", "true positives"),
        "false": ("count", "counted false positives"), "ignored": ("count", "absorbed by unresolved sites"),
        "ambiguous": ("count", "within 2 px of more than one site")},
    "*coverage": {
        "stage": ("name", "decoding stage"), "points": ("count", "candidates"),
        "any": ("count", "sites with a candidate in reach"),
        "distinct": ("count", "sites in the largest one-to-one assignment"),
        "any_weak": ("count", "weak sites with a candidate in reach"),
        "distinct_weak_only": ("count", "the same assignment for weak sites alone, an optimistic bound"),
        "weak_in_full_assignment": ("count", "weak sites in the assignment of all sites")},
    "chance": {
        "stage": ("name", "stage whose number of points is redrawn"), "coverage": ("name", "see the coverage table"),
        "observed": (_SHARE, "covered sites"), "null_mean": (_SHARE, "mean over the random draws"),
        "null_sd": (_SHARE, "spread over the random draws"), "excess": (_SHARE, "observed minus mean")},
    "site_outcomes": {
        "stage_*": ("code", "0 found, 1 went elsewhere, 2 below cutoff, 3 suppressed, 4 moved away, 5 no raw maximum"),
        "nearest_*_px": ("px", "nearest surviving candidate"), "choices": ("count", "listed detections in reach"),
        "moved_in": ("boolean", "in reach only after the correction")},
    "pair_facts": {
        "primary": ("boolean", "2.5 to below 4 px apart"),
        "separation_over_diameter": ("ratio", "separation over the calibrated disk diameter"),
        "weak_members": ("count", "weak sites among the two"),
        "weaker_percentile": (_SHARE, "strength rank of the weaker"),
        "nearest_neighbors": ("boolean", "one is the nearest neighbor of the other"),
        "ideal_two_peaks": ("boolean", "the perfect prediction has two peaks"),
        "ideal_both_accurate": ("boolean", "and both decoded centers are within half the separation")},
    "pair_outcomes": {
        "stage_*": ("name", "first condition that fails"), "outcome_*": ("name", "the same in plain words"),
        "raw": ("boolean", "two raw maxima"), "survive": ("boolean", "two after the suppression"),
        "refined": ("boolean", "two corrected centers within half the separation"),
        "associated": ("boolean", "both matched within half the separation"),
        "peaks": ("count", "raw maxima near either")},
    "pair_summary": {
        "division": ("name", "how the pairs are divided"), "value": ("as the division", "level of the division"),
        "ideal_*": ("count", "separate in the perfect prediction"), "raw": ("count", "two raw maxima"),
        "survive": ("count", "two maxima after the suppression"),
        "refined": ("count", "two corrected centers within half the separation"),
        "associated": ("count", "both matched within half the separation"),
        "recovered_*": ("count", "both in the list at this cutoff"), "*": ("count", "pairs lost this way")},
    "*_transitions": {
        "before": ("code or name", "outcome under Original"), "after": ("code or name", "outcome under Mixed"),
        "size": ("count", "sites or pairs"), "group": ("name", "sites or pairs that are counted")},
    "valleys": {"pair": ("index", "row of the pair"), "same_pixel": ("boolean", "both members share one peak pixel"),
                "valley_depth": ("logit", "lower peak minus the minimum between them")},
    "flow_errors": {
        "population": ("name", "fixed: matched before the correction; common: same match before and after"),
        "stratum": ("name", "division"), "level": ("name", "level of the division"),
        "matches": ("count", "detections"), "median_px": ("px", "median center error"),
        "p90_px": ("px", "90th percentile of the center error"), "bias_*_px": ("px", "mean signed error"),
        "within_*": (_SHARE, "of the matches"), "sites_within_*": (_SHARE, "of all eligible sites")},
    "flow_changes": {
        "rescued_sites": ("count", "found only after the correction"), "lost_sites": ("count", "found only before it"),
        "switched_detections": ("count", "matched to another site"), "recall_*": (_SHARE, "recall of all sites"),
        "weak_recall_*": (_SHARE, "recall of weak sites"),
        "*fp_per_frame_*": ("count/frame", "(bright) false positives")},
    "center_errors": {"error_from_px": ("px", "lower end of the 0.05 px bin"), "matches": ("count", "detections")},
    "synthetic_*": {
        "direction_deg": ("degree", "direction of the pair"), "phase_*": ("px", "distance from the pixel center"),
        "maxima": ("count", "decoded maxima"), "two_peaks": ("boolean", "two different maxima"),
        "both_accurate": ("boolean", "both within half the separation"),
        "error_px": ("px", "error after the correction"),
        "anchor_error_px": ("px", "error of the integer peak"), "status": ("code", "see proposals")},
    "contrast": {
        "band": ("index", "0 to 9, tenths of the weak U training sites; -1: contrast undefined"),
        "recall": (_SHARE, "at the cutoff of the kind"), "recall_pooled": (_SHARE, "at the pooled cutoff"),
        "median_C": ("contrast", "median"), "strength_percentile_*": (_SHARE, "quartiles of the strength rank"),
        "sites_in_frame_*": ("count", "quartiles of the sites per frame")},
    "visibility": {"percentile": ("name", "background percentile that divides them"), "above": ("boolean", "above it"),
                   "recall": (_SHARE, "at the cutoff of the kind")},
    "background*": {
        "candidates": ("count", "pixels that qualify"), "neighbors": ("count", "accepted sites within 10 px"),
        "row": ("px", "background place, -1 without"), "col": ("px", "background place, -1 without"),
        "band_row": ("px", "background place in the same contrast band, -1 without"),
        "band_col": ("px", "background place in the same contrast band, -1 without"),
        "band_?": ("as I and C", "I and C there"), "matched": ("count", "sites with a background place"),
        "site_*": ("as named", "median over the sites"),
        "control_*": ("as named", "median over the background places")},
    "proximity": {
        "pairs": ("count", "weak sites with a background place"), "stage": ("name", "decoding stage"),
        "site_rate": (_SHARE, "sites with a candidate in reach"),
        "control_rate": (_SHARE, "background places with one"),
        "only_site": ("count", "only the site has one"), "only_control": ("count", "only the background place has one"),
        "difference": (_SHARE, "site rate minus background rate; this is not recall"),
        "median_logit_*": ("logit", "strongest candidate within 2 px")},
    "bright": {
        "event": ("index", "row of the detection in the matches"),
        "outcome": ("name", "true, false, duplicate or ignored"),
        "rank_I": (_SHARE, "training percentile of I"),
        "texture": ("fraction of the beam", "spread of the disk pixels"),
        "radius_px": ("px", "distance from the beam"), "neighbors": ("count", "accepted sites within 10 px"),
        "nearest_*_px": ("px", "distance to such a site"), "above": ("boolean", "in the list at the common recall"),
        "above_prefix": ("boolean", "in the list at 50 false positives per frame"),
        "eligible": ("boolean", "a protected penalty could act on it")},
    "bright_counts": {
        "level": ("name", "bright: training 90th, very bright: 99th percentile of I; bright in contrast: 90th of C"),
        "true": ("count", "true positives"), "false": ("count", "false positives that are no duplicates"),
        "duplicate": ("count", "false positives next to a taken site"),
        "ignored": ("count", "next to an unresolved site"),
        "true_sites*": ("count", "bright accepted sites")},
    "bright_partners": {
        "i_class": ("index", "0: training percentile 90-95, 1: 95-99, 2: above 99, of I"),
        "false_event": ("index", "row in the matches"), "true_event": ("index", "row in the matches, -1 without"),
        "partner": ("name", "where the partner comes from")},
    "bright_balance": {
        "feature": ("name", "compared feature"), "false_detections": ("count", "bright false detections"),
        "matched": ("count", "with a partner"), "compared": ("count", "pairs with both values"),
        "median_*": ("as the feature", "median of the false or the true detections"),
        "standardized_difference": ("ratio", "mean difference over the pooled standard deviation")},
    "penalty": {
        "bright_errors*": ("count", "bright counted errors at the common recall, in total or per frame"),
        "eligible_families": ("count", "families with such errors"), "eligible_share": (_SHARE, "of the bright errors"),
        "eligible*": ("count", "errors that a protected penalty may act on, in total or per frame"),
        "already_rejected_share": (_SHARE, "bright false candidates that the ranking keeps below the cutoff"),
        "bright_true_sites": ("count", "bright accepted sites"), "bright_true_recall": (_SHARE, "of them found"),
        "recall_at_risk": (_SHARE, "bright recall lost if the errors were cut by score alone")},
    "lattice_*": {
        "mapping": ("name", "fit whose detections define the lattice"),
        "reason": ("name", "ok, or why no lattice fits"),
        "n_anchors": ("count", "detections that define it"), "support_z": ("score", "support against chance"),
        "heldout_fraction": (_SHARE, "held-out detections near a node"),
        "heldout_z": ("score", "the same against chance"),
        "chance": (_SHARE, "expected by chance"), "rms": ("px", "residual"), "nodes": ("count", "nodes in the mask"),
        "occupied": ("count", "nodes near an accepted site"), "uncertain": ("count", "nodes near an unresolved one"),
        "empty": ("count", "other nodes"), "unassessable": ("count", "nodes without an independent fit"),
        "fitted": ("count", "frames with a lattice"), "compared_nodes": ("count", "empty nodes with a place in a gap"),
        "node_rate": (_SHARE, "empty nodes with a listed detection"), "gap_rate": (_SHARE, "gap places with one"),
        "near_sites": ("count", "accepted sites on the lattice"), "off_sites": ("count", "accepted sites off it"),
        "not_assessable_sites": ("count", "without an independent fit"), "recall_near": (_SHARE, "sites on it"),
        "recall_off": (_SHARE, "sites off it"),
        "difference_at_equal_strata": (_SHARE, "on minus off at equal angle, brightness, strength and crowding"),
        "off_sites_compared": (_SHARE, "of the off sites, covered by that comparison")},
    "capacity*": {
        "division": ("name", "how the frames are divided"), "value": ("name", "level of the division"),
        "target": ("name", "sites that need a query"), "queries": ("count", "queries per frame"),
        "effective_slots": ("count", "queries that can give a detection"),
        "ceiling": (_SHARE, "largest possible recall"), "overflow": (_SHARE, "frames with more sites than queries"),
        "total": ("count", "sites"), "*": ("count/frame", "statistic of the sites per frame")},
    "training_counts": {
        "accepted": ("count", "accepted sites"), "unresolved": ("count", "unresolved sites"),
        "maxima": ("count", "raw maxima"), "duplicates": ("count", "unmatched detections next to a site")},
    "matching_cost": {
        "sites": ("count", "centers to assign"), "*_seconds": ("s", "median of three runs on one core"),
        "cost_matrix_bytes": ("B", "in double precision")},
    "memory": {"*_bytes": ("B", "per frame, from the shapes of a set decoder with six layers")},
    # -------------------------------------------------------------------------------------------------- costs, package
    "gpu_units": {"unit": ("name", "work unit"), "outcome": ("name", "complete, paused or end of the job")},
    "cpu_steps": {"stage": ("name", "prepare or post job"), "step": ("name", "step"),
                  "largest_process_bytes": ("B", "largest resident memory of one process so far"),
                  "cpu_seconds_so_far": ("s", "CPU time of the job so far")},
    "jobs": {
        "name": ("name", "job name"), "state": ("name", "Slurm state when the package was written"),
        "start": ("time", "start of the allocation"), "elapsed_hours": ("h", "allocated time so far"),
        "requested_hours": ("h", "requested GPU time"), "gpu_hours": ("h", "charged to this round"),
        "cpu_core_hours": ("h", "allocated CPU threads times time"),
        "gpu_idle_fraction": (_SHARE, "samples without GPU use")},
    "latency": {
        "network_ms*": ("ms", "network, one frame at a time"), "decoder_ms*": ("ms", "decoder on one core"),
        "end_to_end_ms*": ("ms", "from the measured plane to the list"), "maxima*": ("count", "raw maxima")},
    "scratch_index": {"path": ("path", "below the run folder"), "receipt": ("name", "receipt that vouches for it"),
                      "rows": ("count", "rows of a table")},
    "figures": {"file": ("path", "below the package"), "title": ("text", "title"), "caption": ("text", "caption"),
                "sources": ("path", "tables behind it")},
    "examples": {
        "case": ("name", "case"), "basis": ("name", "chosen by hash, content or outcome"), "rule": ("text", "rule"),
        "eligible_*": ("count", "items or frames that the rule could choose"),
        "crop_*": ("px", "center of the crop"), "*_cutoff": ("logit", "real cutoff of the shown list"),
        "*_found": ("count", "sites found by this method"), "*_false": ("count", "its counted false positives"),
        "*_ignored": ("count", "its ignored detections"), "disk_radius_px": ("px", "radius of the drawn outlines"),
        "file": ("path", "below the package")},
    "bright_pairs": {
        "pair": ("index", "row of the figure"), "class": ("name", "false or true detection"),
        "partner": ("name", "where the partner comes from"), "eligible_pairs": ("count", "pairs to choose from"),
        "nearest_accepted_px": ("px", "distance to such a site"),
        "neighbors": ("count", "accepted sites within 10 px")},
    "plane_alignment": {"row": ("px", "center of the crop"), "col": ("px", "center of the crop")},
    "training_snapshots": {}}

# Columns that mean the same in every table.
COMMON: dict[str, Entry] = {
    "arm": ("name", "training data of the detector: Original or Mixed; -8: eight passes; -wide: more views"),
    "seed": ("index", "random seed of the fit"), "part": ("name", "part of the data"),
    "kind": ("name", "U: original view, Z: stored zone view, F: stored free view, ZF: mean of Z and F"),
    "scope": ("name", "pooled, a kind of view, ZF: mean of Z and F, or _<angle in mrad>"),
    "angle": ("mrad", "convergence semiangle, or all"), "alpha_mrad": ("mrad", "convergence semiangle, or all"),
    "role": ("name", "frozen role of the material family"), "system": ("name", "crystal system of the parent"),
    "group": ("name", "group of sites or pairs"),
    "point": ("name", "prefix: cutoff of the kind; pooled: one for all kinds"),
    "position": ("name", "anchor: integer peak; refined: after the correction"),
    "control": ("name", "how the background places are matched"),
    "radius_px": ("px", "matching tolerance"), "fp_per_frame": ("count/frame", "counted false positives"),
    "precision": (_SHARE, "true / (true + counted false); ignored detections are in neither"),
    "recall": (_SHARE, "found per eligible site"), "candidate_share": (_SHARE, "sites with any candidate within 2 px"),
    "supported": ("boolean", "the ranking reaches this rate and the group exists"),
    "families": ("count", "material families"), "parents": ("count", "original specimens"), "views": ("count", "views"),
    "frames": ("count", "frames"), "sites": ("count", "accepted sites"), "pairs": ("count", "pairs"),
    "weak_sites": ("count", "weak sites"), "accepted_sites": ("count", "accepted sites"),
    "unresolved_sites": ("count", "unresolved sites"), "detections": ("count", "detections"),
    "duplicates": ("count", "false positives next to a taken site"),
    "near_duplicates": ("count", "detections close to one of higher score"),
    "fallbacks": ("count", "detections without a valid correction"), "unmatched_share": (_SHARE, "without a partner"),
    "crowding": ("name", "accepted sites per frame"), "thickness_band": ("name", "depth band"),
    "separation_px": ("px", "distance to the nearest accepted site, or between the two sites"),
    "fine_bin_px": ("px", "lower end of the 0.25 px separation bin"),
    "frame": ("index", "position of the frame in its part"),
    "site": ("index", "row of the site, or rank before matching"),
    "rank": ("index", "rank within the frame"), "logit": ("logit", "score"), "row": ("px", "row, beam at 128"),
    "col": ("px", "column, beam at 128"), "anchor_row": ("px", "row of the integer peak"),
    "anchor_col": ("px", "column of the integer peak"), "I": ("fraction of the beam", "mean 3 x 3 intensity"),
    "C": ("contrast", "disk against its rim"), "I_G": ("potential", "A8 strength of the site"),
    "z": ("score", "A8 score of the site"), "strength_rank": ("index", "0 is the strongest site of the frame"),
    "percentile": (_SHARE, "strength rank within the frame, 0 is the strongest"),
    "bright": ("boolean", "I at or above the training 90th percentile"),
    "brightest": ("boolean", "I at or above the training 99th percentile"),
    "bright_C": ("boolean", "C at or above the training 90th percentile"),
    "visible": ("boolean", "C above the background 99th percentile"),
    "valid_I": ("boolean", "enough valid pixels for I"), "valid_C": ("boolean", "enough valid pixels for C"),
    "family": ("index", "position in the sorted family names"), "family_id": ("id", "material family"),
    "parent_uuid": ("id", "original specimen"), "child_uuid": ("id", "view"), "sim_id": ("id", "simulation"),
    "frame_id": ("id", "archive, view, simulation and depth"), "formula": ("text", "formula of the parent"),
    "row_id": ("index", "row of the catalog"), "mat_id": ("id", "material of the source database"),
    "root_key": ("name", "archive"), "rel_path": ("path", "below the archive"),
    "depth_index": ("index", "thickness step"), "thickness_A": ("angstrom", "specimen thickness"),
    "direction": ("indices", "requested zone direction"), "[uvw]": ("index", "requested direction or parameter"),
    "theta_?": ("degree", "recorded orientation"), "phi": ("degree", "recorded orientation"),
    "orientation_seed": ("index", "recorded seed of the orientation"),
    "metric_change": ("ratio", "largest change of the cell metric if the lattice matrix is transposed"),
    "system_changed": ("boolean", "that also changes the crystal system"),
    "eligible": ("boolean", "may be used"), "reasons": ("text", "why not, separated by semicolons"),
    "panel": ("name", "train, primary, additional, unused or unmatched"),
    "view_rank": ("index", "position in the fixed order of the views of a parent"),
    "matched": ("boolean", "the parent has U, Z and F"), "clipped": ("count", "pixels above the ceiling of the window"),
    "meas_max": ("fraction of the beam", "largest measured value"),
    "meas_digest": ("hash", "SHA-256 of the measured plane"),
    "pots_digest": ("hash", "SHA-256 of the potential plane"), "*sha256": ("hash", "SHA-256"),
    "dataset_version": ("name", "version of the frame list"), "bytes": ("B", "size"),
    "pass": ("index", "passes finished"), "update": ("count", "optimizer updates so far"),
    "lr": ("rate", "learning rate"),
    "queries": ("count", "queries per frame"), "job": ("id", "Slurm job"), "seconds": ("s", "duration"),
    "train_seconds": ("s", "training time so far")}


def describe(table: str, column: str) -> Entry | None:
    """Unit and meaning of a column: the entry of the table, else the common one, else ``None``.

    .. code-block:: python

        describe("effects", "delta")        # ('as the quantity', 'mean effect of the seeds')
    """
    groups = [v for k, v in FIELDS.items() if fnmatch.fnmatchcase(table, k)]
    exact = next((g[column] for g in [*groups, COMMON] if column in g), None)
    if exact is not None:
        return exact
    for g in (*groups, COMMON):
        for pattern, entry in g.items():
            if fnmatch.fnmatchcase(column, pattern):
                return entry
    return None


__all__ = ["COMMON", "FIELDS", "ROWS", "describe", "table_of"]
