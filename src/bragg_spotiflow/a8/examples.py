"""Representative sites of one exported case, chosen by fixed rules from its label tables.

.. code-block:: python

    examples = example_sites(s, a8_table, a7_table, alpha=1)
"""

from __future__ import annotations

import pandas as pd

from bragg_spotiflow.a8.settings import Settings

FIELDS = ["kind", "why", "site_id", "a7_id", "row", "col", "radius_px", "q_inv_A", "z", "dip", "separation_px",
          "displacement_px", "ambiguous"]


def example_sites(s: Settings, sites: pd.DataFrame, a7_sites: pd.DataFrame, alpha: int) -> pd.DataFrame:
    """Up to ``examples_per_kind`` sites of every kind present at the selected angle.

    A site can appear under several kinds. ``z`` is the score on the mean for A8 sites and the single-map A7 score for
    A7 sites. Sites with an ambiguous 0.75 px association are listed as such and marked wherever they appear.

    .. code-block:: python

        example_sites(s, a8_table, a7_table, 4).kind.unique()
    """
    n, rule = s.a8["development"]["examples_per_kind"], s.a8["rule"]
    margin, outer = s.a8["development"]["near_threshold_margin"], s.a8["outer_px"]
    here = sites[sites[f"eligible_{alpha}mrad"]].rename(columns={f"a7_id_{alpha}mrad": "a7_id"})
    old = a7_sites[a7_sites["alpha_mrad"] == alpha]
    here = here.merge(old[["a7_id", "displacement_px", "ambiguous"]], on="a7_id", how="left")
    here["ambiguous"] = here["ambiguous"].eq(True)
    old = old.rename(columns={"a8_site_id": "site_id"}).merge(sites[["site_id", "dip", "separation_px"]], on="site_id",
                                                             how="left")
    peak, known = here["label"] == "peak", here["a7_id"].notna()
    retained, added = here[peak & known], here[peak & ~known]
    unresolved = here[here["label"] == "unresolved"]
    score_only = unresolved[unresolved["reason"] == "score_3_to_5"]
    shoulders = unresolved[unresolved["reason"] == "shoulder_dip_at_most_2"]
    close = here[here["reason"] == "dip_above_2"]

    def nearest(table: pd.DataFrame, column: str, value: float, within: float | None = None) -> pd.DataFrame:
        gap = (table[column] - value).abs()
        if within is not None:
            gap = gap[gap <= within]
        return table.loc[gap.sort_values(kind="stable").index[:n]]

    def middle(table: pd.DataFrame) -> pd.DataFrame:
        return nearest(table, "z", float(table["z"].median())) if len(table) else table

    def largest(table: pd.DataFrame, column: str) -> pd.DataFrame:
        return table.sort_values(column, ascending=False, kind="stable").head(n)

    strong = here[here["z"] >= rule["peak_z"]]
    moved = old["fate"].isin(["to_unresolved_score", "to_unresolved_shoulder"])
    lost = old["fate"].isin(["to_background", "no_a8_candidate", "a8_ineligible"])
    picks = [
        ("retained", "A7 center that stays a peak; z closest to the group median", middle(retained)),
        ("added", "peak without an A7 center; z closest to the group median", middle(added)),
        ("added_outer", f"highest z among added peaks at radius >= {outer} px",
         largest(added[added["radius_px"] >= outer], "z")),
        ("a7_to_unresolved", "A7 center now unresolved; highest A7 z", largest(old[moved], "z")),
        ("a7_lost", "A7 center without an A8 peak or unresolved site; highest A7 z", largest(old[lost], "z")),
        ("unresolved_score", "score 3 to 5; z closest to the group median", middle(score_only)),
        ("unresolved_shoulder", "z >= 5 but dip <= 2; z closest to the group median", middle(shoulders)),
        ("surviving_close_pair", "peak with a brighter neighbor within 5 px and dip > 2; smallest separation",
         close.sort_values("separation_px", kind="stable").head(n)),
        ("near_peak_threshold", f"z closest to {rule['peak_z']:g}", nearest(here, "z", rule["peak_z"], margin)),
        ("near_unresolved_threshold", f"z closest to {rule['unresolved_z']:g}",
         nearest(here, "z", rule["unresolved_z"], margin)),
        ("near_dip_threshold", f"dip closest to {rule['min_dip']:g}", nearest(strong, "dip", rule["min_dip"], margin)),
        ("ambiguous_association", "more than one possible partner within 0.75 px", old[old["ambiguous"]].head(n)),
    ]
    parts = [t.assign(kind=kind, why=why)[FIELDS] for kind, why, t in picks if len(t)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FIELDS)
