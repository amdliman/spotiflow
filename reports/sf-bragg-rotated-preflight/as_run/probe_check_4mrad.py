# ruff: noqa
# As it ran on 2026-12-29; only the line breaks were changed. Wrote ../probe4.csv: six thicknesses at 4 mrad; the other probe is the 1 mrad probe of the same view.
# $S is a scratch folder.
import os, time
from pathlib import Path

S = Path(os.environ["S"])
home = S / "real"
os.environ["BRAGG_SPOTIFLOW_RUNS"], os.environ["BRAGG_ROTATED_CONFIG"] = str(home / "runs"), str(home / "rotated.yaml")
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from bragg_spotiflow.rotated.settings import load_study, ARCHIVE
from bragg_spotiflow.rotated.guard import RotatedGuard, COLUMNS
from bragg_spotiflow.a8.rule import label_mean, mean_plane, eligible_sites, PEAK

DEPTHS = [0, 2, 6, 12, 18, 24]


def read(job):
    s, guard, kind, child, paths = job
    d = {
        a: guard.read(ARCHIVE, p, ("dataMeas", "dataProbe", "dataPots") if a == 4 else ("dataPots",), "probe-check")
        for a, p in paths
    }
    probe1 = guard.read(ARCHIVE, dict(paths)[1], ("dataProbe",), "probe-check")["dataProbe"]
    out = []
    for i in DEPTHS:
        t = label_mean(mean_plane([d[a]["dataPots"][:, :, i] for a in (1, 2, 4)]), s.rule)
        n = int(((t["label"] == PEAK) & eligible_sites(t["row"], t["col"], 4)).sum())
        out.append(
            (
                dict(kind=kind, child=child, thickness_A=20 * (i + 1), count=n),
                d[4]["dataMeas"][:, :, i],
                d[4]["dataProbe"],
                probe1,
                d[4]["dataPots"][:, :, i],
            )
        )
    return out


if __name__ == "__main__":
    import torch
    from bragg_spotiflow.round3.fcunet_port import FCUNet, average_passes
    from bragg_spotiflow.round3.fcunet_checks import correlation
    from bragg_spotiflow.labels import geometric_mask

    s = load_study()
    m = s.layout.manifest
    t0 = time.time()
    v = pd.read_parquet(m / "views.parquet")
    v = v[(v["role"] == "detector") & v["reason"].isin(["", "not_in_rehearsal"])]
    v = pd.concat(
        [v[v["kind"] == k].sample(frac=1, random_state=1).drop_duplicates("family_id").head(36) for k in "ZF"]
    )
    t = v.drop(columns=["stacks"]).merge(pd.read_parquet(m / "stacks.parquet"), on=["root_key", "child_uuid"])[COLUMNS]
    guard = RotatedGuard(s.root(ARCHIVE), t, home / "probe_access", ("detector",))
    jobs = [
        (s, guard, g["kind"].iloc[0], c, [(int(a), p) for a, p in zip(g["alpha_mrad"], g["rel_path"])])
        for c, g in t.groupby("child_uuid")
    ]
    with ProcessPoolExecutor(12) as pool:
        rows = [x for part in pool.map(read, jobs) for x in part]
    f = pd.DataFrame([r[0] for r in rows])
    print(len(f), "frames", round(time.time() - t0, 1), flush=True)
    meas, probe, wrong, pots = (
        torch.from_numpy(np.stack([r[k] for r in rows]).astype(np.float32)) for k in (1, 2, 3, 4)
    )
    torch.cuda.set_per_process_memory_fraction(0.12)
    net = FCUNet.from_weights(s.layout.fcunet / "weights.npz").to("cuda")
    ids = [f"{a}/{b}" for a, b in zip(f["child"], f["thickness_A"])]
    mask = geometric_mask(4.0)
    for name, p in (("right", probe), ("other", wrong)):
        out = np.concatenate(
            [
                average_passes(net, meas[a : a + 8].cuda(), p[a : a + 8].cuda(), ids[a : a + 8], 5)[0].cpu().numpy()
                for a in range(0, len(f), 8)
            ]
        )
        f[name] = [correlation(o, q, mask) for o, q in zip(out, pots.numpy())]
    f["gain"] = f["right"] - f["other"]
    f["better"] = f["gain"] > 0
    f["crowded"] = f["count"] >= f.groupby("thickness_A")["count"].transform(lambda x: x.quantile(0.75))
    f.to_csv(S / "probe4.csv", index=False)
    print(
        f.pivot_table(
            index="thickness_A",
            columns=["kind"],
            values=["better", "gain", "right"],
            aggfunc={"better": "mean", "gain": "median", "right": "median"},
        ).round(3)
    )
    print(f.groupby("crowded")["better"].mean(), f["better"].mean(), f["gain"].median(), round(time.time() - t0, 1))
