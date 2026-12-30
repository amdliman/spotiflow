# ruff: noqa
# As it ran on 2026-12-29; only the line breaks were changed. Wrote ../probe.csv. Needs the rehearsal folder (rehearsal.py prep) and the released FCU-Net weights.
# $S is a scratch folder.
"""Does the correct probe help the released FCU-Net (verified port, five seeded passes) on rotated detector-training frames?"""

import os, sys, time, json
from pathlib import Path

S = Path(os.environ["S"])
home = S / "real"
os.environ["BRAGG_SPOTIFLOW_RUNS"], os.environ["BRAGG_ROTATED_CONFIG"] = str(home / "runs"), str(home / "rotated.yaml")
import numpy as np, pandas as pd, torch
from bragg_spotiflow.rotated.settings import load_study, ARCHIVE
from bragg_spotiflow.rotated.guard import RotatedGuard, COLUMNS
from bragg_spotiflow.round3.fcunet_port import FCUNet, average_passes
from bragg_spotiflow.round3.fcunet_checks import input_contract
from bragg_spotiflow.round3.frames import WRONG_ALPHA

s = load_study()
m = s.layout.manifest
rng = np.random.default_rng(0)
v = pd.read_parquet(m / "views.parquet")
v = v[(v["role"] == "detector") & v["reason"].isin(["", "not_in_rehearsal"])]
v = v.sample(frac=1, random_state=0).drop_duplicates(["family_id"])
v = pd.concat([v[v["kind"] == k].head(24) for k in "ZF"])
t = v.drop(columns=["stacks"]).merge(pd.read_parquet(m / "stacks.parquet"), on=["root_key", "child_uuid"])[COLUMNS]
guard = RotatedGuard(s.root(ARCHIVE), t, home / "probe_access", ("detector",))
start = time.time()
rows, meas, probe, pots = [], [], [], []
from concurrent.futures import ThreadPoolExecutor


def read(r):
    d = guard.read(ARCHIVE, r.rel_path, ("dataMeas", "dataProbe", "dataPots"), "probe-check")
    k = {"Z": [6, 18], "F": [2, 12]}[r.kind]
    return [
        (
            dict(
                frame_id=f"{r.child_uuid}/{r.alpha_mrad}/{i}",
                kind=r.kind,
                alpha_mrad=int(r.alpha_mrad),
                thickness_A=20 * (i + 1),
                child=r.child_uuid,
            ),
            d["dataMeas"][:, :, i],
            d["dataProbe"],
            d["dataPots"][:, :, i],
        )
        for i in k
    ]


with ThreadPoolExecutor(8) as pool:
    for part in pool.map(read, t.itertuples()):
        for a, b, c, d in part:
            rows.append(a)
            meas.append(b)
            probe.append(c)
            pots.append(d)
f = pd.DataFrame(rows)
print("read", len(f), "frames of", f["child"].nunique(), "materials", round(time.time() - start, 1), "s", flush=True)
meas, probe, pots = (torch.from_numpy(np.stack(x).astype(np.float32)) for x in (meas, probe, pots))
first = {a: int(np.flatnonzero(f["alpha_mrad"] == a)[0]) for a in (1, 2, 4)}
wrong = torch.stack([probe[first[WRONG_ALPHA[a]]] for a in f["alpha_mrad"]])
torch.cuda.set_per_process_memory_fraction(0.12)
net = FCUNet.from_weights(s.layout.fcunet / "weights.npz").to("cuda")
ids = f["frame_id"].tolist()
out = {}
for name, p in (("mean", probe), ("wrong", wrong)):
    out[name] = np.concatenate(
        [
            average_passes(net, meas[a : a + 8].cuda(), p[a : a + 8].cuda(), ids[a : a + 8], 5)[0].cpu().numpy()
            for a in range(0, len(f), 8)
        ]
    )
panel = {
    "frame_id": np.array(ids),
    "meas": meas.numpy(),
    "probe": probe.numpy(),
    "pots": pots.numpy(),
    "wrong_probe": wrong.numpy(),
}
r = input_contract(panel, out["mean"], out["wrong"], f)
r["kind"] = f["kind"].to_numpy()
r["child"] = f["child"].to_numpy()
r.to_csv(S / "probe.csv", index=False)
g = r.assign(better=r["probe_gain"] > 0).groupby("alpha_mrad")
print(
    g.agg(
        frames=("better", "size"),
        better=("better", "mean"),
        median_gain=("probe_gain", "median"),
        corr=("correlation", "median"),
    )
)
print(
    r.assign(better=r["probe_gain"] > 0)
    .groupby(["alpha_mrad", "kind", "thickness_A"])
    .agg(better=("better", "mean"), gain=("probe_gain", "median"))
)
q = r[r["alpha_mrad"] == 4]
b = (q["probe_gain"] > 0).to_numpy()
print(
    "P(12-frame panel at 4 mrad has more than half better)",
    np.mean([rng.choice(b, 12, replace=False).mean() > 0.5 for _ in range(4000)]),
)
print("total", round(time.time() - start, 1))
