"""Why the raw brightness check of the recount failed: every saved site intensity against the raw planes, under both
rounding rules. Runs in about 10 s on a login node:  python site_rounding.py <run folder>

``rint`` is the rule of the measurement (`a8.rule.nearest_pixels`, exact halves go to the even pixel), ``floor`` is
``floor(x + 0.5)``, which the recount used until the fix.
"""

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import uniform_filter

root = Path(sys.argv[1])
raw = np.load(root / "fcunet" / "meas.npy", mmap_mode="r")
offsets = np.load(root / "cache" / "primary" / "peak_offsets.npy")
columns = ["frame", "row", "col", "measured_I"]
t = pq.read_table(root / "references" / "primary_sites.parquet", columns=columns).to_pandas()
rc, saved, frame = t[["row", "col"]].to_numpy(np.float64), t["measured_I"].to_numpy(np.float64), t["frame"].to_numpy()
pixel = {"rint": np.rint(rc).astype(int), "floor": np.floor(rc + 0.5).astype(int)}
tie = (pixel["rint"] != pixel["floor"]).any(axis=1)
worst, wrong, wrong_ties = dict.fromkeys(pixel, 0.0), dict.fromkeys(pixel, 0), 0
for i in range(len(raw)):
    a, b = offsets[i], offsets[i + 1]
    assert (frame[a:b] == i).all()
    plane = np.asarray(raw[i], np.float64)
    mean = uniform_filter(plane, 3, mode="constant")
    for name, p in pixel.items():
        # A site without a defined intensity has no value to check.
        d = np.nan_to_num(np.abs(mean[p[a:b, 0], p[a:b, 1]] - saved[a:b]) / plane.max())
        worst[name] = max(worst[name], float(d.max(initial=0)))
        wrong[name] += int((d > 1e-5).sum())
        if name == "floor":
            wrong_ties += int(((d > 1e-5) & tie[a:b]).sum())
print(f"sites {len(t)}, of them without a defined intensity {int(np.isnan(saved).sum())}; frames {len(raw)}")
print(f"sites on an exact half pixel that the two rules round differently: {int(tie.sum())} "
      f"in {len(np.unique(frame[tie]))} frames")
for name in pixel:
    print(f"{name}: largest difference {worst[name]:.1e} of the frame maximum, "
          f"sites above the limit of 1e-05: {wrong[name]}")
print(f"of the sites above the limit with floor, on an exact half pixel: {wrong_ties}")
