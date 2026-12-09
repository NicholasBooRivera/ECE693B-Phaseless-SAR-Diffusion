import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import XS, YS
FT = 0.3048
d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/real_batch")
S = json.loads((d / "summary.json").read_text())
names = sorted(S)
cond = S[names[0]].get("cond", "ENVSj")
lab = "MODEL: average of 32 (" + ("phaseless" if cond == "ENVSj" else "envelopes + coherent") + ")"
cols = [("bp", "coherent BP (needs phase)", "coherent"), ("env", "envelope BP (phaseless)", "envelope"),
        ("mean", lab, "model"), ("s0", "model: one sample", None)]
fig, axs = plt.subplots(len(names), 4, figsize=(11, 2.75 * len(names)), squeeze=False)
ext = [XS[0] / FT, XS[-1] / FT, YS[0] / FT, YS[-1] / FT]
for i, n in enumerate(names):
    z = np.load(d / f"{n}.npz")
    for j, (key, title, dk) in enumerate(cols):
        ax = axs[i, j]
        img = z["samples"][0] if key == "s0" else z[key]
        ax.imshow(img, cmap="gray", vmin=-1, vmax=1, origin="lower", extent=ext)
        for det in (S[n][dk] if dk else []):
            ax.plot(det["x_ft"], det["range_ft"], "o", mfc="none", mec="r", ms=11, mew=1.4)
            if dk == "model":
                ax.annotate(f"{det['score']:.2f} [{det['support']}]", (det["x_ft"], det["range_ft"]),
                            xytext=(5, 5), textcoords="offset points", color="yellow", fontsize=7)
        ax.set_xticks([-8, 0, 8]); ax.set_yticks([0, 5, 10, 15, 20])
        if i == 0: ax.set_title(title, fontsize=9)
        if j == 0: ax.set_ylabel(f"{n[-6:]}\nrange [ft]", fontsize=9)
        if i == len(names) - 1: ax.set_xlabel("cross-range [ft]", fontsize=8)
fig.suptitle(f"{S[names[0]].get('run', '')}, real scans, blind run: red = detections (fixed thresholds from simulation); "
             "model labels = score [samples agreeing]", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.995)); fig.savefig(d / "real_batch.png", dpi=110)
print(d / "real_batch.png")
