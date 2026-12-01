"""Plot the zero-training Eve-gain scan: two questions, two panels."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "scan_eve_gain" / "scan_summary.json"
OUT = ROOT / "runs" / "scan_eve_gain" / "scan_eve_gain.png"

t = json.loads(SRC.read_text(encoding="utf-8"))
gains = np.array([float(k) for k in t], dtype=float)
order = np.argsort(gains)
gains = gains[order]
keys = [list(t.keys())[i] for i in order]

ssr0 = np.array([t[k]["ssr_nojam"] for k in keys])
chi_e = np.array([t[k]["chi_e_p50"] for k in keys])
dssr = np.array([t[k]["mean_dssr"] for k in keys])
frac = np.array([t[k]["frac_dssr_pos"] * 100 for k in keys])

fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=170)

# ---- panel A: does the clean-link margin become usable? -------------------
a = ax[0]
a.axhspan(0.5, 1.0, color="#c9e9c9", alpha=0.55, zorder=0,
          label="target margin 0.5-1.0")
a.plot(gains, ssr0, "o-", color="#1f5fa9", lw=2.2, ms=7, zorder=3,
       label=r"SSR$_{\rm nojam}$ (clean link)")
a.set_xlabel("Eve equivalent receiver gain (dB)", fontsize=11)
a.set_ylabel(r"clean-link semantic secrecy rate (M-SUt/s)", fontsize=11)
a.set_title("(a) Lowering Eve's gain does buy a usable margin", fontsize=11.5,
            loc="left", pad=8)
a.grid(alpha=0.3, ls=":")
a.legend(fontsize=9, loc="upper right", framealpha=0.95)
a.set_ylim(-0.05, max(ssr0) * 1.22)
for x, y in zip(gains, ssr0):
    a.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10),
               ha="center", fontsize=8.5, color="#1f5fa9")

# ---- panel B: but does jamming still reduce SSR? --------------------------
b = ax[1]
b.axhline(0.0, color="#8b1a1a", lw=1.6, ls="--", zorder=2,
          label=r"$\Delta$SSR = 0  (break-even)")
b.plot(gains, dssr, "s-", color="#b5432c", lw=2.2, ms=7, zorder=3,
       label=r"mean $\Delta$SSR on attacked links")
b.fill_between(gains, dssr, 0, color="#f0c7bb", alpha=0.5, zorder=1)
b.set_xlabel("Eve equivalent receiver gain (dB)", fontsize=11)
b.set_ylabel(r"$\Delta$SSR = SSR$_{\rm nojam}$ - SSR$_{\rm jam}$  (M-SUt/s)",
             fontsize=11)
b.set_title("(b) ... but jamming still RAISES SSR at every setting",
            fontsize=11.5, loc="left", pad=8)
b.grid(alpha=0.3, ls=":")
b.legend(fontsize=9, loc="upper right", framealpha=0.95)
b.set_ylim(min(dssr) * 1.18, 0.10)
ax2 = b.twinx()
ax2.plot(gains, frac, "^:", color="#4c7a4c", lw=1.6, ms=6, zorder=3,
         label="share of attacked links with $\\Delta$SSR>0")
ax2.set_ylabel("share of attacked links with $\\Delta$SSR>0  (%)", fontsize=10,
               color="#4c7a4c")
ax2.tick_params(axis="y", colors="#4c7a4c")
ax2.set_ylim(0, 100)
ax2.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
for x, y in zip(gains, dssr):
    b.annotate(f"{y:+.2f}", (x, y), textcoords="offset points", xytext=(0, -15),
               ha="center", fontsize=8.5, color="#b5432c")

fig.suptitle("Zero-training scan over Eve's receiver gain (30 paired episodes, frozen UAV+jammer)",
             fontsize=12, y=1.005)
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("SAVED", OUT)
print("gain  SSR_nojam  chi_e  dSSR   frac>0%")
for k, s0, ce, ds, fr in zip(gains, ssr0, chi_e, dssr, frac):
    print(f"{k:6.0f}  {s0:8.3f}  {ce:5.3f} {ds:+7.3f} {fr:6.1f}")
