"""Why the semantic layer is inert: four panels built from the open-source
DeepSC table and our own link diagnostics.

Output: runs/semantic_audit/semantic_audit.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "ss_k_SNR.csv")
OUT = os.path.join(ROOT, "runs", "semantic_audit")
LINK = os.path.join(
    ROOT, "runs", "v23_beta4_sim15_2000_seed0",
    "link_diag_v17standardJoint_users25_uavs4_seed0_jlr3e-05_jti1_20261205_152958.csv")
os.makedirs(OUT, exist_ok=True)

raw = pd.read_csv(SRC, header=None)
snr = raw.iloc[0].to_numpy(float)
T = raw.iloc[1:].to_numpy(float)          # 20 x 500, k = 1..20
K = np.arange(1, 21)
CEIL = 20.0

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.2, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 160, "savefig.dpi": 160,
})

fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2))

# ---------------- (a) chi(k, SNR) with our operating point ----------------
ax = axes[0, 0]
sub = (snr >= -10) & (snr <= 20)
cmap = LinearSegmentedColormap.from_list("sim", ["#f7f7f7", "#9ecae1", "#1f4e79"])
im = ax.pcolormesh(snr[sub], K, T[:, sub], cmap=cmap, vmin=0.36, vmax=0.99,
                   shading="nearest")
ax.set_xlabel("SNR at the semantic decoder (dB)")
ax.set_ylabel("number of semantic symbols  k")
ax.set_title("(a) The open-source DeepSC table stops at 20 dB;\n"
             "our Bob / Eve links sit at 37 / 24 dB", fontsize=10.2)
ax.axvline(20, color="#c0392b", lw=1.6, ls="--")
ax.annotate("table ceiling,\neverything clamps here", xy=(20, 2.4), xytext=(8.4, 2.4),
            fontsize=8.0, color="#c0392b", va="center",
            arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1))
ax.annotate("our links\nlive here", xy=(19.4, 15.5), xytext=(15.6, 11.4),
            fontsize=8.0, color="white", ha="right", weight="bold",
            arrowprops=dict(arrowstyle="->", color="white", lw=1.2))
cb = fig.colorbar(im, ax=ax, pad=0.02)
cb.set_label(r"semantic similarity  $\chi$", fontsize=8.5)
cb.ax.tick_params(labelsize=7.5)

# ---------------- (b) chi/k vs k: the optimum is a corner ----------------
ax = axes[0, 1]
i20 = int(np.argmin(np.abs(snr - CEIL)))
chi20 = T[:, i20]
ax.plot(K, chi20 / K, "o-", color="#1f4e79", lw=1.6, ms=4)
ax.plot(K, chi20, "s--", color="#7f8c8d", lw=1.2, ms=3.5)
ax.axhline(0.90, color="#c0392b", lw=1.1, ls=":")
ax.axvspan(8, 12, color="#f39c12", alpha=0.16)

ax.text(13.2, 0.115, r"$\chi(k)/k$" + "   S-SE objective", color="#1f4e79",
        fontsize=8.6, fontweight="bold")
ax.text(14.4, 1.012, r"$\chi(k)$" + "   similarity", color="#5d6d7e",
        fontsize=8.6, fontweight="bold")
ax.text(1.4, 0.855, "similarity floor 0.90", color="#c0392b", fontsize=8.0)

ax.plot([4], [chi20[3] / 4], "*", ms=14, color="#c0392b", zorder=5)
ax.annotate("argmax $k=4$\n(smallest k that clears 0.90)", xy=(4.2, chi20[3] / 4),
            xytext=(5.4, 0.30), fontsize=8.0, color="#c0392b",
            arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0))
ax.text(0.52, 0.60, "our policy lives in the shaded\nband: $\\chi$ moves only 0.016\nthere (0.8 %, non-monotone)",
        transform=ax.transAxes, fontsize=7.5, color="#8a5a00")
ax.set_xlabel("number of semantic symbols  k")
ax.set_ylabel("value")
ax.set_xlim(0.5, 20.5)
ax.set_ylim(0, 1.10)
ax.set_title("(b) k has a single constant optimum, so it cannot be learned",
             fontsize=10.2)

# ---------------- (c) link SINR distributions vs the ceiling ----------------
ax = axes[1, 0]
d = pd.read_csv(LINK)
b = d.sinr_b_db.to_numpy()
e = d.sinr_e_db.to_numpy()
bins = np.linspace(-45, 60, 106)
ax.hist(b, bins=bins, density=True, color="#1f4e79", alpha=0.55, label="Bob (UAV)")
ax.hist(e, bins=bins, density=True, color="#c0392b", alpha=0.42, label="Eve")
ax.axvline(20, color="0.15", lw=1.6, ls="--")
fb = 100.0 * np.mean(b > 20)
fe = 100.0 * np.mean(e > 20)
ax.text(0.03, 0.70, f"20 dB table ceiling\nBob  {fb:.0f} % above\nEve  {fe:.0f} % above",
        transform=ax.transAxes, fontsize=8.2, color="0.15")
ax.set_xlabel("SINR at the receiver (dB)")
ax.set_ylabel("density")
ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_title("(c) most links sit above the table, so chi is a constant",
             fontsize=10.2)
ax.text(0.03, 0.06, f"both sides clamped: {100*np.mean((b>20)&(e>20)):.1f} % of links\n"
                    "there SSR is exactly zero", transform=ax.transAxes,
        fontsize=7.8, color="0.38")

# ---------------- (d) SSR is a step on Eve's SNR ----------------
ax = axes[1, 1]
edges = np.arange(-40, 22, 4)
ctr, mean_ssr = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (e >= lo) & (e < hi)
    if m.sum() < 500:
        continue
    ctr.append((lo + hi) / 2)
    mean_ssr.append(d.ssr_msuts_per_s[m].mean())
ax.bar(ctr, mean_ssr, width=3.5,
       color=["#c0392b" if c < 20 else "#95a5a6" for c in ctr],
       edgecolor="white", linewidth=0.6)
ax.axvline(20, color="0.15", lw=1.4, ls="--")
ax.set_xlim(-42, 44)
ax.set_ylim(0, 1.72)
ax.text(22.4, 1.42, "above 20 dB both $\\chi$'s clamp\nto the same value, so SSR $\\equiv$ 0",
        fontsize=7.9, color="0.20", va="top")
ax.annotate("", xy=(20.6, 0.06), xytext=(24.0, 1.10),
            arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0))
ax.text(22.4, 0.72, "corr(SSR, jammer range)  $+0.03$\n"
                    "corr(SSR, UE range)      $-0.12$\n"
                    "corr(SSR, Eve SINR)      $-0.37$",
        fontsize=7.6, color="#1f4e79", va="top")
ax.set_xlabel("Eve's SINR (dB)")
ax.set_ylabel("mean semantic secrecy rate (MSUTs/s)")
ax.set_title("(d) SSR switches on Eve's SNR, not on our policy", fontsize=10.2)

fig.suptitle("Semantic layer audit: the DeepSC table is copied correctly, "
             "but it is read outside its valid range", fontsize=12, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.962))
out = os.path.join(OUT, "semantic_audit.png")
fig.savefig(out)
print("saved", out)

pd.DataFrame({"k": K, "chi_at_20dB": chi20, "chi_over_k": chi20 / K}).to_csv(
    os.path.join(OUT, "chi_vs_k.csv"), index=False)
print("frac Bob clamped %.3f  Eve clamped %.3f  both %.3f"
      % (fb / 100, fe / 100, np.mean((b > 20) & (e > 20))))
print("mean SSR when both clamped: %.6f" % d.ssr_msuts_per_s[(b > 20) & (e > 20)].mean())
