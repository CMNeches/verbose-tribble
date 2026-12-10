#!/usr/bin/env python

#import packages
import argparse, os, re
import numpy as np
import pandas as pd
from scipy import stats

ZINC = {176: "C176", 179: "H179", 238: "C238", 242: "C242"}
STRUCTURAL = ["R175H", "Y220C", "G245S", "R249S", "R282W"]
CONTACT = ["R248Q", "R248W", "R273H", "R273C"]
BLUE, ORANGE, GREY, BAND = "#0053D6", "#FF7D45", "0.6", "0.9"
MUT_RX = re.compile(r"^([A-Z])(\d+)([A-Z])$")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results.tsv"); ap.add_argument("--noise", default="noise_floor.tsv")
    ap.add_argument("--dbd", type=int, nargs=2, default=[94, 292])
    ap.add_argument("--out", default="slides_dbd"); ap.add_argument("--format", default="png", choices=["png", "svg", "pdf"])
    a = ap.parse_args()
    d = pd.read_csv(a.results, sep="\t", low_memory=False)
    if "status" in d: d = d[d["status"] == "ok"]
    d = d[d["kind"] == "missense"].copy()
    p = d["mutation"].astype(str).str.extract(MUT_RX)
    d["pos"] = pd.to_numeric(p[1], errors="coerce"); d["sub"] = p[2]
    d["dp"] = pd.to_numeric(d["delta_plddt_dbd"], errors="coerce")
    dbd = d[(d["pos"] >= a.dbd[0]) & (d["pos"] <= a.dbd[1])].dropna(subset=["dp"])
    thr = np.nan
    if os.path.exists(a.noise):
        nf = pd.read_csv(a.noise, sep="\t").set_index("column")
        if "plddt_dbd" in nf.index: thr = float(nf.loc["plddt_dbd", "max_abs_delta"])
    zn = dbd[dbd["pos"].isin(ZINC)]; rest = dbd[~dbd["pos"].isin(ZINC)]
    u = stats.mannwhitneyu(zn["dp"], rest["dp"], alternative="less") if len(zn) and len(rest) else None
    hs = d.groupby("mutation")["dp"].mean()                  # one value per mutation even if listed twice
    order = [x for x in STRUCTURAL + CONTACT if x in hs.index and np.isfinite(hs[x])]
    print(f"{len(dbd)} DBD missense variants; zinc n={len(zn)} median {zn['dp'].median():+.2f}, "
          f"other median {rest['dp'].median():+.2f}" + (f", p = {u.pvalue:.2g}" if u else "") + f"; noise floor {thr:.3g}")
    os.makedirs(a.out, exist_ok=True)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    ext = a.format
    ylo = min(dbd["dp"].min(), -1) * 1.1
    yhi = max(dbd["dp"].max(), thr if np.isfinite(thr) else 0.3) * 1.3 + 0.3

    def band(ax):
        if np.isfinite(thr): ax.axhspan(-thr, thr, color=BAND, zorder=0, lw=0)
        ax.axhline(0, color="0.5", lw=0.8, zorder=0)

    def p_scan(ax):
        band(ax)
        other = ~dbd["pos"].isin(ZINC)
        ax.scatter(dbd.loc[other, "pos"], dbd.loc[other, "dp"], s=10, color=GREY, alpha=0.5, lw=0, label="other substitutions")
        ax.scatter(dbd.loc[~other, "pos"], dbd.loc[~other, "dp"], s=28, color=BLUE, lw=0, label="at zinc ligands C176, H179, C238, C242")
        lab = [m for m in order if m not in ("R248Q", "R273C")]          # one label per hotspot position
        lab = sorted(lab, key=lambda m: int(MUT_RX.match(m).group(2)))  # left to right, so leader lines never cross
        pos = [int(MUT_RX.match(m).group(2)) for m in lab]
        top = dbd["dp"].max(); rngy = top - ylo
        ytxt = top + 0.18 * rngy
        xs = list(pos)                                                  # spread label x so text never overlaps
        for _ in range(50):
            for i in range(1, len(xs)):
                if xs[i] - xs[i - 1] < 13: xs[i] = xs[i - 1] + 13
        shift = max(0, xs[-1] - (a.dbd[1] - 4)) if xs else 0
        xs = [x - shift for x in xs]
        for m, p0, x in zip(lab, pos, xs):
            v = hs[m]; col = BLUE if m in STRUCTURAL else ORANGE
            ax.scatter([p0], [v], s=60, facecolor="none", edgecolor=col, lw=1.8, zorder=5)
            ax.plot([p0, p0, x], [v, ytxt - 0.06 * rngy, ytxt - 0.02 * rngy], color=col, lw=0.8, zorder=4)
            ax.text(x, ytxt, m, ha="center", va="bottom", fontsize=12, color=col, fontweight="bold")
        ax.set_xlim(a.dbd[0] - 2, a.dbd[1] + 2); ax.set_ylim(ylo, ytxt + 0.14 * rngy)
        ax.set_xlabel("Residue (DNA-binding domain)"); ax.set_ylabel("Δ DBD pLDDT vs WT")
        ax.legend(frameon=False, fontsize=12, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, markerscale=1.5)
        ax.set_title(f"All DBD missense variants (n = {len(dbd)})", loc="left", fontsize=15)

    def p_zinc(ax):
        band(ax); rng = np.random.default_rng(0)
        for i, (g, col) in enumerate([(rest["dp"], GREY), (zn["dp"], BLUE)]):
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(g)), g, s=12 if i == 0 else 30, color=col, alpha=0.45 if i == 0 else 0.85, lw=0)
            ax.plot([i - 0.3, i + 0.3], [g.median()] * 2, color="k", lw=2.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"other DBD\n(n = {len(rest)})", f"zinc ligands\n(n = {len(zn)})"])
        ax.set_xlim(-0.6, 1.6); ax.set_ylim(ylo, yhi); ax.set_ylabel("Δ DBD pLDDT vs WT")
        if u: ax.text(0.5, yhi * 0.85, f"p = {u.pvalue:.1e}", ha="center", fontsize=13)
        ax.set_title("Zinc ligands vs the rest", loc="left", fontsize=15)

    def p_hot(ax):
        band(ax)
        cols = [BLUE if x in STRUCTURAL else ORANGE for x in order]
        ax.bar(range(len(order)), [hs[x] for x in order], color=cols, width=0.7)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=12)
        ax.set_ylabel("Δ DBD pLDDT vs WT")
        lo = min(min(hs[x] for x in order) * 1.15, -0.5) if order else -1
        ax.set_ylim(lo, max(0.3, thr * 1.5 if np.isfinite(thr) else 0.3))
        ax.text(0.98, 0.06, "structural", transform=ax.transAxes, ha="right", color=BLUE, fontsize=13, fontweight="bold")
        ax.text(0.98, 0.16, "DNA contact", transform=ax.transAxes, ha="right", color=ORANGE, fontsize=13, fontweight="bold")
        ax.set_title("Cancer hotspots", loc="left", fontsize=15)

    outs = []
    for name, fn, size in [("1_position_scan", p_scan, (14, 5)), ("2_zinc_vs_rest", p_zinc, (5.5, 5)), ("3_hotspots", p_hot, (7, 5))]:
        fig, ax = plt.subplots(figsize=size); fn(ax)
        pth = os.path.join(a.out, f"{name}.{ext}"); fig.savefig(pth); plt.close(fig); outs.append(pth)
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1, 1.5], hspace=0.5, wspace=0.28)
    axa = fig.add_subplot(gs[0, :]); axb = fig.add_subplot(gs[1, 0]); axc = fig.add_subplot(gs[1, 1])
    p_scan(axa); p_zinc(axb); p_hot(axc)
    for ax, L, dx in [(axa, "a", -0.06), (axb, "b", -0.2), (axc, "c", -0.13)]:
        ax.text(dx, 1.08, L, transform=ax.transAxes, fontsize=18, fontweight="bold")
    if np.isfinite(thr):
        fig.text(0.01, 0.0, f"Grey band: WT model-to-model spread (±{thr:.2f}); a change inside it is not distinguishable from noise.",
                 fontsize=12, color="0.35")
    pth = os.path.join(a.out, f"4_slide_dbd.{ext}"); fig.savefig(pth); plt.close(fig); outs.append(pth)
    print("hotspots:", ", ".join(f"{x} {hs[x]:+.2f}" for x in order))
    print("wrote", *outs, sep="\n  ")

if __name__ == "__main__":
    main()
