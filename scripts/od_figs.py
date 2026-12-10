#!/usr/bin/env python

# import packages
import argparse, csv, os, re
import numpy as np
import pandas as pd
from scipy import stats

OD = (325, 356); REGION = (300, 393)
KNOWN = ["R337H", "R337C", "L344P", "L330H", "G334V", "R342P", "L344R", "A347D"]
MUT_RX = re.compile(r"^([A-Z])(\d+)([A-Z])$")
BLUE, LIGHT, ORANGE, GREY = "#0053D6", "#9EC5F0", "#FF7D45", "0.6"

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results.tsv"); ap.add_argument("--noise", default="noise_floor.tsv")
    ap.add_argument("--dn-dir", default="final/analyses_calibrated")
    ap.add_argument("--out", default="slides_od"); ap.add_argument("--format", default="png", choices=["png", "svg", "pdf"])
    a = ap.parse_args()
    d = pd.read_csv(a.results, sep="\t", low_memory=False)
    if "status" in d: d = d[d["status"] == "ok"]
    d = d[d["kind"] == "missense"].copy()
    p = d["mutation"].astype(str).str.extract(MUT_RX); d["pos"] = pd.to_numeric(p[1], errors="coerce")
    d["dp"] = pd.to_numeric(d["delta_plddt_od"], errors="coerce"); d = d.dropna(subset=["dp", "pos"])
    thr = np.nan
    if os.path.exists(a.noise):
        nf = pd.read_csv(a.noise, sep="\t").set_index("column")
        if "plddt_od" in nf.index: thr = float(nf.loc["plddt_od", "max_abs_delta"])
    in_od = d["pos"].between(*OD)
    g_od, g_rest = d.loc[in_od, "dp"], d.loc[~in_od, "dp"]
    u = stats.mannwhitneyu(g_od, g_rest, alternative="less")
    n_below = int((g_od < -thr).sum()) if np.isfinite(thr) else 0
    hs = d.groupby("mutation")["dp"].mean()
    print(f"OD mutants (n={len(g_od)}) median {g_od.median():+.2f} vs elsewhere (n={len(g_rest)}) {g_rest.median():+.2f}; "
          f"Mann-Whitney one-sided p = {u.pvalue:.2g}; {n_below} of {len(g_od)} OD mutants below the WT spread ({thr:.2f})")
    for m in KNOWN:
        if m in hs.index: print(f"  {m}: {hs[m]:+.2f}")

    occ = list(csv.DictReader(open(os.path.join(a.dn_dir, "dominant_negative_occupancy.tsv")), delimiter="\t"))
    f = min(float(r["f"]) for r in occ); fold = max(float(r["mut_kd_fold"]) for r in occ)
    pick = lambda g: next(float(r["occupancy_all_WT_tetramer"]) for r in occ
                          if float(r["f"]) == f and float(r["mut_kd_fold"]) == fold and r["genotype"] == g)
    bars = [("WT/WT", pick("WT/WT"), BLUE),
            ("WT/OD-dead\n(can't co-assemble\n= WT/null)", pick("WT/null (half dose)"), LIGHT),
            ("WT/DBD-dead\ndimers of dimers", pick("WT/mut, dimers of dimers"), "#F6B08E"),
            ("WT/DBD-dead\nrandom", pick("WT/mut, random assembly"), ORANGE)]
    print("occupancy by all-WT tetramers:", ", ".join(f"{l.split(chr(10))[0]} {v:.2f}" for l, v, _ in bars))

    os.makedirs(a.out, exist_ok=True)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    reg = d[d["pos"].between(*REGION)]
    ylo = min(reg["dp"].min(), -3) * 1.1; yhi = max(reg["dp"].max(), 3) * 1.25

    def band(ax):
        if np.isfinite(thr): ax.axhspan(-thr, thr, color="0.88", lw=0, zorder=0)
        ax.axhline(0, color="0.5", lw=0.8, zorder=0)

    def p_scan(ax):
        ax.axvspan(OD[0] - 0.5, OD[1] + 0.5, color="#EEF3FC", lw=0, zorder=0); band(ax)
        o = reg["pos"].between(*OD)
        ax.scatter(reg.loc[~o, "pos"], reg.loc[~o, "dp"], s=12, color=GREY, alpha=0.6, lw=0)
        ax.scatter(reg.loc[o, "pos"], reg.loc[o, "dp"], s=18, color=BLUE, alpha=0.85, lw=0)
        lab = sorted([m for m in KNOWN if m in set(reg["mutation"]) and m not in ("R337C", "L344R")],
                     key=lambda m: int(MUT_RX.match(m).group(2)))
        rngy = yhi - ylo; ytxt = ylo - 0.12 * rngy                      # label row under the data
        xs = [int(MUT_RX.match(m).group(2)) for m in lab]
        for _ in range(50):
            for i in range(1, len(xs)):
                if xs[i] - xs[i - 1] < 7: xs[i] = xs[i - 1] + 7
        for m, x in zip(lab, xs):
            v = hs[m]; x0 = int(MUT_RX.match(m).group(2))
            ax.scatter([x0], [v], s=70, facecolor="none", edgecolor=ORANGE, lw=1.8, zorder=5)
            ax.plot([x0, x0, x], [v, ytxt + 0.08 * rngy, ytxt + 0.03 * rngy], color=ORANGE, lw=0.8, zorder=4)
            ax.text(x, ytxt, m, ha="center", va="top", fontsize=12, color=ORANGE, fontweight="bold")
        ax.text(np.mean(OD), yhi * 0.92, "tetramerization domain", ha="center", va="top", fontsize=12, color=BLUE)
        ax.set_xlim(*REGION); ax.set_ylim(ylo - 0.2 * (yhi - ylo), yhi)
        ax.set_xlabel("Residue"); ax.set_ylabel("Δ OD pLDDT vs WT\n(monomer models)")
        ax.set_title("Every missense variant near the tetramerization domain (monomer models)", loc="left", fontsize=15)

    def p_null(ax):
        band(ax); rng = np.random.default_rng(0)
        for i, (g, col, s) in enumerate([(g_rest, GREY, 5), (g_od, BLUE, 18)]):
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(g)), g, s=s, color=col, alpha=0.4 if i == 0 else 0.8, lw=0)
            ax.plot([i - 0.3, i + 0.3], [g.median()] * 2, color="k", lw=2.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"elsewhere\n(n = {len(g_rest)})", f"in OD\n(n = {len(g_od)})"])
        ax.set_xlim(-0.6, 1.6); ax.set_ylabel("Δ OD pLDDT vs WT")
        ax.set_title(f"p = {u.pvalue:.1e}", loc="left", fontsize=15)

    def p_dom(ax):
        x = np.arange(len(bars))
        ax.bar(x, [v for _, v, _ in bars], 0.65, color=[c for _, _, c in bars])
        for xi, (_, v, _) in zip(x, bars):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=13, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([l for l, _, _ in bars], fontsize=11)
        ax.set_ylim(0, 1); ax.set_ylabel("Occupancy by all-WT tetramers")
        ax.set_title("Where the mutation sits decides dominance", loc="left", fontsize=15)

    outs = []
    for name, fn, size in [("1_od_scan", p_scan, (12, 5)), ("2_od_vs_rest", p_null, (5, 5)), ("3_dominance", p_dom, (8, 5.5))]:
        fig, ax = plt.subplots(figsize=size); fn(ax)
        pth = os.path.join(a.out, f"{name}.{a.format}"); fig.savefig(pth); plt.close(fig); outs.append(pth)
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], width_ratios=[1, 2.2], hspace=0.5, wspace=0.25)
    axa = fig.add_subplot(gs[0, :]); axb = fig.add_subplot(gs[1, 0]); axc = fig.add_subplot(gs[1, 1])
    p_scan(axa); p_null(axb); p_dom(axc)
    for ax, L, dx in [(axa, "a", -0.06), (axb, "b", -0.3), (axc, "c", -0.1)]:
        ax.text(dx, 1.08, L, transform=ax.transAxes, fontsize=18, fontweight="bold")
    if np.isfinite(thr):
        fig.text(0.01, 0.0, f"Grey band: WT model-to-model spread of OD pLDDT (±{thr:.1f}). "
                 f"(c) calibrated tether model, 10 nM tetramer, dead DBD = 10⁴-fold weaker.", fontsize=12, color="0.35")
    pth = os.path.join(a.out, f"4_slide_od.{a.format}"); fig.savefig(pth); plt.close(fig); outs.append(pth)
    print("wrote", *outs, sep="\n  ")

if __name__ == "__main__":
    main()
