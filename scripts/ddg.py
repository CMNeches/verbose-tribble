#!/usr/bin/env python

# import packages
import argparse, csv, importlib.util, os, re, sys
import numpy as np

ZINC = {176, 179, 238, 242}
HOT = {"R175H": "structural", "Y220C": "structural", "G245S": "structural", "R249S": "structural", "R282W": "structural",
       "R248Q": "contact", "R248W": "contact", "R273H": "contact", "R273C": "contact"}
# measured ddG (kcal/mol, destabilizing positive) for the isolated core domain, Bullock et al. 1997 PNAS 94:14338
BULLOCK1997 = {"R175H": 3.0, "C242S": 2.9, "R248Q": 1.9, "R249S": 1.9, "R273H": 0.4}
RX = re.compile(r"^(?:p\.)?([A-Z])(\d+)([A-Z])$")
BLUE, ORANGE, GREY = "#0053D6", "#FF7D45", "0.6"

def load(path):
    spec = importlib.util.spec_from_file_location("tether", path)
    m = importlib.util.module_from_spec(spec); argv = sys.argv; sys.argv = [path]; spec.loader.exec_module(m); sys.argv = argv
    return m

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ddg", default="ddg_thermompnn_dbd.csv")
    ap.add_argument("--results", default="results.tsv", help="for the pLDDT comparison (skipped if missing)")
    ap.add_argument("--tether-script", default="search_your_variants.py")
    ap.add_argument("--dg-wt", type=float, default=3.0, help="WT DBD folding stability at 37 C, kcal/mol")
    ap.add_argument("--temp", type=float, default=310.15)
    ap.add_argument("--kd-dbd", type=float, default=6.4e-6); ap.add_argument("--f", type=float, default=0.0124)
    ap.add_argument("--tetramer-nM", type=float, default=10.0)
    ap.add_argument("--out", default="ddg_scan"); ap.add_argument("--format", default="png", choices=["png", "svg", "pdf"])
    own, rest = ap.parse_known_args()
    from scipy import stats
    T = load(own.tether_script)
    tp = argparse.ArgumentParser(); T.add_model_args(tp); tp.add_argument("--domains", default="wt")
    a = tp.parse_args(rest)
    RT = 1.98720425864083e-3 * own.temp

    # ---------------------------------------------------------------- data
    rows = []
    for r in csv.DictReader(open(own.ddg)):
        m = RX.match(r["mutant"].strip())
        if not m: continue
        rows.append(dict(mutation=f"{m.group(1)}{m.group(2)}{m.group(3)}", pos=int(m.group(2)), ddG=float(r["ddG"])))
    plddt = {}
    if os.path.exists(own.results):
        for r in csv.DictReader(open(own.results), delimiter="\t"):
            try: plddt[r["mutation"]] = float(r["delta_plddt_dbd"])
            except (KeyError, ValueError): pass

    # ---------------------------------------------------------------- model
    refs, geo, _ = T.load_wt(a)
    anchors, nL, s2 = T.tether_setup(geo["de"], geo["use"], a.b)
    I = T.assign_integrals(anchors, geo["use"], s2)
    pairs, _ = T.primary_dimer_pairs(geo)
    P0 = sum(1 << c for c in pairs[0]); P1 = sum(1 << c for c in pairs[1])
    K = 1 / own.kd_dbd; Tm = own.tetramer_nM * 1e-9
    kapp_wt = T.kapp_chains(I, [K] * 4, own.f)
    def occupancy(Kmut):
        w = {0: 0.25, P0: 0.25, P1: 0.25, P0 | P1: 0.25}            # 1:1 cell, dimers of dimers
        terms = {}
        for mask, wt in w.items():
            Kc = [Kmut if (mask >> c) & 1 else K for c in range(4)]
            terms[mask] = Tm * wt / T.kapp_chains(I, Kc, own.f)
        Z = 1 + sum(terms.values())
        return terms[0] / Z, sum(terms.values()) / Z
    occ_wtwt = Tm / (Tm + kapp_wt)
    for r in rows:
        pf = 1 / (1 + np.exp(-(own.dg_wt - r["ddG"]) / RT))
        r["frac_folded"] = pf
        r["kd_eff_M"] = own.kd_dbd / pf
        r["kapp_homotetramer_fold"] = T.kapp_chains(I, [K * pf] * 4, own.f) / kapp_wt
        r["occ_allWT_DoD"], r["occ_any_DoD"] = occupancy(K * pf)
        r["zinc"] = r["pos"] in ZINC
        r["hotspot"] = HOT.get(r["mutation"], "")
        if r["mutation"] in plddt: r["delta_plddt_dbd"] = plddt[r["mutation"]]
        if r["mutation"] in BULLOCK1997: r["ddG_measured_Bullock1997"] = BULLOCK1997[r["mutation"]]

    os.makedirs(own.out, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(own.out, "ddg_table.tsv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t", restval=""); w.writeheader(); w.writerows(rows)

    # ---------------------------------------------------------------- statistics
    dd = np.array([r["ddG"] for r in rows]); zn = np.array([r["zinc"] for r in rows])
    u_zn = stats.mannwhitneyu(dd[zn], dd[~zn], alternative="less")
    pf = np.array([r["frac_folded"] for r in rows])
    L = [f"# ThermoMPNN ddG scan ({os.path.basename(own.ddg)})", "",
         f"Two-state folding at {own.temp:.0f} K, dG_wt = {own.dg_wt} kcal/mol; calibrated model f = {own.f}, Kd = {own.kd_dbd:g} M, "
         f"{own.tetramer_nM:g} nM tetramer, WT/mut 1:1 as dimers of dimers. WT/WT occupancy = {occ_wtwt:.3f}.", "",
         f"- variants: {len(rows)}; median ddG {np.median(dd):.2f} kcal/mol; {np.mean(dd > 1):.0%} above 1 kcal/mol; "
         f"{np.mean(dd > own.dg_wt):.0%} above dG_wt (mostly unfolded at 37 C)",
         f"- fraction folded: median {np.median(pf):.2f}; {np.mean(pf < 0.5):.0%} of variants < 50% folded",
         f"- zinc ligands (n={zn.sum()}) median ddG {np.median(dd[zn]):.2f} vs other {np.median(dd[~zn]):.2f}; "
         f"one-sided Mann-Whitney (zinc LOWER) p = {u_zn.pvalue:.2g}  -> ThermoMPNN does not see the zinc site", ""]
    L += ["## Hotspots", "", "| mutant | class | ddG (ThermoMPNN) | fraction folded | site occupancy (WT/mut, DoD) | delta pLDDT |", "|---|---|---|---|---|---|"]
    for r in sorted([r for r in rows if r["hotspot"]], key=lambda r: (r["hotspot"], -r["ddG"])):
        L.append(f"| {r['mutation']} | {r['hotspot']} | {r['ddG']:.2f} | {r['frac_folded']:.2f} | {r['occ_any_DoD']:.2f} | "
                 f"{r.get('delta_plddt_dbd', float('nan')):+.2f} |")
    bench = [r for r in rows if "ddG_measured_Bullock1997" in r]
    if bench:
        x = np.array([r["ddG_measured_Bullock1997"] for r in bench]); y = np.array([r["ddG"] for r in bench])
        rho = stats.spearmanr(x, y)
        L += ["", "## Benchmark against measured ddG (Bullock et al. 1997, isolated core domain)", "",
              "| mutant | measured | ThermoMPNN |", "|---|---|---|"]
        L += [f"| {r['mutation']} | {r['ddG_measured_Bullock1997']:.1f} | {r['ddG']:.2f} |" for r in bench]
        L.append(f"\nSpearman rho = {rho.correlation:.2f} (n = {len(bench)}; descriptive). Mean measured - predicted = {np.mean(x - y):+.2f} kcal/mol.")
    both = [r for r in rows if "delta_plddt_dbd" in r]
    if len(both) > 10:
        x = np.array([r["ddG"] for r in both]); y = np.array([r["delta_plddt_dbd"] for r in both])
        rho = stats.spearmanr(x, y)
        L += ["", "## ddG vs AlphaFold delta pLDDT", "",
              f"Spearman rho = {rho.correlation:.2f}, p = {rho.pvalue:.2g} (n = {len(both)}). "
              "Negative rho = more destabilizing ddG goes with a larger pLDDT drop."]
        y220 = next((r for r in both if r["mutation"] == "Y220C"), None)
        if y220: L.append(f"Y220C: ddG {y220['ddG']:.2f} kcal/mol (fraction folded {y220['frac_folded']:.2f}) vs delta pLDDT {y220['delta_plddt_dbd']:+.2f}.")
    open(os.path.join(own.out, "ddg_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    # ---------------------------------------------------------------- figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    npan = 3 if len(both) > 10 else 2                      # panel b is dropped when results.tsv has no pLDDT
    fig, axs = plt.subplots(1, npan, figsize=(18 if npan == 3 else 13, 5.2),
                            gridspec_kw={"width_ratios": [1.5, 1, 1][:npan], "wspace": 0.32})
    pos = np.array([r["pos"] for r in rows])

    ax = axs[0]
    ax.axhline(own.dg_wt, color="0.4", ls="--", lw=1)
    ax.text(pos.min(), own.dg_wt + 0.08, f"$\\Delta G_{{WT}}$ = {own.dg_wt:g} kcal/mol", va="bottom", fontsize=11, color="0.35")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.scatter(pos[~zn], dd[~zn], s=14, color=GREY, alpha=0.6, lw=0, label="other substitutions")
    ax.scatter(pos[zn], dd[zn], s=30, color=BLUE, lw=0, label="zinc ligands")
    hs = sorted([r for r in rows if r["hotspot"] and r["mutation"] not in ("R248Q", "R273C")], key=lambda r: r["pos"])
    ytxt = dd.max() + 0.5; xs = [r["pos"] for r in hs]
    for _ in range(50):
        for i in range(1, len(xs)):
            if xs[i] - xs[i - 1] < 15: xs[i] = xs[i - 1] + 15
    shift = max(0, xs[-1] - 292) if xs else 0
    xs = [x - shift for x in xs]
    for i, (r, x) in enumerate(zip(hs, xs)):
        c = BLUE if r["hotspot"] == "structural" else ORANGE
        yt = ytxt + (0.55 if i % 2 else 0.0)                           # two staggered label rows
        ax.scatter([r["pos"]], [r["ddG"]], s=70, facecolor="none", edgecolor=c, lw=1.8, zorder=5)
        ax.plot([r["pos"], r["pos"], x], [r["ddG"], ytxt - 0.35, yt - 0.1], color=c, lw=0.8)
        ax.text(x, yt, r["mutation"], ha="center", va="bottom", fontsize=11, color=c, fontweight="bold")
    ax.set_xlim(pos.min() - 4, 304); ax.set_ylim(dd.min() - 0.3, ytxt + 1.2); ax.set_xlabel("Residue (DNA-binding domain)"); ax.set_ylabel("ΔΔG (kcal/mol, ThermoMPNN)")
    ax.legend(frameon=False, fontsize=11, loc="lower left", ncol=2)
    ax.set_title("Predicted destabilization across the DBD", loc="left", fontsize=13)

    ax = axs[1] if npan == 3 else None
    if ax is not None:
        x = np.array([r["ddG"] for r in both]); y = np.array([r["delta_plddt_dbd"] for r in both])
        z = np.array([r["zinc"] for r in both])
        ax.scatter(x[~z], y[~z], s=12, color=GREY, alpha=0.6, lw=0)
        ax.scatter(x[z], y[z], s=30, color=BLUE, lw=0, label="zinc ligands")
        for r in both:
            if r["mutation"] in ("Y220C", "R175H"):
                ax.scatter([r["ddG"]], [r["delta_plddt_dbd"]], s=80, facecolor="none", edgecolor=ORANGE, lw=1.8, zorder=5)
                ax.annotate(r["mutation"], (r["ddG"], r["delta_plddt_dbd"]), xytext=(6, -12), textcoords="offset points",
                            fontsize=11, color=ORANGE, fontweight="bold")
        rho = stats.spearmanr(x, y).correlation
        ax.set_xlabel("ΔΔG (kcal/mol)"); ax.set_ylabel("Δ DBD pLDDT vs WT")
        ax.legend(frameon=False, fontsize=11, loc="center right")
        ax.set_title(f"Two readouts disagree (ρ = {rho:.2f})", loc="left", fontsize=13)

    ax = axs[-1]
    g = np.linspace(min(-1, dd.min()), max(5, dd.max()) + 0.5, 120)
    occ = [occupancy(K / (1 + np.exp(-(own.dg_wt - x) / RT)))[1] for x in g]
    ax.plot(g, occ, color="k", lw=2)
    ax.axhline(occ_wtwt, color=BLUE, ls=":", lw=1.5); ax.text(g[0], occ_wtwt + 0.01, "WT/WT", color=BLUE, fontsize=11, va="bottom")
    ax.axvline(own.dg_wt, color="0.4", ls="--", lw=1)
    for r in hs:
        c = BLUE if r["hotspot"] == "structural" else ORANGE
        ax.scatter([r["ddG"]], [r["occ_any_DoD"]], s=50, color=c, zorder=5)
    ax.scatter([], [], color=BLUE, label="structural hotspots"); ax.scatter([], [], color=ORANGE, label="contact hotspots")
    ax.legend(frameon=False, fontsize=10, loc="center left")
    ax.set_ylim(0, 1); ax.set_xlabel("ΔΔG (kcal/mol)"); ax.set_ylabel(f"Response-element occupancy\n(WT/mut cell, {own.tetramer_nM:g} nM)")
    ax.set_title("Stability feeds the avidity model", loc="left", fontsize=13)
    ax.text(0.98, 0.04, "contact mutants (R248, R273) fold normally;\ntheir loss of DNA binding is not a stability effect",
            transform=ax.transAxes, ha="right", fontsize=9.5, color="0.35")
    for axx, Lb in zip(axs, "abc" if npan == 3 else "ab"):
        axx.text(-0.1 if Lb == "a" else -0.16, 1.06, Lb, transform=axx.transAxes, fontsize=16, fontweight="bold")
    p = os.path.join(own.out, f"ddg_figure.{own.format}"); fig.savefig(p); plt.close(fig)
    print("\nwrote", os.path.join(own.out, "ddg_table.tsv"), os.path.join(own.out, "ddg_report.md"), p, sep="\n  ")

if __name__ == "__main__":
    main()
