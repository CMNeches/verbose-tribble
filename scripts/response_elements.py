#!/usr/bin/env python

# import packages
import argparse, csv, importlib.util, json, os, sys
import numpy as np

FUNC_COL = {"growth arrest": "#0053D6", "DNA repair": "#65CBF3", "negative regulation": "#888888",
            "anti-angiogenesis": "#B07AA1", "apoptosis": "#FF7D45"}

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); argv = sys.argv; sys.argv = [path]
    spec.loader.exec_module(m); sys.argv = argv
    return m

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tether-script", default="search_your_variants.py")
    ap.add_argument("--kd-scan-script", default="kd_scan.py")
    ap.add_argument("--calibration", default="kd_scan/calibration.json")
    ap.add_argument("--manifest", default="manifest.tsv"); ap.add_argument("--refs", default="refs")
    ap.add_argument("--b", type=float, default=0.8)
    ap.add_argument("--conc-nM", type=float, default=10.0, help="tetramer concentration for occupancy")
    ap.add_argument("--out", default="re_scan"); ap.add_argument("--format", default="png", choices=["png", "svg", "pdf"])
    a = ap.parse_args()

    K = load(a.kd_scan_script, "kd_scan"); T = K.load_tether(a.tether_script)
    cal = json.load(open(a.calibration))
    rec = cal["recommended"]; f, kon = float(rec["f"]), float(rec["kon"])
    fit = next(x for x in cal["fits"] if abs(float(x["f"]) - f) < 1e-12)
    KDT = float(fit["K_DT_M"])
    print(f"calibration: f = {f:.4g}, per-DBD kon = {kon:.3g} /M/s, K_D-T = {KDT:.3g} M (set on {fit['ref_RE']})")
    M = K.Model(T, a)

    rows = []
    for re_name, (kd_dimer_nM, err, func) in K.WEINBERG2005.items():
        kapp = (kd_dimer_nM * 1e-9) ** 2 / KDT
        kd = K.solve_log(lambda x: M.kapp(x, f), kapp, 1e-9, 1e-1)
        tau = M.tau_unit_kon(kd, f) / kon if np.isfinite(kd) else np.nan
        c = a.conc_nM * 1e-9
        rows.append(dict(RE=re_name, function=func, KD_dimer_nM=kd_dimer_nM, Kapp_M=kapp, per_DBD_Kd_M=kd,
                         dwell_s=tau, occupancy=c / (c + kapp)))
    inv = {v: k for k, v in K.MATCH.items()}
    for r in rows:
        s = K.SUWITA2023.get(inv.get(r["RE"], ""), None)
        if s:
            r["suwita_name"] = inv[r["RE"]]
            r["measured_dwell_fast_s"] = 1 / s["koff"][0]
            if len(s["koff"]) > 1: r["measured_dwell_slow_s"] = 1 / s["koff"][1]
            r["role"] = "calibration" if r["RE"] == K.MATCH.get(fit["ref_RE"], fit["ref_RE"]) else "prediction"
    rows.sort(key=lambda r: r["Kapp_M"])

    os.makedirs(a.out, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.out, "re_table.tsv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t", restval=""); w.writeheader(); w.writerows(rows)

    kd_all = np.array([r["per_DBD_Kd_M"] for r in rows]); ka_all = np.array([r["Kapp_M"] for r in rows])
    tau_all = np.array([r["dwell_s"] for r in rows])
    slope = np.polyfit(np.log10(kd_all), np.log10(ka_all), 1)[0]
    lines = ["# Response-element scan", "",
             f"Calibration: f = {f:.4g}, per-DBD k_on = {kon:.3g} M^-1 s^-1, K_D-T = {KDT:.3g} M; k_on set on {fit['ref_RE']} only.", "",
             f"- per-DBD Kd range: {kd_all.min()*1e6:.2f}-{kd_all.max()*1e6:.1f} uM ({kd_all.max()/kd_all.min():.0f}-fold)",
             f"- tetramer Kapp range: {ka_all.min()*1e9:.2f}-{ka_all.max()*1e9:.0f} nM ({ka_all.max()/ka_all.min():.0f}-fold)",
             f"- log-log slope of Kapp vs per-DBD Kd: {slope:.2f} (avidity amplification exponent)",
             f"- predicted dwell range: {np.nanmin(tau_all):.2g}-{np.nanmax(tau_all):.2g} s",
             f"- occupancy at {a.conc_nM:g} nM: {min(r['occupancy'] for r in rows):.2f}-{max(r['occupancy'] for r in rows):.2f}", "",
             "## Dwell-time test against Suwita 2023 (fast population, 1/k_off1)", "",
             "| RE (Weinberg / Suwita) | role | predicted dwell (s) | measured fast (s) | measured slow (s) | predicted / measured |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        if "role" in r:
            lines.append(f"| {r['RE']} / {r['suwita_name']} | {r['role']} | {r['dwell_s']:.2f} | {r['measured_dwell_fast_s']:.2f} | "
                         f"{r.get('measured_dwell_slow_s', float('nan')):.1f} | {r['dwell_s']/r['measured_dwell_fast_s']:.2f} |")
    lines += ["", "Caveats: Weinberg 2005 used the p53 core-tetramerization construct at I = 225 mM; Suwita 2023 used full-length "
              "p53 at 50 mM KCl. Compare rank order and order of magnitude, not exact values.", "",
              "| RE | function | per-dimer K_D (nM) | Kapp (nM) | per-DBD Kd (uM) | dwell (s) | occupancy |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['RE']} | {r['function']} | {r['KD_dimer_nM']:g} | {r['Kapp_M']*1e9:.3g} | {r['per_DBD_Kd_M']*1e6:.2f} | "
                     f"{r['dwell_s']:.3g} | {r['occupancy']:.2f} |")
    open(os.path.join(a.out, "re_report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:16]))

    # ---------------------------------------------------------------- figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.25], "wspace": 0.38})
    col = [FUNC_COL[r["function"]] for r in rows]

    ax = axs[0]
    ax.scatter(kd_all * 1e6, ka_all * 1e9, c=col, s=45, zorder=3, edgecolor="white", lw=0.5)
    xx = np.logspace(np.log10(kd_all.min()), np.log10(kd_all.max()), 50)
    ax.plot(xx * 1e6, 10 ** np.polyval(np.polyfit(np.log10(kd_all), np.log10(ka_all), 1), np.log10(xx)) * 1e9, color="0.5", lw=1, zorder=1)
    for r in rows:
        if r["RE"] in ("p21 5'", "GADD45", "PUMA BS2", "PUMA BS1", "Bax", "P2XM"):
            off = {"GADD45": (-6, 4), "PUMA BS2": (6, -10), "p21 5'": (6, -4), "PUMA BS1": (-6, 4), "P2XM": (6, -6)}.get(r["RE"], (6, -4))
            ax.annotate(r["RE"], (r["per_DBD_Kd_M"] * 1e6, r["Kapp_M"] * 1e9), xytext=off, textcoords="offset points",
                        fontsize=10, ha="right" if off[0] < 0 else "left")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Per-DBD $K_d$ (µM)"); ax.set_ylabel("Tetramer $K_{app}$ (nM)")
    ax.set_title(f"{kd_all.max()/kd_all.min():.0f}-fold in $K_d$ → {ka_all.max()/ka_all.min():,.0f}-fold in $K_{{app}}$", loc="left", fontsize=13)

    ax = axs[1]
    m = [r for r in rows if "role" in r]
    for i, r in enumerate(m):
        ax.scatter([i - 0.12], [r["dwell_s"]], marker="o", s=80, color="#0053D6", zorder=3, label="model" if i == 0 else None)
        ax.scatter([i + 0.12], [r["measured_dwell_fast_s"]], marker="D", s=60, color="#FF7D45", zorder=3, label="measured (fast)" if i == 0 else None)
        if "measured_dwell_slow_s" in r:
            ax.scatter([i + 0.12], [r["measured_dwell_slow_s"]], marker="D", s=60, facecolor="none", edgecolor="#FF7D45", lw=1.5,
                       zorder=3, label="measured (slow)" if i == 0 else None)
    ax.set_xticks(range(len(m))); ax.set_xticklabels([f"{r['suwita_name']}\n({r['role']})" for r in m], fontsize=11)
    ax.set_yscale("log"); ax.set_ylabel("Dwell on DNA (s)"); ax.set_xlim(-0.6, len(m) - 0.4)
    ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, handletextpad=0.2, columnspacing=0.8)
    ax.set_title("Dwell: model vs single-molecule data", loc="left", fontsize=13)

    ax = axs[2]
    order = sorted(rows, key=lambda r: -r["occupancy"])
    ax.barh(range(len(order)), [r["occupancy"] for r in order], color=[FUNC_COL[r["function"]] for r in order])
    ax.set_yticks(range(len(order))); ax.set_yticklabels([r["RE"] for r in order], fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel(f"Occupancy at {a.conc_nM:g} nM tetramer")
    ax.legend(handles=[Patch(color=c, label=k) for k, c in FUNC_COL.items()], frameon=False, fontsize=10, loc="lower right")
    ax.set_title("Occupancy by response element", loc="left", fontsize=13)
    for axx, L in zip(axs, "abc"):
        axx.text(-0.16, 1.06, L, transform=axx.transAxes, fontsize=16, fontweight="bold")
    p = os.path.join(a.out, f"re_figure.{a.format}"); fig.savefig(p); plt.close(fig)
    print("\nwrote", os.path.join(a.out, "re_table.tsv"), os.path.join(a.out, "re_report.md"), p, sep="\n  ")

if __name__ == "__main__":
    main()
