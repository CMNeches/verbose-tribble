#!/usr/bin/env python

# import packages
import argparse, csv, os
import numpy as np

BLUE, LIGHT, ORANGE, GREY = "#0053D6", "#9EC5F0", "#FF7D45", "0.55"

def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="final/analyses_calibrated")
    ap.add_argument("--f", type=float, default=None)
    ap.add_argument("--fold", type=float, default=None)
    ap.add_argument("--out", default="slides_dn")
    ap.add_argument("--format", default="png", choices=["png", "svg", "pdf"])
    a = ap.parse_args()
    occ = read(os.path.join(a.dir, "dominant_negative_occupancy.tsv"))
    kap = read(os.path.join(a.dir, "dominant_negative_kapp.tsv"))
    fs = sorted({float(r["f"]) for r in occ}); folds = sorted({float(r["mut_kd_fold"]) for r in occ})
    f = a.f if a.f is not None else fs[0]
    f = min(fs, key=lambda x: abs(np.log(x / f)))
    fold = a.fold if a.fold is not None else folds[-1]
    fold = min(folds, key=lambda x: abs(np.log(x / fold)))
    nM = float(occ[0]["tetramer_nM"])
    print(f"using f = {f:g}, mutant DBD Kd x{fold:g}, {nM:g} nM tetramer (available f: {fs}, folds: {folds})")
    os.makedirs(a.out, exist_ok=True)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    ext = a.format

    # ---------------------------------------------------------------- panel 1: assembly
    rand = np.array([1, 4, 6, 4, 1]) / 16; dod = np.array([1, 0, 2, 0, 1]) / 4
    def p_assembly(ax):
        x = np.arange(5)
        ax.bar(x - 0.2, rand, 0.4, color=ORANGE, label="random assembly")
        ax.bar(x + 0.2, dod, 0.4, color=LIGHT, label="dimers of dimers")
        for xi, v in zip(x, rand):
            ax.text(xi - 0.2, v + 0.012, f"{int(round(v*16))}/16", ha="center", fontsize=11, color=ORANGE)
        ax.set_xticks(x); ax.set_xlabel("Mutant chains per tetramer"); ax.set_ylabel("Fraction of tetramers")
        ax.set_ylim(0, 0.62); ax.legend(frameon=False, fontsize=12, loc="upper left")
        ax.set_title("A 1:1 WT/mut cell makes\nfew all-WT tetramers", loc="left", fontsize=15)

    # ---------------------------------------------------------------- panel 2: Kapp vs mutant chains
    def p_kapp(ax):
        cols = {fl: c for fl, c in zip(folds, ["#9EC5F0", "#4F8FE0", BLUE, "#08306B"][-len(folds):])}
        for fl in folds:
            ks, vals = [], []
            for k in range(5):
                v = [float(r["kapp_M"]) for r in kap if float(r["f"]) == f and float(r["mut_kd_fold"]) == fl and int(r["n_mutant_chains"]) == k]
                if v: ks.append(k); vals.append(np.exp(np.mean(np.log(v))))
            ax.semilogy(ks, np.array(vals) * 1e9, "o-", color=cols[fl], lw=2, ms=7, label=f"mutant DBD ×{fl:g} weaker")
        ax.set_xticks(range(5)); ax.set_xlabel("Mutant chains per tetramer"); ax.set_ylabel("Apparent tetramer Kd (nM)")
        ax.legend(frameon=False, fontsize=11, loc="upper left")
        ax.set_title("Each mutant chain\ncosts affinity", loc="left", fontsize=15)

    # ---------------------------------------------------------------- panel 3: occupancy
    gens = ["WT/WT", "WT/null (half dose)", "WT/mut, random assembly", "WT/mut, dimers of dimers"]
    labels = ["WT/WT", "WT/null\n(half dose)", "WT/mut\nrandom", "WT/mut\ndimers of\ndimers"]
    def pick(g, col):
        return next(float(r[col]) for r in occ if float(r["f"]) == f and float(r["mut_kd_fold"]) == fold and r["genotype"] == g)
    y_wt = [pick(g, "occupancy_all_WT_tetramer") for g in gens]
    y_any = [pick(g, "occupancy_any") for g in gens]
    def p_occ(ax):
        x = np.arange(4)
        ax.bar(x, y_any, 0.62, color="white", edgecolor=GREY, lw=1.5, ls="--", label="by any tetramer")
        ax.bar(x, y_wt, 0.62, color=[BLUE, BLUE, ORANGE, LIGHT], label="by all-WT tetramers")
        for xi, v in zip(x, y_wt):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=13, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=12)
        ax.set_ylim(0, 1.05); ax.set_ylabel(f"Response-element occupancy\n({nM:g} nM tetramer)")
        ax.legend(frameon=False, fontsize=11, loc="upper right")
        ax.set_title("Mixed tetramers do worse\nthan losing an allele", loc="left", fontsize=15)

    outs = []
    for name, fn, size in [("1_assembly", p_assembly, (6, 5)), ("2_kapp_ladder", p_kapp, (6, 5)), ("3_occupancy", p_occ, (7, 5.2))]:
        fig, ax = plt.subplots(figsize=size); fn(ax)
        p = os.path.join(a.out, f"{name}.{ext}"); fig.savefig(p); plt.close(fig); outs.append(p)
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw={"width_ratios": [1, 1, 1.15], "wspace": 0.35})
    p_assembly(axs[0]); p_kapp(axs[1]); p_occ(axs[2])
    for ax, L in zip(axs, "abc"):
        ax.text(-0.18, 1.12, L, transform=ax.transAxes, fontsize=18, fontweight="bold")
    p = os.path.join(a.out, f"4_slide_dn.{ext}"); fig.savefig(p); plt.close(fig); outs.append(p)
    print("occupancy by all-WT tetramers:", ", ".join(f"{g} {v:.3f}" for g, v in zip(gens, y_wt)))
    print("wrote", *outs, sep="\n  ")

if __name__ == "__main__":
    main()
