#!/usr/bin/env python3

# import packages
import argparse, collections, copy, csv, glob, gzip, itertools, json, math, os, re, sys, time, warnings
import numpy as np

L_RES = 0.38                       # nm per residue
NM3_TO_M = 1e24 / 6.02214076e23    # 1 nm^-3 in mol/L
KT = 1.380649e-23 * 298.15
ETA = 0.890e-3                     # Pa s, water 25 C
WT_LEN = 393
OD_START, OD_END = 325, 356        # tetramerization domain (1C26 numbering)
BP_NM = 0.34                       # rise per bp
BP_PER_TURN = 10.5
PAD = 460                          # pLDDT arrays padded to this length in the npz
AA3 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
       "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}
DATE_RX = re.compile(r"_(\d{8})_(\d{6})$")

# =================================================================================== structure I/O
def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)

def read_atoms(path, names=("CA",)):
    """{chain: {resnum: (xyz_nm, bfactor, resname3)}} for atoms named in `names` (first model). One atom per residue."""
    names = set(names)
    out = collections.defaultdict(dict)
    if path.endswith((".pdb", ".pdb.gz")):
        with _open(path) as fh:
            for line in fh:
                if line.startswith("ENDMDL"):
                    break
                if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() in names:
                    xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]) / 10
                    out[line[21]][int(line[22:26])] = (xyz, float(line[60:66]), line[17:20])
        return out
    with _open(path) as fh:
        lines = fh.read().splitlines()
    cols, i = [], 0
    while i < len(lines) and not lines[i].startswith("_atom_site."):
        i += 1
    while i < len(lines) and lines[i].startswith("_atom_site."):
        cols.append(lines[i].split(".", 1)[1].strip()); i += 1
    C = {c: k for k, c in enumerate(cols)}
    pick = lambda a, b: a if a in C else b
    chain_col, seq_col = pick("auth_asym_id", "label_asym_id"), pick("auth_seq_id", "label_seq_id")
    atom_col, comp_col = pick("auth_atom_id", "label_atom_id"), pick("auth_comp_id", "label_comp_id")
    model_col = C.get("pdbx_PDB_model_num"); first_model = None
    while i < len(lines) and (lines[i].startswith("ATOM") or lines[i].startswith("HETATM")):
        r = lines[i].split(); i += 1
        if model_col is not None:
            first_model = first_model or r[model_col]
            if r[model_col] != first_model:
                break
        if r[C[atom_col]].strip('"') not in names:
            continue
        xyz = np.array([float(r[C["Cartn_x"]]), float(r[C["Cartn_y"]]), float(r[C["Cartn_z"]])]) / 10
        b = float(r[C["B_iso_or_equiv"]]) if "B_iso_or_equiv" in C else np.nan
        out[r[C[chain_col]]][int(r[C[seq_col]])] = (xyz, b, r[C[comp_col]])
    return out

def read_ca(path):
    return read_atoms(path, ("CA",))

def find_model(d):
    """The model file inside an AF3 output folder: the top-ranked <name>_model.cif at the top level first
    (what AF3 writes for its best sample), then seed-0_sample-0/model.cif, then server-style names."""
    if not d or not os.path.isdir(d):
        return ""
    top = sorted(f for f in glob.glob(os.path.join(d, "*_model.cif")))
    if top:
        return top[0]
    p = os.path.join(d, "seed-0_sample-0", "model.cif")
    if os.path.exists(p):
        return p
    for pat in ("*_model_0.cif", "*model.cif", "*.cif"):
        g = sorted(glob.glob(os.path.join(d, pat)))
        if g:
            return g[0]
    return ""

def summary_for(model):
    d, b = os.path.split(model)
    if b == "model.cif":
        c = os.path.join(d, "summary_confidences.json")
    else:
        m = re.match(r"(.*)_model_(\d+)\.cif$", b)
        m2 = re.match(r"(.*)_model\.cif$", b)
        c = (os.path.join(d, f"{m.group(1)}_summary_confidences_{m.group(2)}.json") if m else
             os.path.join(d, f"{m2.group(1)}_summary_confidences.json") if m2 else "")
    return c if c and os.path.exists(c) else ""

def af3_summary(model):
    c = summary_for(model)
    if not c:
        return {}
    try:
        j = json.load(open(c))
    except Exception:
        return {}
    out = {k: j.get(k) for k in ("iptm", "ptm", "ranking_score", "fraction_disordered", "has_clash")}
    cp = j.get("chain_pair_iptm")
    if cp:
        a = np.array([[np.nan if v is None else v for v in row] for row in cp], dtype=float)
        if a.ndim == 2 and a.shape[0] > 1:
            out["min_chain_pair_iptm"] = float(np.nanmin(a[~np.eye(len(a), dtype=bool)]))
    return {k: float(v) for k, v in out.items() if isinstance(v, (int, float, bool))}

def kabsch_rmsd(P, Q):
    P = P - P.mean(0); Q = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    S[-1] *= d
    return float(np.sqrt(max((P ** 2).sum() + (Q ** 2).sum() - 2 * S.sum(), 0) / len(P)))

# =================================================================================== references and geometry
def random_rotations(n, rng):
    q = rng.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)], -1),
        np.stack([2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
        np.stack([2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)], -1)], 1)

class Refs:
    def __init__(self, refdir):
        kmd_path = os.path.join(refdir, "3KMD-assembly1.cif")
        kmd = {c: v for c, v in read_ca(kmd_path).items() if len(v) > 100}
        c26 = {c: v for c, v in read_ca(os.path.join(refdir, "1C26-assembly1.cif")).items() if len(v) >= 30}
        assert len(kmd) == 4 and len(c26) == 4, "reference structures should each hold 4 protein chains"
        self.kmd = {c: {r: v[0] for r, v in kmd[c].items()} for c in sorted(kmd)}
        self.dna_p = np.array([v[0] for ch in read_atoms(kmd_path, ("P",)).values() for v in ch.values()])
        self._set_hub(np.array([[c26[c][r][0] for r in range(OD_START, OD_END + 1)] for c in sorted(c26)]))
        self.rots = random_rotations(4000, np.random.default_rng(3))
        self.anchor_override = None

    def _set_hub(self, od):
        self.OD = od - od.reshape(-1, 3).mean(0)     # (4, 32, 3), centred hub
        self.u_lnk = self.OD[:, 0, :]                # res 325
        self.u_ctd = self.OD[:, -1, :]               # res 356

    def with_hub(self, od):
        new = copy.copy(self); new._set_hub(od); return new

    def anchors(self, res):
        res = int(min(max(res, 92), 291))            # 3KMD resolves 92-291
        if self.anchor_override is not None:
            return self.anchor_override, res
        return np.array([self.kmd[c][res] for c in sorted(self.kmd)]), res

def segments(mask, res):
    out, start = [], None
    for r, m in zip(res, mask):
        if m and start is None: start = r
        if not m and start is not None: out.append([start, r - 1]); start = None
    if start is not None: out.append([start, res[-1]])
    return out

def find_dbd(res, pl, thr=70.0, smooth=5, max_gap=8):
    s = np.convolve(np.pad(pl, smooth // 2, mode="edge"), np.ones(smooth) / smooth, mode="valid")
    merged = []
    for sg in (sg for sg in segments(s >= thr, res) if sg[1] >= 80 and sg[0] <= 320):
        if merged and sg[0] - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = sg[1]
        else:
            merged.append(list(sg))
    if not merged:
        return None
    a, b = max(merged, key=lambda t: t[1] - t[0])
    return max(a, 80), min(b, OD_START - 2)

def region_mean(resd, a, b):
    v = [resd[r][1] for r in range(a, b + 1) if r in resd]
    return float(np.mean(v)) if v else np.nan

def multimer_info(path, ds, de, L):
    ca = read_ca(path)
    chains = sorted(c for c in ca if len(ca[c]) >= 0.7 * L)
    n = len(chains)
    tag = {1: "monomer?", 2: "dimer", 4: "tetramer"}.get(n, f"{n}mer")
    info = {f"{tag}_n_chains": n,
            f"{tag}_plddt_od": float(np.nanmean([region_mean(ca[c], OD_START, OD_END) for c in chains])) if n else np.nan,
            f"{tag}_plddt_dbd": float(np.nanmean([region_mean(ca[c], ds, de) for c in chains])) if n else np.nan,
            f"{tag}_plddt_mean": float(np.mean([np.mean([v[1] for v in ca[c].values()]) for c in chains])) if n else np.nan}
    for k, v in af3_summary(path).items():
        info[f"{tag}_{k}"] = v
    od = None
    if n in (2, 4) and all(all(r in ca[c] for r in range(OD_START, OD_END + 1)) for c in chains):
        od = np.array([[ca[c][r][0] for r in range(OD_START, OD_END + 1)] for c in chains])
        if n == 4:
            x = od.reshape(-1, 3)
            info["tetramer_od_rg_nm"] = float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()))
    return tag, info, od

def geometry(r, refs, a):
    """Everything one variant's models say: pLDDT, domains, multimer scores, hub. Returns (row, pl, geo)."""
    ca = read_ca(r["path"])
    resd = ca[max(ca, key=lambda c: len(ca[c]))]
    res = np.array(sorted(resd)); pl = np.array([resd[x][1] for x in res])
    L = int(res[-1])
    seq = "".join(AA3.get(resd[x][2], "X") for x in res)
    row = dict(kind=r["kind"], n_res=len(res), mean_plddt=float(pl.mean()))
    kind, pos = r["kind"], int(r["pos"]) if r.get("pos") else None
    if kind == "missense":
        got = seq[pos - 1] if 1 <= pos <= len(seq) else "?"
        row["seq_check"] = "ok" if got == r["mut"] else f"model_has_{got}"
    elif kind == "nonsense":
        row["seq_check"] = "ok" if L == pos - 1 else f"length_{L}_expected_{pos-1}"
    elif kind == "stoploss":
        row["seq_check"] = "ok" if L > WT_LEN and len(seq) > WT_LEN and seq[WT_LEN] == r["mut"] else f"length_{L}"
    else:
        row["seq_check"] = "ok" if L == WT_LEN else f"length_{L}"
    if res[0] != 1 or len(res) != L:
        raise ValueError(f"residues not numbered 1..N without gaps ({res[0]}-{L}, {len(res)} residues)")
    geo = dict(L=L, physics=False, reason="")
    dom = find_dbd(res, pl)
    if dom is not None:
        row.update(dbd_start=dom[0], dbd_end=dom[1])
    else:
        row["dbd_start"] = row["dbd_end"] = "none"
    fixed = getattr(a, "_wt_dom", None)
    if fixed is not None and L >= fixed[1]:
        ds, de = fixed                                # same physics boundaries for every variant
    elif dom is not None:
        ds, de = dom
    else:
        geo["reason"] = "no confident DBD block"
        return row, pl, geo
    row.update(phys_dbd_start=ds, phys_dbd_end=de, n_Narm=ds - 1, n_linker=OD_START - de - 1, n_CTD=max(L - OD_END, 0),
               plddt_Narm=region_mean(resd, 1, ds - 1), plddt_dbd=region_mean(resd, ds, de),
               plddt_linker=region_mean(resd, de + 1, OD_START - 1), plddt_od=region_mean(resd, OD_START, OD_END),
               plddt_ctd=region_mean(resd, OD_END + 1, L))
    for k, v in af3_summary(r["path"]).items():
        row[f"monomer_{k}"] = v
    tet_od = dim_od = None
    for mp in [x for x in r.get("multimers", "").split(";") if x]:     # oldest -> newest
        try:
            tag, info, od = multimer_info(mp, ds, de, L)
            folder = next((p for p in mp.split(os.sep) if DATE_RX.search(p)), os.path.basename(os.path.dirname(mp)))
            if tag not in ("dimer", "tetramer"):
                row["ignored_folders"] = ";".join(x for x in (row.get("ignored_folders", ""), f"{folder}({tag})") if x); continue
            info[f"{tag}_folder"] = folder
            row.update(info)
            if tag == "tetramer": tet_od = od
            if tag == "dimer": dim_od = od
        except Exception as e:
            row["multimer_error"] = str(e)[:120]
    use = refs; row["hub_source"] = "1C26"
    if a.hub == "tetramer" and tet_od is not None:
        if row.get("tetramer_plddt_od", 0) >= a.hub_min_plddt:
            use = refs.with_hub(tet_od); row["hub_source"] = "tetramer"
        else:
            row["hub_source"] = "1C26 (tetramer OD pLDDT low)"
    from scipy.spatial.distance import pdist
    row["hub_h_mean_nm"] = float(pdist(use.u_lnk).mean())
    dbd_xyz = np.array([resd[x][0] for x in range(ds, de + 1)])
    row["dbd_rg_nm"] = float(np.sqrt(((dbd_xyz - dbd_xyz.mean(0)) ** 2).sum(1).mean()))
    geo.update(ds=ds, de=de, dbd_xyz=dbd_xyz, use=use, tet_od=tet_od, dim_od=dim_od, nC=max(L - OD_END, 0))
    if L < OD_END:
        geo["reason"] = "truncated before the end of the OD: cannot tetramerize"
    else:
        geo["physics"] = True
    return row, pl, geo

# =================================================================================== physics
def hydro(dbd_xyz, nN, nL, nC, refs, b, n_samp, seed, return_samples=False):
    """Monte Carlo of ideal tetramer conformations. Bonds: N-arm nN, linker nL (hub res 325 -> DBD end), CTD nC."""
    from scipy.spatial.distance import pdist
    rng = np.random.default_rng(seed)
    s_ax = np.sqrt(L_RES * b / 3)
    d1 = dbd_xyz[-1]
    n = 4 * (nN + len(dbd_xyz) + (nL - 1) + refs.OD.shape[1] + nC)
    inv = np.zeros(n * (n - 1) // 2); r2 = np.zeros_like(inv); rg2 = 0.0; samples = []
    for _ in range(n_samp):
        X = []
        for c in range(4):
            od = refs.OD[c]
            lw = od[0] + np.cumsum(rng.normal(0, s_ax, (nL, 3)), 0)
            dbd = (dbd_xyz - d1) @ random_rotations(1, rng)[0].T + lw[-1]
            nw = dbd[0] + np.cumsum(rng.normal(0, s_ax, (nN, 3)), 0)
            cw = od[-1] + np.cumsum(rng.normal(0, s_ax, (nC, 3)), 0)
            X.append(np.vstack([nw[::-1], dbd, lw[:-1][::-1], od, cw]))
        X = np.vstack(X)
        if return_samples: samples.append(X)
        rg2 += ((X - X.mean(0)) ** 2).sum(1).mean()
        d = pdist(X); inv += 1 / d; r2 += d * d
    inv /= n_samp; r2 /= n_samp
    out = (np.sqrt(rg2 / n_samp), n * n / (2 * inv.sum()), n * n / (2 * np.sqrt(6 / (np.pi * r2)).sum()))
    return (out, samples) if return_samples else out

def D_from_Rh(rh_nm):
    return KT / (6 * np.pi * ETA * rh_nm * 1e-9) * 1e12      # um^2/s

def assign_integrals(anchors, use, s2):
    """I[(S, chains)]: configurational integral for sites S bound by `chains` (same order), nm^{-3(m-1)}."""
    U = np.einsum("rij,cj->rci", use.rots, use.u_lnk)
    I = {}
    for m in range(1, 5):
        for S in itertools.combinations(range(4), m):
            A = anchors[list(S)][None]
            for chains in itertools.permutations(range(4), m):
                B = A - U[:, list(chains), :]
                dev = ((B - B.mean(1, keepdims=True)) ** 2).sum((1, 2))
                I[(S, chains)] = float(np.mean((2 * np.pi * s2) ** (-1.5 * (m - 1)) * m ** -1.5 * np.exp(-dev / (2 * s2))))
    return I

def tether_setup(de, use, b):
    anchors, anchor_res = use.anchors(de)
    nL = OD_START - anchor_res
    return anchors, nL, nL * L_RES * b / 3

def Z_from_I(I):
    Z = {(): 1.0}
    for (S, chains), v in I.items():
        Z[S] = Z.get(S, 0.0) + v
    return Z

def ceff_block(I, kd, f):
    Z = Z_from_I(I)
    C = lambda S, j: Z[tuple(sorted(S + (j,)))] / Z[S] * NM3_TO_M / (4 - len(S))
    return dict(ceff2_mM=C((0,), 1) * 1e3, ceff3_mM=C((0, 1), 2) * 1e3, ceff4_mM=C((0, 1, 2), 3) * 1e3,
                kapp_M=kapp_chains(I, [1 / kd] * 4, f))

def kapp_chains(I, Kc, f):
    """Apparent tetramer Kd (M) with chain-specific per-DBD association constants Kc (1/M)."""
    tot = 0.0
    for (S, chains), v in I.items():
        tot += v * np.prod([Kc[c] for c in chains]) * (f * NM3_TO_M) ** (len(S) - 1)
    return 1 / tot if tot > 0 else np.inf

def dwell_chains(I, Kc, kon, f):
    """Mean time from fully bound (equilibrium over chain assignments) until no DBD is bound; chain-specific koff."""
    koff = [kon / k for k in Kc]
    states = [key for key in I]
    idx = {k: i for i, k in enumerate(states)}
    n = len(states); Q = np.zeros((n, n))
    conv = f * NM3_TO_M
    for (S, chains) in states:
        i = idx[(S, chains)]
        pairs = dict(zip(S, chains))
        for s_, c in pairs.items():                 # unbind
            rest = {k: v for k, v in pairs.items() if k != s_}
            Q[i, i] -= koff[c]
            if rest:
                k2 = (tuple(sorted(rest)), tuple(rest[k] for k in sorted(rest)))
                Q[i, idx[k2]] += koff[c]
        free_s = [s_ for s_ in range(4) if s_ not in pairs]; free_c = [c for c in range(4) if c not in chains]
        for s_ in free_s:
            for c in free_c:
                new = dict(pairs); new[s_] = c
                k2 = (tuple(sorted(new)), tuple(new[k] for k in sorted(new)))
                rate = kon * conv * I[k2] / I[(S, chains)]
                Q[i, idx[k2]] += rate; Q[i, i] -= rate
    tau = np.linalg.solve(-Q, np.ones(n))
    full = [k for k in states if len(k[0]) == 4]
    w = np.array([I[k] * np.prod([Kc[c] for c in k[1]]) for k in full])
    return float(np.dot(w / w.sum(), [tau[idx[k]] for k in full]))

def ceff_line_mM(nC, b, d, w):
    if nC <= 0: return np.nan
    Nb2 = nC * L_RES * b
    return (1 / w) * (3 / (2 * np.pi * Nb2)) * np.exp(-3 * d ** 2 / (2 * Nb2)) * NM3_TO_M * 1e3

def ctd_residence(nC, b, d, w, kd_c, kon_c, D3_um2, delta):
    """Mean time from first CTD contact until the tetramer leaves the DNA (birth-death j=0..4, escape from j=0)."""
    C = ceff_line_mM(nC, b, d, w) * 1e-3
    if not np.isfinite(C): return np.nan
    koff = kon_c * kd_c; kesc = D3_um2 * 1e6 / delta ** 2
    Q = np.zeros((5, 5))
    for j in range(5):
        if j < 4: Q[j, j + 1] += (4 - j) * kon_c * C; Q[j, j] -= (4 - j) * kon_c * C
        if j > 0: Q[j, j - 1] += j * koff; Q[j, j] -= j * koff
    Q[0, 0] -= kesc
    return float(np.linalg.solve(-Q, np.ones(5))[1])

# =================================================================================== per variant
def process(r, refs, a):
    row, pl, geo = geometry(r, refs, a)
    if not geo["physics"]:
        row["physics"] = "skipped: " + geo["reason"]
        return row, pl
    row["physics"] = "ok"
    ds, de, use, nC = geo["ds"], geo["de"], geo["use"], geo["nC"]
    if not a.skip_hydro:
        rg, rh, rhg = hydro(geo["dbd_xyz"], ds - 1, OD_START - de, nC, use, a.b, a.n_samp, a.seed)
        row.update(Rg_nm=rg, Rh_nm=rh, Rh_gauss_nm=rhg, D_um2_s=D_from_Rh(rh))
    anchors, nL, s2 = tether_setup(de, use, a.b)
    I = assign_integrals(anchors, use, s2)
    row.update(ceff_block(I, a.kd_dbd, a.f)); row["linker_bonds_ceff"] = nL
    row["ceff_line_mM"] = ceff_line_mM(nC, a.b, a.d_ctd, a.w_ctd)
    return row, pl

# =================================================================================== manifest
def parse_variant(name):
    if re.fullmatch(r"(?i)wt|wildtype|wild_type", name):
        return dict(mutation="WT", wt="", pos="", mut="", kind="wt")
    m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", name)
    if m:
        return dict(mutation=name, wt=m[1], pos=m[2], mut=m[3], kind="missense")
    m = re.fullmatch(r"([A-Z])(\d+)STOP", name)
    if m:
        return dict(mutation=f"{m[1]}{m[2]}*", wt=m[1], pos=m[2], mut="*", kind="nonsense")
    m = re.fullmatch(r"STOP(\d+)([A-Z])", name)
    if m:
        return dict(mutation=f"*{m[1]}{m[2]}", wt="*", pos=m[1], mut=m[2], kind="stoploss")
    return None

def variant_models(d):
    """(monomer, [dimer?, tetramer?], ignored) for one variant folder of local AF3 runs."""
    subs = sorted(x for x in glob.glob(os.path.join(d, "*")) if os.path.isdir(x))
    undated = [x for x in subs if not DATE_RX.search(os.path.basename(x))]
    dated = sorted((x for x in subs if DATE_RX.search(os.path.basename(x))),
                   key=lambda x: DATE_RX.search(os.path.basename(x)).groups())
    mon = next((find_model(x) for x in undated if find_model(x)), "")
    # every dated folder is read; dimer/tetramer are assigned by chain count (latest wins), so folder order
    # does not matter and a stray single-chain folder is ignored at run time
    return mon, [find_model(x) for x in dated if find_model(x)], []

def wt_server_models(d):
    """AF3-server WT folder: fold_*_model_k.cif, fold_*_dimer_model_k.cif, *tetramer*.cif."""
    mons = sorted(f for f in glob.glob(os.path.join(d, "*_model_[0-9].cif")) if "dimer" not in os.path.basename(f)
                  and "tetramer" not in os.path.basename(f))
    dims = sorted(glob.glob(os.path.join(d, "*dimer_model_[0-9].cif")))
    tets = sorted(f for f in glob.glob(os.path.join(d, "*.cif")) if "tetramer" in os.path.basename(f))
    return mons, dims, tets

HEADER = ["idx", "path", "mutation", "wt", "pos", "mut", "kind", "multimers"]

def cmd_manifest(a):
    base = a.base
    names = ([l.strip() for l in open(a.list) if l.strip()] if a.list
             else sorted(os.listdir(base)))
    entries, problems, ignored = [], [], 0
    for name in names:
        d = os.path.join(base, name)
        v = parse_variant(name)
        if v is None or not os.path.isdir(d):
            problems.append((name, "not a variant folder (skipped)")); continue
        if v["kind"] == "wt":
            continue
        mon, multi, old = variant_models(d)
        ignored += len(old)
        if not mon:
            problems.append((name, "no monomer model")); continue
        if len(multi) < 2:
            problems.append((name, f"{len(multi)} dated multimer folder(s); kept with what exists"))
        entries.append([mon, v["mutation"], v["wt"], v["pos"], v["mut"], v["kind"], ";".join(multi)])
    # wild type
    wt_dir = a.wt_dir or os.path.join(base, "WT")
    mons, dims, tets = wt_server_models(wt_dir)
    if mons:
        for k, mpath in enumerate(mons):
            multi = ([dims[k]] if k < len(dims) else []) + tets[:1]
            label, kind = ("WT", "wt") if k == 0 else (f"WTrep{k}", "wt_rep")
            entries.append([mpath, label, "", "", "", kind, ";".join(multi)])
    else:
        mon, multi, _ = variant_models(wt_dir)
        if mon:
            entries.append([mon, "WT", "", "", "", "wt", ";".join(multi)])
        else:
            problems.append((wt_dir, "no WT model found"))
    with open(a.out, "w") as fh:
        fh.write("\t".join(HEADER) + "\n")
        for i, e in enumerate(entries):
            fh.write("\t".join([str(i)] + e) + "\n")
    with open(a.out + ".problems.txt", "w") as fh:
        fh.write("".join(f"{n}\t{why}\n" for n, why in problems))
    kinds = collections.Counter(e[5] for e in entries)
    nm = collections.Counter(len([x for x in e[6].split(";") if x]) for e in entries)
    n = len(entries)
    print(f"{n} entries -> {a.out}: {dict(kinds)}")
    print(f"  multimer models per entry: {dict(sorted(nm.items()))}; older dated folders ignored: {ignored}")
    print(f"  {len(problems)} names skipped or flagged -> {a.out}.problems.txt")
    if kinds.get("wt", 0) != 1:
        print("  WARNING: no wild type found; pass --wt-dir")
    print(f"  SLURM: #SBATCH --array=0-{max((n - 1) // a.chunk, 0)}   (with --chunk {a.chunk})")

def read_manifest(path):
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        return [dict(zip(head, l.rstrip("\n").split("\t"))) for l in fh]

# =================================================================================== run / merge / plot
def _fmt(v):
    return f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v)

def _num(x):
    try:
        v = float(x); return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def write_tsv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path + ".tmp", "w") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join(_fmt(r.get(k, "")) for k in keys) + "\n")
    os.replace(path + ".tmp", path)

def cmd_run(a):
    rows = read_manifest(a.manifest)
    task = a.task if a.task is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    start, end = task * a.chunk, min((task + 1) * a.chunk, len(rows))
    os.makedirs(a.outdir, exist_ok=True)
    out_tsv = os.path.join(a.outdir, f"chunk_{start:06d}.tsv")
    if os.path.exists(out_tsv) and not a.overwrite:
        print(f"{out_tsv} exists; skipping (use --overwrite)"); return
    refs = Refs(a.refs)
    a._wt_dom = None
    if a.domains == "wt":
        wt = [r for r in rows if r["mutation"] == "WT"]
        if not wt:
            sys.exit("--domains wt needs a WT row in the manifest (or use --domains detected)")
        _, _, g = geometry(wt[0], refs, a)
        if "ds" not in g:
            sys.exit("could not find WT domain boundaries")
        a._wt_dom = (g["ds"], g["de"])
        print(f"physics uses WT DBD boundaries {g['ds']}-{g['de']} for every variant")
    recs, pls, idxs = [], [], []
    t0 = time.time()
    for r in rows[start:end]:
        rec = dict(idx=r["idx"], path=r["path"], mutation=r["mutation"])
        try:
            row, pl = process(r, refs, a)
            rec.update(status="ok", **row)
            p = np.full(PAD, np.nan); p[:min(len(pl), PAD)] = pl[:PAD]; pls.append(p); idxs.append(int(r["idx"]))
        except Exception as e:
            rec.update(status="error: " + str(e).replace("\t", " ")[:200])
        recs.append(rec)
        print(f"[{time.time()-t0:7.1f}s] {r['mutation']}: {rec['status']} {rec.get('physics','')} hub={rec.get('hub_source','-')}", flush=True)
    write_tsv(out_tsv, recs)
    if pls:
        np.savez_compressed(os.path.join(a.outdir, f"chunk_{start:06d}_plddt.npz"), idx=np.array(idxs), plddt=np.array(pls))
    print(f"wrote {out_tsv} ({len(recs)} models, {time.time()-t0:.0f}s)")

SKIP_DELTA = {"idx", "path", "mutation", "status", "seq_check", "hub_source", "multimer_error", "kind", "physics"}

def cmd_merge(a):
    files = sorted(glob.glob(os.path.join(a.outdir, "chunk_*.tsv")))
    rows = []
    for f in files:
        with open(f) as fh:
            rows += list(csv.DictReader(fh, delimiter="\t"))
    man = read_manifest(a.manifest)
    done = {r["idx"] for r in rows}
    missing = [r for r in man if r["idx"] not in done]
    ok = [r for r in rows if r["status"] == "ok"]
    wt = [r for r in ok if r["mutation"] == "WT"]
    reps = [r for r in ok if r.get("kind") == "wt_rep"]
    noise = []
    if wt:
        for k, v0 in list(wt[0].items()):
            if k in SKIP_DELTA or _num(v0) is None:
                continue
            for r in ok:
                v = _num(r.get(k))
                r["delta_" + k] = "" if v is None else v - _num(v0)
            if reps:
                d = [_num(r.get(k)) - _num(v0) for r in reps if _num(r.get(k)) is not None]
                if d:
                    noise.append(dict(column=k, wt_value=_num(v0), n_reps=len(d), sd_delta=float(np.std(d, ddof=1)) if len(d) > 1 else np.nan,
                                      max_abs_delta=float(np.max(np.abs(d)))))
    else:
        print("WARNING: no wild-type row; no delta_* columns")
    write_tsv(a.out, sorted(rows, key=lambda r: int(r["idx"])))
    if noise:
        nf = os.path.join(os.path.dirname(a.out) or ".", "noise_floor.tsv")
        write_tsv(nf, noise)
        print(f"  WT model-to-model spread (models 1-4 vs model 0) -> {nf}")
    idx, pl = [], []
    for f in sorted(glob.glob(os.path.join(a.outdir, "chunk_*_plddt.npz"))):
        z = np.load(f); idx.append(z["idx"]); pl.append(z["plddt"])
    if pl:
        np.savez_compressed(os.path.splitext(a.out)[0] + "_plddt.npz", idx=np.concatenate(idx), plddt=np.vstack(pl))
    n_err = sum(r["status"] != "ok" for r in rows)
    n_seq = sum(r.get("seq_check", "") not in ("ok", "") for r in ok)
    print(f"{len(rows)} rows from {len(files)} chunks -> {a.out}; {len(ok)} ok, {n_err} errors, "
          f"{len(missing)} not yet run, {n_seq} where the model disagrees with the folder name (seq_check)")
    print(f"  physics: {dict(collections.Counter(r.get('physics','') for r in ok))}")
    print(f"  hub geometry: {dict(collections.Counter(r.get('hub_source','') for r in ok))}")
    if missing:
        with open(a.out + ".missing.txt", "w") as fh:
            fh.write("\n".join(r["path"] for r in missing) + "\n")

def cmd_plot(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(a.results) as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if r["status"] == "ok" and r.get("kind") in ("missense", "nonsense")]
    aas = list("AVLIMFWYCGPSTNQHKRDE") + ["*"]
    noise = {}
    nf = os.path.join(os.path.dirname(a.results) or ".", "noise_floor.tsv")
    if os.path.exists(nf):
        noise = {r["column"]: _num(r["max_abs_delta"]) for r in csv.DictReader(open(nf), delimiter="\t")}
    os.makedirs(a.figdir, exist_ok=True)
    for metric in a.metrics:
        col = "delta_" + metric
        if not rows or col not in rows[0]:
            print(f"skip {metric}: column {col} not in results"); continue
        M = np.full((len(aas), WT_LEN), np.nan)
        for r in rows:
            v = _num(r.get(col)); m = re.match(r"([A-Z])(\d+)([A-Z*])$", r["mutation"])
            if m and v is not None and 1 <= int(m.group(2)) <= WT_LEN:
                M[aas.index(m.group(3)), int(m.group(2)) - 1] = v
        if not np.isfinite(M).any():
            print(f"skip {metric}: no values"); continue
        Mm = M[:-1]                                   # missense rows only for scale and profile
        if not np.isfinite(Mm).any(): Mm = M
        lim = np.nanpercentile(np.abs(Mm), 99) or np.nanmax(np.abs(Mm)) or 1.0
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 3]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            prof = np.nanmean(np.abs(Mm), 0)
        ax0.plot(np.arange(1, WT_LEN + 1), prof, color="#1f5fa8", lw=0.8)
        if noise.get(metric):
            ax0.axhline(noise[metric], color="0.4", ls="--", lw=0.8)
            ax0.text(WT_LEN, noise[metric], " WT model spread", fontsize=7, va="bottom", ha="right", color="0.4")
        ax0.set_ylabel("mean |Δ|\n(missense)", fontsize=8)
        for x0, x1, nm in [(1, 93, "N-arm"), (94, 292, "DBD"), (293, 324, "linker"), (325, 356, "OD"), (357, 393, "CTD")]:
            ax0.text((x0 + x1) / 2, 1.02, nm, transform=ax0.get_xaxis_transform(), ha="center", fontsize=7)
        im = ax1.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                        extent=(0.5, WT_LEN + 0.5, len(aas) - 0.5, -0.5))
        ax1.set_yticks(range(len(aas))); ax1.set_yticklabels(aas, fontsize=6)
        ax1.set_xlabel("Residue"); ax1.set_ylabel("Substituted residue"); ax1.set_facecolor("0.85")
        cb = fig.colorbar(im, ax=[ax0, ax1], fraction=0.025, pad=0.01, extend="both"); cb.set_label(f"Δ {metric} vs WT", fontsize=8)
        fig.suptitle(f"Change in {metric} for each substitution (grey = no model or not computed; colour clipped at 99th pct)",
                     x=0.02, ha="left", fontsize=9)
        out = os.path.join(a.figdir, f"heatmap_{metric}.png")
        fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
        print("wrote", out)

# =================================================================================== analyses (wild type)
def load_wt(a):
    refs = Refs(a.refs)
    rows = read_manifest(a.manifest)
    wt = [r for r in rows if r["mutation"] == "WT"]
    if not wt:
        sys.exit("no WT row in the manifest")
    row, pl, geo = geometry(wt[0], refs, a)
    if not geo["physics"]:
        sys.exit("WT geometry failed: " + geo["reason"])
    print(f"WT: DBD {geo['ds']}-{geo['de']}, hub = {row['hub_source']}, CTD {geo['nC']} residues")
    return refs, geo, row

def _plt():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt

def wt_rh(geo, a, cache={}):
    key = (a.b, a.n_samp)
    if key not in cache:
        cache[key] = hydro(geo["dbd_xyz"], geo["ds"] - 1, OD_START - geo["de"], geo["nC"], geo["use"], a.b, a.n_samp, a.seed)
    return cache[key]

def primary_dimer_pairs(geo):
    """Which tetramer chains form the co-translational (primary) dimers: superpose the dimer model's OD on each pair."""
    tet, dim = geo["tet_od"], geo["dim_od"]
    pairs_all = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    if tet is None:
        return pairs_all[0], "assumed (no tetramer model)"
    if dim is not None:
        ref = dim.reshape(-1, 3)
        score = {p: kabsch_rmsd(np.vstack([tet[p[0]], tet[p[1]]]), ref) for p in itertools.combinations(range(4), 2)}
        best = min(pairs_all, key=lambda pp: score[pp[0]] + score[pp[1]])
        return best, f"dimer model superposed (RMSD {score[best[0]]:.2f}, {score[best[1]]:.2f} nm)"
    from scipy.spatial.distance import cdist
    cont = {p: int((cdist(tet[p[0]], tet[p[1]]) < 0.8).sum()) for p in itertools.combinations(range(4), 2)}
    best = max(pairs_all, key=lambda pp: cont[pp[0]] + cont[pp[1]])
    return best, "most CA contacts (no dimer model)"

def an_dominant_negative(a, refs, geo, out):
    plt = _plt()
    anchors, nL, s2 = tether_setup(geo["de"], geo["use"], a.b)
    I = assign_integrals(anchors, geo["use"], s2)
    pairs, how = primary_dimer_pairs(geo)
    print(f"  primary dimers: chains {pairs[0]} and {pairs[1]} ({how})")
    K = 1 / a.kd_dbd
    T = a.tetramer_nM * 1e-9
    p = a.mut_fraction
    rows, occ_rows = [], []
    for f in a.f_list:
        for fold in a.mut_fold:
            per_mask = {}
            for mask in range(16):
                Kc = [K / fold if (mask >> c) & 1 else K for c in range(4)]
                kapp = kapp_chains(I, Kc, f)
                dwell = dwell_chains(I, Kc, a.kon, f) if a.with_dwell else np.nan
                k = bin(mask).count("1")
                per_mask[mask] = (kapp, dwell)
                mut_chains = [c for c in range(4) if (mask >> c) & 1]
                geom = ""
                if k == 2:
                    geom = "same primary dimer" if tuple(mut_chains) in pairs else "across dimers"
                rows.append(dict(f=f, mut_kd_fold=fold, mask=format(mask, "04b")[::-1], n_mutant_chains=k,
                                 arrangement=geom, kapp_M=kapp, dwell_s=dwell))
            # genotypes -> species weights
            geno = {"WT/WT": {0: 1.0},
                    "WT/null (half dose)": {0: 0.5},
                    "WT/mut, random assembly": {m: p ** bin(m).count("1") * (1 - p) ** (4 - bin(m).count("1")) for m in range(16)},
                    "WT/mut, dimers of dimers": {}}
            P0 = sum(1 << c for c in pairs[0]); P1 = sum(1 << c for c in pairs[1])
            for m, w in [(0, (1 - p) ** 2), (P0, p * (1 - p)), (P1, p * (1 - p)), (P0 | P1, p ** 2)]:
                geno["WT/mut, dimers of dimers"][m] = w
            for g, wts in geno.items():
                terms = {m: T * w / per_mask[m][0] for m, w in wts.items()}
                Zs = 1 + sum(terms.values())
                occ_any = sum(terms.values()) / Zs
                occ_wt = terms.get(0, 0) / Zs
                occ_rows.append(dict(f=f, mut_kd_fold=fold, genotype=g, tetramer_nM=a.tetramer_nM,
                                     occupancy_any=occ_any, occupancy_all_WT_tetramer=occ_wt))
    write_tsv(os.path.join(out, "dominant_negative_kapp.tsv"), rows)
    write_tsv(os.path.join(out, "dominant_negative_occupancy.tsv"), occ_rows)
    # figure: Kapp vs number of mutant chains (mean over arrangements) for each fold, at each f; occupancy bars
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    fsel = a.f_list[-1]
    for fold in a.mut_fold:
        ks, vals = [], []
        for k in range(5):
            v = [r["kapp_M"] for r in rows if r["f"] == fsel and r["mut_kd_fold"] == fold and r["n_mutant_chains"] == k]
            ks.append(k); vals.append(np.exp(np.mean(np.log(v))))
        ax.semilogy(ks, vals, "o-", label=f"mutant DBD Kd ×{fold:g}")
    ax.set_xlabel("Mutant chains in the tetramer"); ax.set_ylabel("Apparent tetramer Kd (M)")
    ax.set_title(f"Each mutant chain weakens binding (f = {fsel:g})", loc="left"); ax.legend(fontsize=7, frameon=False)
    ax = axs[1]
    gens = list(dict.fromkeys(r["genotype"] for r in occ_rows))
    fold = max(a.mut_fold)
    y = [next(r["occupancy_all_WT_tetramer"] for r in occ_rows if r["f"] == fsel and r["mut_kd_fold"] == fold and r["genotype"] == g) for g in gens]
    y2 = [next(r["occupancy_any"] for r in occ_rows if r["f"] == fsel and r["mut_kd_fold"] == fold and r["genotype"] == g) for g in gens]
    xx = np.arange(len(gens))
    ax.bar(xx - 0.2, y, 0.4, color="#1f5fa8", label="by all-WT tetramers")
    ax.bar(xx + 0.2, y2, 0.4, color="#a9c3e3", label="by any tetramer")
    ax.set_xticks(xx); ax.set_xticklabels([g.replace(", ", ",\n") for g in gens], fontsize=7)
    ax.set_ylabel("Response-element occupancy"); ax.set_ylim(0, 1.05)
    ax.set_title(f"Occupancy at {a.tetramer_nM:g} nM tetramer (mutant ×{fold:g}, f = {fsel:g})", loc="left")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "dominant_negative.png"), dpi=200); plt.close(fig)

def an_search(a, refs, geo, out):
    plt = _plt()
    rg, rh, _ = wt_rh(geo, a)
    D3 = D_from_Rh(rh)
    k = 2 * np.pi / (BP_PER_TURN * BP_NM)
    D1 = {"free sliding": D3, "rotation-coupled": D3 / (1 + (4 / 3) * (rh * k) ** 2)}
    kds = np.logspace(-6.5, -2, 120)
    rows = []
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for (lab, D1v), ls in zip(D1.items(), ["-", "--"]):
        for t3, col in zip(a.tau3d, ["#1f5fa8", "#5f8fc8", "#a9c3e3"]):
            ts = []
            for kd in kds:
                t1 = ctd_residence(geo["nC"], a.b, a.d_ctd, a.w_ctd, kd, a.kon_ctd, D3, a.delta)
                nbar = max(np.sqrt(4 * D1v * 1e6 * t1) / BP_NM, 1.0)    # bp scanned per round
                ts.append(a.genome_bp / nbar * (t1 + t3))
                rows.append(dict(D1_model=lab, D1_um2_s=D1v, tau3d_s=t3, kd_ctd_M=kd, tau1d_s=t1, bp_per_round=nbar, search_time_s=ts[-1]))
            ts = np.array(ts); i = int(np.argmin(ts))
            print(f"  {lab}, tau3D={t3:g}s: optimum CTD Kd {kds[i]:.2g} M, tau1D={rows[-len(kds)+i]['tau1d_s']:.2g} s, search {ts[i]:.3g} s")
            ax.loglog(kds, ts, ls, color=col, label=f"τ3D = {t3:g} s, {lab}")
            ax.plot(kds[i], ts[i], "o", color=col, ms=4)
    ax.set_xlabel("Per-CTD Kd for nonspecific DNA (M)"); ax.set_ylabel("Search time, one molecule (s)")
    ax.set_title("Search is fastest at intermediate CTD affinity", loc="left"); ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "search_time.png"), dpi=200); plt.close(fig)
    write_tsv(os.path.join(out, "search_time.tsv"), rows)

def wt_outputs(geo, a, refs, p):
    """Key WT outputs for parameter set p (dict overriding a's values)."""
    q = argparse.Namespace(**{**vars(a), **p})
    rg, rh, _ = hydro(geo["dbd_xyz"], geo["ds"] - 1, OD_START - geo["de"], geo["nC"], geo["use"], q.b, min(q.n_samp, 150), q.seed)
    anchors, nL, s2 = tether_setup(geo["de"], geo["use"], q.b)
    I = assign_integrals(anchors, geo["use"], s2)
    Kc = [1 / q.kd_dbd] * 4
    D3 = D_from_Rh(rh)
    return dict(Rh_nm=rh, D_um2_s=D3, ceff2_mM=ceff_block(I, q.kd_dbd, q.f)["ceff2_mM"],
                kapp_M=kapp_chains(I, Kc, q.f), dwell_s=dwell_chains(I, Kc, q.kon, q.f),
                ctd_residence_s=ctd_residence(geo["nC"], q.b, q.d_ctd, q.w_ctd, q.kd_ctd, q.kon_ctd, D3, q.delta))

def an_sensitivity(a, refs, geo, out):
    plt = _plt()
    base = dict(b=a.b, f=a.f_list[-1], kd_dbd=a.kd_dbd, kon=a.kon, d_ctd=a.d_ctd, w_ctd=a.w_ctd, kd_ctd=a.kd_ctd, delta=a.delta)
    span = dict(b=(0.6, 1.2), f=(base["f"] / 10, min(base["f"] * 10, 1.0) if base["f"] < 1 else 1.0),
                kd_dbd=(a.kd_dbd / 10, a.kd_dbd * 10), kon=(a.kon / 10, a.kon * 10), d_ctd=(2.0, 4.0),
                w_ctd=(a.w_ctd / 2, a.w_ctd * 2), kd_ctd=(a.kd_ctd / 10, a.kd_ctd * 10), delta=(a.delta / 2, a.delta * 2))
    y0 = wt_outputs(geo, a, refs, base)
    rows, E = [], {}
    for prm, (lo, hi) in span.items():
        if lo == hi: continue
        ylo = wt_outputs(geo, a, refs, {**base, prm: lo}); yhi = wt_outputs(geo, a, refs, {**base, prm: hi})
        for o in y0:
            e = (np.log(yhi[o]) - np.log(ylo[o])) / (np.log(hi) - np.log(lo))
            E[(prm, o)] = e
            rows.append(dict(parameter=prm, low=lo, high=hi, output=o, base_value=y0[o], at_low=ylo[o], at_high=yhi[o], elasticity=e))
    write_tsv(os.path.join(out, "sensitivity.tsv"), rows)
    prms = list(dict.fromkeys(r["parameter"] for r in rows)); outs = list(y0)
    M = np.array([[E[(p_, o)] for o in outs] for p_ in prms])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    lim = min(np.nanmax(np.abs(M)), 5)
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(prms)):
        for j in range(len(outs)):
            ax.text(j, i, f"{M[i,j]:.2g}", ha="center", va="center", fontsize=7, color="k" if abs(M[i, j]) < 0.6 * lim else "w")
    ax.set_xticks(range(len(outs))); ax.set_xticklabels(outs, rotation=30, ha="right")
    ax.set_yticks(range(len(prms))); ax.set_yticklabels(prms)
    ax.set_title("Which assumptions matter (elasticity)", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.05); cb.set_label("% change in output per % change in parameter", fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "sensitivity.png"), dpi=200); plt.close(fig)

def an_spacer(a, refs, geo, out):
    plt = _plt()
    use = copy.copy(geo["use"])
    P = refs.dna_p
    c = P.mean(0); u = np.linalg.svd(P - c)[2][0]
    anchors, ares = use.anchors(geo["de"])
    t = (anchors - c) @ u
    order = np.argsort(t); h1, h2 = order[:2], order[2:]
    if t[h2].mean() < t[h1].mean(): u = -u
    rows = []
    def rot_about(X, ang):
        K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        return (X - c) @ R.T + c
    nL = OD_START - ares; s2 = nL * L_RES * a.b / 3
    for s in range(0, a.max_spacer + 1):
        A = anchors.copy()
        A[h2] = rot_about(anchors[h2], 2 * np.pi * s / BP_PER_TURN) + u * s * BP_NM
        use.anchor_override = A
        I = assign_integrals(A, use, s2)
        Z = Z_from_I(I)
        S_half = tuple(sorted(h1.tolist()))
        c_across = Z[tuple(sorted(S_half + (int(h2[0]),)))] / Z[S_half] * NM3_TO_M / 2 * 1e3
        rows.append(dict(spacer_bp=s, ceff_across_mM=c_across,
                         **{f"kapp_M_f{f:g}": kapp_chains(I, [1 / a.kd_dbd] * 4, f) for f in a.f_list}))
    write_tsv(os.path.join(out, "spacer.tsv"), rows)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    s_ = [r["spacer_bp"] for r in rows]
    axs[0].plot(s_, [r["ceff_across_mM"] for r in rows], "o-", color="#1f5fa8")
    axs[0].set_xlabel("Spacer between half-sites (bp)"); axs[0].set_ylabel("Ceff for 3rd DBD across spacer (mM)")
    axs[0].set_title("Second half-site moves out of the tethers' reach", loc="left")
    for f, col in zip(a.f_list, ["#1f5fa8", "#5f8fc8", "#a9c3e3"]):
        v = np.array([r[f"kapp_M_f{f:g}"] for r in rows])
        axs[1].semilogy(s_, v / v[0], "o-", color=col, label=f"f = {f:g}")
    axs[1].set_xlabel("Spacer between half-sites (bp)"); axs[1].set_ylabel("Kd relative to 0 bp spacer")
    axs[1].set_title("Spacers weaken the tetramer", loc="left"); axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "spacer.png"), dpi=200); plt.close(fig)

def build_bead_system(geo, a):
    """Beads, bonds (Gaussian springs), elastic-network springs inside rigid domains, and domain labels."""
    _, samples = hydro(geo["dbd_xyz"], geo["ds"] - 1, OD_START - geo["de"], geo["nC"], geo["use"], a.b, 1, a.seed + 7, return_samples=True)
    X0 = samples[0]
    nN, nD, nL1, nO, nC = geo["ds"] - 1, len(geo["dbd_xyz"]), OD_START - geo["de"] - 1, geo["use"].OD.shape[1], geo["nC"]
    per = nN + nD + nL1 + nO + nC
    dom = np.full(len(X0), -1)                      # -1 IDR, 0-3 DBD of chain c, 4 = OD tetramer
    bonds, enm = [], []
    marks = {}
    for c in range(4):
        o = c * per
        idx_N = list(range(o, o + nN)); idx_D = list(range(o + nN, o + nN + nD))
        idx_L = list(range(o + nN + nD, o + nN + nD + nL1)); idx_O = list(range(o + nN + nD + nL1, o + nN + nD + nL1 + nO))
        idx_C = list(range(o + per - nC, o + per))
        dom[idx_D] = c; dom[idx_O] = 4
        chain = idx_N + idx_D + idx_L + idx_O + idx_C
        for i, j in zip(chain[:-1], chain[1:]):
            if not (dom[i] == dom[j] and dom[i] >= 0):
                bonds.append((i, j))
        marks[c] = dict(od_first=idx_O[0], dbd_last=idx_D[-1], od_last=idx_O[-1], ctd_last=idx_C[-1] if nC else None)
    for d in range(5):
        ids = np.where(dom == d)[0]
        P = X0[ids]
        from scipy.spatial.distance import cdist
        Dm = cdist(P, P)
        ii, jj = np.where(np.triu(Dm < a.enm_cutoff, 1))
        enm += [(ids[i], ids[j], Dm[i, j]) for i, j in zip(ii, jj)]
    return X0, np.array(bonds), np.array([(i, j) for i, j, _ in enm]), np.array([d for _, _, d in enm]), dom, marks

def brownian(geo, a, repulsive, steps, seed):
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import pdist
    X, bonds, enm_ij, enm_d0, dom, marks = build_bead_system(geo, a)
    rng = np.random.default_rng(seed)
    kb = 3 / (L_RES * a.b)                          # Gaussian spring: kT = 1, nm
    ke = a.enm_k
    sig = a.sigma; rc = 2 ** (1 / 6) * sig
    nb = set(map(tuple, np.sort(bonds, 1)))
    dt = a.dt; n = len(X)
    frames = []
    def forces(X, s_now):
        F = np.zeros_like(X)
        d = X[bonds[:, 1]] - X[bonds[:, 0]]
        np.add.at(F, bonds[:, 0], kb * d); np.add.at(F, bonds[:, 1], -kb * d)
        d = X[enm_ij[:, 1]] - X[enm_ij[:, 0]]; r = np.linalg.norm(d, axis=1)
        g = (ke * (r - enm_d0) / r)[:, None] * d
        np.add.at(F, enm_ij[:, 0], g); np.add.at(F, enm_ij[:, 1], -g)
        if repulsive:
            rcs = 2 ** (1 / 6) * s_now
            pairs = cKDTree(X).query_pairs(rcs, output_type="ndarray")
            if len(pairs):
                keep = ~((dom[pairs[:, 0]] == dom[pairs[:, 1]]) & (dom[pairs[:, 0]] >= 0))
                pairs = pairs[keep]
                keep = np.array([tuple(p) not in nb for p in pairs], dtype=bool) if len(pairs) else keep[:0]
                pairs = pairs[keep]
            if len(pairs):
                d = X[pairs[:, 1]] - X[pairs[:, 0]]; r = np.maximum(np.linalg.norm(d, axis=1), 0.3 * s_now)
                sr6 = (s_now / r) ** 6
                fm = 24 * (2 * sr6 * sr6 - sr6) / r            # |F| of WCA, eps = kT
                g = (fm / r)[:, None] * d
                np.add.at(F, pairs[:, 0], -g); np.add.at(F, pairs[:, 1], g)
        nrm = np.linalg.norm(F, axis=1, keepdims=True)
        return F * np.minimum(1.0, a.fmax / np.maximum(nrm, 1e-12))
    warm = int(0.1 * steps)
    t0 = time.time()
    for st in range(steps):
        s_now = sig * min(1.0, 0.2 + 0.8 * st / max(warm, 1)) if repulsive else sig
        X = X + dt * forces(X, s_now) + np.sqrt(2 * dt) * rng.normal(size=X.shape)
        if st >= warm and (st - warm) % a.save_every == 0:
            frames.append(X.copy())
        if st == 999:
            print(f"    {'repulsive' if repulsive else 'ideal'} BD: {(time.time()-t0):.1f} s per 1000 steps "
                  f"-> ~{(time.time()-t0)*steps/1000/60:.0f} min for {steps} steps", flush=True)
    rg = np.array([np.sqrt(((F - F.mean(0)) ** 2).sum(1).mean()) for F in frames])
    inv = np.zeros(n * (n - 1) // 2)
    for F in frames:
        inv += 1 / pdist(F)
    inv /= len(frames)
    rh = n * n / (2 * inv.sum())
    lnk = np.array([[np.sum((F[marks[c]["dbd_last"]] - F[marks[c]["od_first"]]) ** 2) for c in range(4)] for F in frames]).mean()
    ctd = (np.array([[np.sum((F[marks[c]["ctd_last"]] - F[marks[c]["od_last"]]) ** 2) for c in range(4)] for F in frames]).mean()
           if marks[0]["ctd_last"] is not None else np.nan)
    return dict(Rg_nm=float(np.sqrt((rg ** 2).mean())), Rh_nm=float(rh), linker_R2_nm2=float(lnk), ctd_R2_nm2=float(ctd), n_frames=len(frames))

def an_excluded_volume(a, refs, geo, out):
    plt = _plt()
    print(f"  Brownian dynamics, {a.bd_steps} steps each (ideal control, then sigma = {a.sigma} nm repulsion)")
    ideal = brownian(geo, a, False, a.bd_steps, a.seed)
    ev = brownian(geo, a, True, a.bd_steps, a.seed)
    rg, rh, _ = wt_rh(geo, a)
    nL = OD_START - geo["de"]
    exp_lnk = nL * L_RES * a.b
    exp_ctd = geo["nC"] * L_RES * a.b
    alpha2 = ev["linker_R2_nm2"] / ideal["linker_R2_nm2"]
    anchors, nL2, s2 = tether_setup(geo["de"], geo["use"], a.b)
    c_id = ceff_block(assign_integrals(anchors, geo["use"], s2), a.kd_dbd, 1.0)["ceff2_mM"]
    c_ev = ceff_block(assign_integrals(anchors, geo["use"], s2 * alpha2), a.kd_dbd, 1.0)["ceff2_mM"]
    rows = [dict(model="Gaussian MC (analytic chain)", Rg_nm=rg, Rh_nm=rh, D_um2_s=D_from_Rh(rh), linker_R2_nm2=exp_lnk, ctd_R2_nm2=exp_ctd, ceff2_mM=c_id),
            dict(model="BD ideal (check)", **{k: ideal[k] for k in ("Rg_nm", "Rh_nm", "linker_R2_nm2", "ctd_R2_nm2")}, D_um2_s=D_from_Rh(ideal["Rh_nm"])),
            dict(model=f"BD excluded volume (sigma {a.sigma} nm)", **{k: ev[k] for k in ("Rg_nm", "Rh_nm", "linker_R2_nm2", "ctd_R2_nm2")},
                 D_um2_s=D_from_Rh(ev["Rh_nm"]), ceff2_mM=c_ev, linker_swelling_alpha2=alpha2)]
    write_tsv(os.path.join(out, "excluded_volume.tsv"), rows)
    for r in rows:
        print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    fig, axs = plt.subplots(1, 3, figsize=(9, 3))
    labs = ["Gaussian\nMC", "BD\nideal", "BD\nexcl. vol."]
    for ax, key, yl in zip(axs, ["Rg_nm", "Rh_nm", "linker_R2_nm2"], ["Rg (nm)", "Rh (nm)", "linker ⟨R²⟩ (nm²)"]):
        ax.bar(range(3), [r.get(key, np.nan) for r in rows], color=["0.6", "#a9c3e3", "#1f5fa8"])
        ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=7); ax.set_ylabel(yl)
    axs[0].set_title("Excluded volume swells the tetramer", loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "excluded_volume.png"), dpi=200); plt.close(fig)

def an_gillespie(a, refs, geo, out):
    plt = _plt()
    anchors, nL, s2 = tether_setup(geo["de"], geo["use"], a.b)
    Z = Z_from_I(assign_integrals(anchors, geo["use"], s2))
    f = a.f_list[-1]; kon = a.kon; koff = kon * a.kd_dbd; conv = f * NM3_TO_M; T = a.tetramer_nM * 1e-9
    states = list(Z)                                    # () = unbound
    def rates(S):
        out_ = []
        for j in S:
            out_.append((tuple(x for x in S if x != j), koff))
        for j in set(range(4)) - set(S):
            S2 = tuple(sorted(S + (j,)))
            out_.append((S2, 4 * kon * T if not S else kon * conv * Z[S2] / Z[S]))
        return out_
    rng = np.random.default_rng(a.seed)
    tau = dwell_chains(assign_integrals(anchors, geo["use"], s2), [1 / a.kd_dbd] * 4, kon, f)
    print(f"  mean dwell (exact, from fully bound) = {tau:.3g} s at Kd {a.kd_dbd:g} M, f = {f:g}")
    # dwell distribution
    dwells, events = [], 0
    for _ in range(a.n_traj):
        S = (0, 1, 2, 3); t = 0.0
        while S:
            rs = rates(S); tot = sum(r for _, r in rs)
            t += rng.exponential(1 / tot)
            x = rng.random() * tot; acc = 0
            for S2, r in rs:
                acc += r
                if x <= acc: S = S2; break
            events += 1
            if events > a.max_events: break
        if events > a.max_events:
            print(f"  stopped at {a.max_events} events (raise --max-events or lower f / raise Kd)"); break
        dwells.append(t)
    # trace with rebinding from solution
    S = (); t = 0.0; trace_t, trace_m = [0.0], [0]
    t_end = a.trace_time if a.trace_time else 20 * (tau + 1 / (16 * kon * T))
    while t < t_end and len(trace_t) < 2_000_000:
        rs = rates(S); tot = sum(r for _, r in rs)
        t += rng.exponential(1 / tot)
        x = rng.random() * tot; acc = 0
        for S2, r in rs:
            acc += r
            if x <= acc: S = S2; break
        trace_t.append(t); trace_m.append(len(S))
    write_tsv(os.path.join(out, "gillespie_dwells.tsv"), [dict(dwell_s=d) for d in dwells])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[2, 1]))
    axs[0].step(trace_t, trace_m, where="post", lw=0.6, color="#1f5fa8")
    axs[0].set_xlabel("Time (s)"); axs[0].set_ylabel("DBDs bound"); axs[0].set_yticks(range(5))
    axs[0].set_title(f"One tetramer at one response element ({a.tetramer_nM:g} nM)", loc="left")
    if dwells:
        d = np.array(dwells)
        axs[1].hist(d, bins=40, density=True, color="#a9c3e3")
        xs = np.linspace(0, d.max(), 200); axs[1].plot(xs, np.exp(-xs / tau) / tau, color="#1f5fa8", lw=1)
        axs[1].set_xlabel("Dwell time (s)"); axs[1].set_ylabel("Density")
        axs[1].set_title(f"Dwells: mean {d.mean():.3g} s (exact {tau:.3g})", loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "gillespie.png"), dpi=200); plt.close(fig)

def fjc_ends(n, N, b, rng, batch=250000):
    """End-to-end vectors of n freely jointed chains: N rigid rods of length b, independent random directions."""
    out = []
    for s in range(0, n, batch):
        m = min(batch, n - s); e = np.zeros((m, 3))
        for _ in range(N):
            u = rng.normal(size=(m, 3)); e += b * u / np.linalg.norm(u, axis=1, keepdims=True)
        out.append(e)
    return np.vstack(out)

def fjc_chains(m, N, b, rng):
    u = rng.normal(size=(m, N, 3)); u /= np.linalg.norm(u, axis=2, keepdims=True)
    return np.concatenate([np.zeros((m, 1, 3)), np.cumsum(b * u, axis=1)], axis=1)

def gillespie_mean(rate_fn, start, absorbing, n_traj, rng, max_events):
    """Mean and SEM of first-passage times from `start` to `absorbing` for a CTMC given by rate_fn(state) -> [(next, rate)]."""
    times, events = [], 0
    for _ in range(n_traj):
        s, t = start, 0.0
        while s != absorbing:
            rs = rate_fn(s); tot = sum(r for _, r in rs)
            t += rng.exponential(1 / tot)
            x = rng.random() * tot; acc = 0.0
            for s2, r in rs:
                acc += r
                if x <= acc: s = s2; break
            events += 1
            if events > max_events: break
        if events > max_events: break
        times.append(t)
    times = np.array(times)
    return (times.mean(), times.std(ddof=1) / np.sqrt(len(times)), len(times)) if len(times) > 1 else (np.nan, np.nan, len(times))

def an_verify(a, refs, geo, out):
    """Each class calculation in the outline next to a direct simulation of the same model."""
    from scipy.spatial.distance import pdist
    plt = _plt()
    rng = np.random.default_rng(a.seed)
    b = a.b; rows = []
    nL_res = OD_START - geo["de"]; nC_res = geo["nC"]
    NL = max(1, round(nL_res * L_RES / b)); NC = max(1, round(nC_res * L_RES / b))
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4)); axs = axs.ravel()
    # (a) end-to-end distribution of one linker
    e = fjc_ends(a.n_mc, NL, b, rng); R = np.linalg.norm(e, axis=1)
    edges = np.linspace(0, NL * b, 60); c = 0.5 * (edges[1:] + edges[:-1])
    h_, _ = np.histogram(R, edges); p_sim = h_ / (len(R) * np.diff(edges))
    Nb2 = NL * b * b
    p_th = 4 * np.pi * c ** 2 * (3 / (2 * np.pi * Nb2)) ** 1.5 * np.exp(-3 * c ** 2 / (2 * Nb2))
    axs[0].plot(c, p_sim, "o", ms=3, color="#1f5fa8", label="FJC simulation (rods)")
    axs[0].plot(c, p_th, "-", color="0.2", lw=1, label="Gaussian theory")
    axs[0].axvline(NL * b, color="0.6", ls=":", lw=0.8)
    axs[0].set_xlabel("End-to-end distance R (nm)"); axs[0].set_ylabel("P(R) (1/nm)")
    axs[0].set_title(f"(a) Linker, N = {NL} Kuhn segments", loc="left"); axs[0].legend(fontsize=7, frameon=False)
    rows.append(dict(check="linker <R^2> (nm^2)", theory=Nb2, simulation=float((R ** 2).mean())))
    # (b) Rg and Kirkwood Rh vs N
    Ns = [4, 8, 16, 32, 64]; rg_s, rh_s, rg_t, rh_t = [], [], [], []
    for N in Ns:
        X = fjc_chains(a.n_mc_chains, N, b, rng)
        rg_s.append(np.sqrt(((X - X.mean(1, keepdims=True)) ** 2).sum(2).mean()))
        iu = np.triu_indices(N + 1, 1)
        D = np.linalg.norm(X[:, :, None, :] - X[:, None, :, :], axis=3)[:, iu[0], iu[1]]
        n = N + 1
        rh_s.append(n * n / (2 * (1 / D).mean(0).sum()))
        k = (iu[1] - iu[0]).astype(float)
        rh_t.append(n * n / (2 * np.sqrt(6 / (np.pi * k * b * b)).sum()))
        rg_t.append(np.sqrt(N * b * b / 6))
        rows.append(dict(check=f"Rg N={N} (nm)", theory=rg_t[-1], simulation=float(rg_s[-1])))
        rows.append(dict(check=f"Rh Kirkwood N={N} (nm)", theory=rh_t[-1], simulation=float(rh_s[-1])))
    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
    Nf = np.array(Ns, float)
    rg_exact = np.sqrt(b * b * Nf * (Nf + 2) / (6 * (Nf + 1)))
    for r_, v in zip([r for r in rows if r["check"].startswith("Rg")], rg_exact):
        r_["theory_exact_discrete"] = float(v)
    axs[1].loglog(Ns, rg_s, "o", color="#1f5fa8", label="Rg, simulation"); axs[1].loglog(Ns, rg_t, "-", color="#1f5fa8", lw=1, label="Rg = b√(N/6)  (large N)")
    axs[1].loglog(Ns, rg_exact, ":", color="#1f5fa8", lw=1.2, label="Rg² = b²N(N+2)/6(N+1)  (exact)")
    axs[1].loglog(Ns, rh_s, "s", color="#c26a00", label="Rh (Kirkwood), simulation"); axs[1].loglog(Ns, rh_t, "-", color="#c26a00", lw=1, label="Rh, Gaussian ⟨1/r⟩")
    axs[1].xaxis.set_major_locator(FixedLocator(Ns)); axs[1].xaxis.set_major_formatter(FixedFormatter([str(n) for n in Ns]))
    axs[1].xaxis.set_minor_formatter(NullFormatter())
    yt = [0.5, 1, 2, 3]; axs[1].yaxis.set_major_locator(FixedLocator(yt)); axs[1].yaxis.set_major_formatter(FixedFormatter([str(y) for y in yt]))
    axs[1].yaxis.set_minor_formatter(NullFormatter())
    axs[1].set_xlabel("Kuhn segments N"); axs[1].set_ylabel("Radius (nm)")
    axs[1].set_title("(b) Rg = b√(N/6); Kirkwood Rh", loc="left"); axs[1].legend(fontsize=7, frameon=False)
    # (c) Ceff for the 2nd DBD: shell formula vs brute force
    h = float(np.mean(pdist(geo["use"].u_lnk)))
    u = rng.normal(size=(a.n_mc, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    end = fjc_ends(a.n_mc, NL, b, rng) + h * u + fjc_ends(a.n_mc, NL, b, rng)
    r = np.linalg.norm(end, axis=1)
    edges = np.linspace(0.2, 14, 50); c = 0.5 * (edges[1:] + edges[:-1])
    hh, _ = np.histogram(r, edges)
    dens = hh / (len(r) * 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3))
    s2 = 2 * NL * b * b / 3
    th = (np.exp(-(c - h) ** 2 / (2 * s2)) - np.exp(-(c + h) ** 2 / (2 * s2))) / (np.sqrt(2 * np.pi * s2) * 4 * np.pi * c * h)
    axs[2].plot(c, dens * NM3_TO_M * 1e3, "o", ms=3, color="#1f5fa8", label="simulation: linker + hub + linker")
    axs[2].plot(c, th * NM3_TO_M * 1e3, "-", color="0.2", lw=1, label="shell formula (outline)")
    anchors, _ = geo["use"].anchors(geo["de"]); r01 = float(np.linalg.norm(anchors[0] - anchors[1]))
    axs[2].axvline(r01, color="#c26a00", ls="--", lw=0.8)
    axs[2].set_xlabel("Distance between DBD attachment points r (nm)"); axs[2].set_ylabel("Ceff (mM)")
    axs[2].set_title(f"(c) 2nd DBD Ceff (hub h = {h:.1f} nm; dashed = 3KMD)", loc="left"); axs[2].legend(fontsize=7, frameon=False)
    i = int(np.argmin(np.abs(c - r01)))
    rows.append(dict(check=f"2nd-DBD Ceff at r={c[i]:.2f} nm (mM)", theory=float(th[i] * NM3_TO_M * 1e3), simulation=float(dens[i] * NM3_TO_M * 1e3)))
    # (d) CTD line-target Ceff vs distance to the DNA axis
    eC = fjc_ends(a.n_mc, NC, b, rng); rho = np.linalg.norm(eC[:, :2], axis=1)
    edges = np.linspace(0, 6, 40); c = 0.5 * (edges[1:] + edges[:-1])
    hh, _ = np.histogram(rho, edges)
    p2 = hh / (len(rho) * np.pi * (edges[1:] ** 2 - edges[:-1] ** 2))
    NbC = NC * b * b
    thd = (3 / (2 * np.pi * NbC)) * np.exp(-3 * c ** 2 / (2 * NbC))
    axs[3].plot(c, p2 / a.w_ctd * NM3_TO_M * 1e3, "o", ms=3, color="#1f5fa8", label="simulation: CTD ends near a line")
    axs[3].plot(c, thd / a.w_ctd * NM3_TO_M * 1e3, "-", color="0.2", lw=1, label="(1/w)(3/2πNb²)exp(−3d²/2Nb²)")
    axs[3].set_xlabel("Hub–DNA axis distance d (nm)"); axs[3].set_ylabel("Ceff of DNA sites (mM)")
    axs[3].set_title(f"(d) CTD line target, N = {NC}", loc="left"); axs[3].legend(fontsize=7, frameon=False)
    j = int(np.argmin(np.abs(c - a.d_ctd)))
    rows.append(dict(check=f"CTD line Ceff at d={c[j]:.2f} nm (mM)", theory=float(thd[j] / a.w_ctd * NM3_TO_M * 1e3), simulation=float(p2[j] / a.w_ctd * NM3_TO_M * 1e3)))
    # (e) CTD residence: exact first passage vs Gillespie
    D3 = D_from_Rh(wt_rh(geo, a)[1]); kesc = D3 * 1e6 / a.delta ** 2
    C = ceff_line_mM(nC_res, b, a.d_ctd, a.w_ctd) * 1e-3
    kds = np.logspace(-3.6, -2.3, 30)
    axs[4].semilogy(kds, [ctd_residence(nC_res, b, a.d_ctd, a.w_ctd, k, a.kon_ctd, D3, a.delta) for k in kds], "-", color="0.2", lw=1, label="exact first-passage time")
    for kd in a.verify_kd_ctd:
        koff = a.kon_ctd * kd
        def rate(j, koff=koff):
            rs = []
            if j < 4: rs.append((j + 1, (4 - j) * a.kon_ctd * C))
            if j > 0: rs.append((j - 1, j * koff))
            if j == 0: rs.append((-1, kesc))
            return rs
        m, se, n = gillespie_mean(rate, 1, -1, a.n_traj, rng, a.max_events)
        axs[4].errorbar([kd], [m], yerr=[se], fmt="o", color="#1f5fa8", ms=4, label="Gillespie" if kd == a.verify_kd_ctd[0] else None)
        rows.append(dict(check=f"CTD residence Kd={kd:g} (s)", theory=ctd_residence(nC_res, b, a.d_ctd, a.w_ctd, kd, a.kon_ctd, D3, a.delta), simulation=m, sem=se, n=n))
    axs[4].set_xscale("log"); axs[4].xaxis.set_minor_formatter(NullFormatter())
    axs[4].set_xlabel("Per-CTD Kd (M)"); axs[4].set_ylabel("Residence on DNA (s)")
    axs[4].set_title("(e) Birth–death CTD chain", loc="left"); axs[4].legend(fontsize=7, frameon=False)
    # (f) tetramer dwell: exact vs Gillespie
    anchors, _, s2t = tether_setup(geo["de"], geo["use"], b)
    I = assign_integrals(anchors, geo["use"], s2t); Z = Z_from_I(I)
    f = a.f_list[-1]; conv = f * NM3_TO_M
    kds = np.logspace(-5.6, -4, 25)
    axs[5].semilogy(kds, [dwell_chains(I, [1 / k] * 4, a.kon, f) for k in kds], "-", color="0.2", lw=1, label="exact first-passage time")
    for kd in a.verify_kd_dbd:
        koff = a.kon * kd
        def rate(S, koff=koff):
            rs = [(tuple(x for x in S if x != j), koff) for j in S]
            for j in set(range(4)) - set(S):
                S2 = tuple(sorted(S + (j,))); rs.append((S2, a.kon * conv * Z[S2] / Z[S]))
            return rs
        m, se, n = gillespie_mean(rate, (0, 1, 2, 3), (), a.n_traj, rng, a.max_events)
        axs[5].errorbar([kd], [m], yerr=[se], fmt="o", color="#1f5fa8", ms=4, label="Gillespie" if kd == a.verify_kd_dbd[0] else None)
        rows.append(dict(check=f"tetramer dwell Kd={kd:g}, f={f:g} (s)", theory=dwell_chains(I, [1 / kd] * 4, a.kon, f), simulation=m, sem=se, n=n))
    axs[5].set_xscale("log"); axs[5].xaxis.set_minor_formatter(NullFormatter())
    axs[5].set_xlabel("Per-DBD Kd (M)"); axs[5].set_ylabel("Tetramer dwell (s)")
    axs[5].set_title(f"(f) 16-state binding model (f = {f:g})", loc="left"); axs[5].legend(fontsize=7, frameon=False)
    fig.suptitle("Class calculations (lines) vs direct simulations (points)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "verify.png"), dpi=200); plt.close(fig)
    for r_ in rows:
        r_["rel_diff"] = (r_["simulation"] - r_["theory"]) / r_["theory"] if r_["theory"] else np.nan
        print(f"   {r_['check']:<40s} theory {r_['theory']:.4g}  sim {r_['simulation']:.4g}  ({100*r_['rel_diff']:+.1f}%)")
    write_tsv(os.path.join(out, "verify.tsv"), rows)

ANALYSES = {"verify": an_verify, "dominant-negative": an_dominant_negative, "search": an_search, "sensitivity": an_sensitivity,
            "spacer": an_spacer, "excluded-volume": an_excluded_volume, "gillespie": an_gillespie}

def cmd_analyze(a):
    os.makedirs(a.out, exist_ok=True)
    refs, geo, row = load_wt(a)
    for name in a.which:
        t0 = time.time(); print(f"== {name}", flush=True)
        ANALYSES[name](a, refs, geo, a.out)
        print(f"   done in {time.time()-t0:.0f} s", flush=True)
    with open(os.path.join(a.out, "parameters.json"), "w") as fh:
        json.dump({k: v for k, v in vars(a).items() if k != "func"}, fh, indent=1, default=str)

def cmd_fetch(a):
    import urllib.request
    os.makedirs(a.refs, exist_ok=True)
    for pid in ("3KMD", "1C26"):
        dest = os.path.join(a.refs, f"{pid}-assembly1.cif")
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}-assembly1.cif", dest); print("saved", dest)

# =================================================================================== CLI
def add_model_args(p):
    p.add_argument("--manifest", default="manifest.tsv"); p.add_argument("--refs", default="refs")
    p.add_argument("--hub", choices=["tetramer", "1c26"], default="tetramer",
                   help="hub geometry: the model's own predicted OD tetramer when confident, else 1C26; or always 1C26")
    p.add_argument("--hub-min-plddt", type=float, default=70.0)
    p.add_argument("--b", type=float, default=0.8, help="Kuhn length of IDRs, nm")
    p.add_argument("--n-samp", type=int, default=300, help="Monte Carlo conformations per model")
    p.add_argument("--seed", type=int, default=2, help="same seed for every model = common random numbers")
    p.add_argument("--kd-dbd", type=float, default=1e-5, help="per-DBD Kd for its quarter-site (M)")
    p.add_argument("--f", type=float, default=1.0, help="orientation factor per tethered step (run)")
    p.add_argument("--d-ctd", type=float, default=3.0, help="hub-DNA axis distance for CTD Ceff, nm")
    p.add_argument("--w-ctd", type=float, default=3.4, help="CTD contact length along DNA, nm")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("manifest"); m.add_argument("base", help="isoform_a_results folder")
    m.add_argument("--list", default=None, help="optional text file of variant folder names")
    m.add_argument("--wt-dir", default=None, help="wild-type folder (default BASE/WT)")
    m.add_argument("--out", default="manifest.tsv"); m.add_argument("--chunk", type=int, default=100)
    r = sp.add_parser("run"); add_model_args(r)
    r.add_argument("--outdir", default="chunks"); r.add_argument("--chunk", type=int, default=100)
    r.add_argument("--task", type=int, default=None, help="chunk number (default $SLURM_ARRAY_TASK_ID)")
    r.add_argument("--skip-hydro", action="store_true"); r.add_argument("--overwrite", action="store_true")
    r.add_argument("--domains", choices=["wt", "detected"], default="wt",
                   help="physics boundaries: WT's for every variant (default; detected ones are still reported) or each model's own")
    g = sp.add_parser("merge"); g.add_argument("--manifest", default="manifest.tsv"); g.add_argument("--outdir", default="chunks")
    g.add_argument("--out", default="results.tsv")
    p = sp.add_parser("plot"); p.add_argument("--results", default="results.tsv"); p.add_argument("--figdir", default="figures")
    p.add_argument("--metrics", nargs="+", default=["mean_plddt", "plddt_dbd", "dbd_end", "tetramer_plddt_od", "tetramer_iptm",
                                                    "dimer_plddt_od", "hub_h_mean_nm", "Rh_nm", "ceff2_mM", "ceff4_mM"])
    z = sp.add_parser("analyze"); add_model_args(z)
    z.add_argument("--which", nargs="+", default=list(ANALYSES), choices=list(ANALYSES))
    z.add_argument("--out", default="analyses")
    z.add_argument("--f-list", type=float, nargs="+", default=[1.0, 0.1, 0.01], help="orientation factors to report")
    z.add_argument("--kon", type=float, default=1e8, help="per-DBD on-rate, 1/M/s")
    z.add_argument("--tetramer-nM", type=float, default=10.0, help="free p53 tetramer concentration for occupancy/traces")
    z.add_argument("--mut-fold", type=float, nargs="+", default=[10, 100, 1e4], help="mutant DBD Kd = WT Kd x fold")
    z.add_argument("--mut-fraction", type=float, default=0.5, help="fraction of chains from the mutant allele")
    z.add_argument("--no-dwell", dest="with_dwell", action="store_false", help="skip dwell times in dominant-negative")
    z.add_argument("--kon-ctd", type=float, default=1e8); z.add_argument("--kd-ctd", type=float, default=1e-4)
    z.add_argument("--delta", type=float, default=3.0, help="escape distance from DNA, nm (k_esc = D/delta^2)")
    z.add_argument("--tau3d", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2], help="mean 3D excursion times (s)")
    z.add_argument("--genome-bp", type=float, default=6.4e9)
    z.add_argument("--max-spacer", type=int, default=20)
    z.add_argument("--bd-steps", type=int, default=600000, help="~6 Rouse times of the 93-residue N-arm")
    z.add_argument("--save-every", type=int, default=3000)
    z.add_argument("--dt", type=float, default=0.001, help="BD time step (units nm^2 / D)")
    z.add_argument("--sigma", type=float, default=0.55, help="bead excluded-volume diameter, nm")
    z.add_argument("--enm-k", type=float, default=20.0); z.add_argument("--enm-cutoff", type=float, default=1.2)
    z.add_argument("--fmax", type=float, default=200.0, help="per-bead force cap (stability)")
    z.add_argument("--n-traj", type=int, default=500); z.add_argument("--max-events", type=int, default=5_000_000)
    z.add_argument("--trace-time", type=float, default=0.0, help="trace length in s (0 = 20 x mean dwell)")
    z.add_argument("--n-mc", type=int, default=400000, help="verify: chains per end-to-end histogram")
    z.add_argument("--n-mc-chains", type=int, default=600, help="verify: full chains per N for Rg/Rh")
    z.add_argument("--verify-kd-ctd", type=float, nargs="+", default=[3e-3, 1.5e-3, 8e-4])
    z.add_argument("--verify-kd-dbd", type=float, nargs="+", default=[1e-4, 3e-5, 1e-5])
    f = sp.add_parser("fetch-refs"); f.add_argument("--refs", default="refs")
    a = ap.parse_args()
    {"manifest": cmd_manifest, "run": cmd_run, "merge": cmd_merge, "plot": cmd_plot, "analyze": cmd_analyze,
     "fetch-refs": cmd_fetch}[a.cmd](a)

if __name__ == "__main__":
    main()
