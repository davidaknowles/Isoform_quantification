"""
Uncertainty of the mouse-brain atlas's differential isoform usage from bootstrap refits (fit.py boot=...), scored
against the Joglekar single-cell long-read truth.

Genes and transcripts as evaluate.py's DIU table (per region x class, genes whose truth isoform fractions differ from
the mean of the region's other classes by gene TV >= DIU_TV with >= DIU_UMI truth UMIs), each truth replicate (M1, M2)
and the pooled truth. For the joint consensus profiles, Δψ (class minus mean of the other classes) of the point fit
and of every bootstrap replicate; the 90% interval is the point estimate plus the replicates' 5% and 95% deviations
from their mean. Per bootstrap set (read weights only, read + library weights):
  coverage    share of transcripts whose truth Δψ lies in the interval
  width       median interval width
  confident   share of genes whose most-changed truth transcript has an interval excluding 0, and the sign agreement
              with the truth among those genes and among the others

Run: python analyses/mouse_brain/boot_diu.py <fit_dir> <boot_dir> <truth.tsv.gz> <ref_dir> [out.tsv]
    boot_dir holds lib_<seed>/ and read_<seed>/ fit directories
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import DIU_TV, DIU_UMI  # noqa: E402

EST = "consensus"


def consensus(tpm_path):
    t = pd.read_csv(tpm_path, sep="\t", index_col=0,
                    usecols=lambda c: c == "Unnamed: 0" or (c.startswith("joint|") and c.endswith("|" + EST)))
    return t[~t.index.str.endswith("-U")]


def diu_values(tpms, truth, gene, rep):
    """{name: tpm} -> long table of Δψ per region x class x transcript: truth dt and each estimate's de."""
    idx = truth.index.intersection(next(iter(tpms.values())).index)
    truth, g = truth.reindex(idx), gene.reindex(idx)
    n_tx = g.groupby(g).transform("size")
    rows = []
    for region in sorted({c.split("|")[0] for c in truth.columns if c.endswith("|all")}):
        classes = [c.split("|")[1] for c in truth.columns if c.endswith("|all") and c.startswith(region + "|")]
        tcol = {c: truth[f"{region}|{c}|{rep}"] for c in classes if f"{region}|{c}|{rep}" in truth}
        classes = [c for c in tcol if all(f"joint|{region}|{c}|{EST}" in t for t in tpms.values())]
        tg = {c: tcol[c].groupby(g).transform("sum") for c in classes}
        tpsi = {c: tcol[c] / tg[c].replace(0, np.nan) for c in classes}
        epsi = {name: {c: (lambda e: e / e.groupby(g).transform("sum").replace(0, np.nan))(
            t[f"joint|{region}|{c}|{EST}"].reindex(idx)) for c in classes} for name, t in tpms.items()}
        for c in classes:
            others = [o for o in classes if o != c]
            deep = {o: tg[o] >= DIU_UMI for o in others}
            n_deep = sum(d.astype(int) for d in deep.values())
            ok = (tg[c] >= DIU_UMI) & (n_deep >= 2) & (n_tx >= 2)
            mt = sum(tpsi[o].where(deep[o], 0.0).fillna(0.0) for o in others) / n_deep.replace(0, np.nan)
            dt = (tpsi[c] - mt)[ok]
            gtv = (0.5 * dt.abs()).groupby(g[ok]).sum()
            sel = g[ok].isin(gtv.index[gtv >= DIU_TV])
            dt = dt[sel]
            out = pd.DataFrame({"region": region, "cell_class": c, "gene": g[ok][sel], "dt": dt})
            for name, ep in epsi.items():
                num = sum(ep[o].where(deep[o], 0.0).fillna(0.0) for o in others)
                cnt = sum(deep[o].astype(float) for o in others)
                out[name] = (ep[c] - num / cnt.replace(0, np.nan)).reindex(dt.index)
            rows.append(out)
    return pd.concat(rows)


def main(fit_dir, boot_dir, truth_path, ref_dir, out=None):
    truth = pd.read_csv(truth_path, sep="\t", index_col=0)
    t2g = pd.read_csv(Path(ref_dir) / "t2g.tsv", sep="\t", header=None, index_col=0)[1]
    tpms = {"point": consensus(Path(fit_dir) / "tpm.tsv.gz")}
    sets = {}
    for d in sorted(Path(boot_dir).glob("*_*")):
        if (d / "tpm.tsv.gz").exists():
            kind = d.name.split("_")[0]
            tpms[d.name] = consensus(d / "tpm.tsv.gz")
            sets.setdefault(kind, []).append(d.name)
    print({k: len(v) for k, v in sets.items()}, flush=True)
    gene = t2g.reindex(tpms["point"].index)
    res, tables = [], []
    for rep in ("all", "M1", "M2"):
        v = diu_values(tpms, truth, gene, rep).dropna(subset=["point"])
        v["truth"] = rep
        tables.append(v)
        for kind, names in sets.items():
            b = v[names].to_numpy()
            dev = b - b.mean(axis=1, keepdims=True)
            lo = v["point"].to_numpy() + np.nanquantile(dev, 0.05, axis=1)
            hi = v["point"].to_numpy() + np.nanquantile(dev, 0.95, axis=1)
            cov = (v.dt >= lo) & (v.dt <= hi)
            top = v.assign(lo=lo, hi=hi, a=v.dt.abs()).sort_values("a").groupby(
                ["region", "cell_class", "gene"]).tail(1)
            conf = (top.lo > 0) | (top.hi < 0)
            agree = np.sign(top.point) == np.sign(top.dt)
            res.append({"truth": rep, "boot": kind, "replicates": len(names), "transcripts": len(v),
                        "coverage": cov.mean(), "width": np.median(hi - lo), "genes": len(top),
                        "confident_share": conf.mean(), "sign_agree_confident": agree[conf].mean(),
                        "sign_agree_other": agree[~conf].mean()})
    r = pd.DataFrame(res)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))
    if out:
        r.to_csv(out, sep="\t", index=False)
        pd.concat(tables).to_csv(str(out).replace(".tsv", "") + "_values.tsv.gz", sep="\t", index=False,
                                 float_format="%.5g")


if __name__ == "__main__":
    main(*sys.argv[1:6])
