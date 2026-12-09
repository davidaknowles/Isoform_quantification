"""
Calibrating joint SR + LR posteriors on SG-NEx spike-ins (gene problems from posterior_compare.py ... problems).

Settings (logistic-normal Laplace posteriors, Dirichlet(1) prior on the shared within-gene fractions):
  LR                  long reads alone (ONT direct cDNA)
  temper_w            joint fit with the short-read likelihood raised to the power w (counts times w): a power
                      posterior; w = 1 is the plain joint posterior
  hier_tau            hierarchical logistic normal: each library (SR, direct cDNA, PCR cDNA) has its own within-gene
                      logits eta + delta_l, delta_l ~ N(0, tau^2); the shared profile's posterior
  hier_eb             tau chosen per replicate by the Laplace evidence summed over its genes (grid TAUS)
  hiert_tau, hiert_eb the same with Student-t deviations (NU degrees of freedom): heavy tails for the few transcripts
                      (near-zero isoforms) on which libraries disagree by many log units
Per setting and spike-in mix: replicate calibration (median over replicate pairs and transcripts of |mean_i −
mean_j| / sqrt(sd_i^2 + sd_j^2); 0.67 for a calibrated posterior and replicates differing by read sampling only),
coverage of the true fraction by the 90% interval, median interval width, and gene TV of the posterior mean against
the truth (median over genes).

Writes <posterior_dir>/calibration_settings.tsv (per transcript), calibration_evidence.tsv (Laplace evidence per
gene, deviation family and tau) and prints the summary.

Run: python analyses/sgnex/posterior_calibrate.py <posterior_dir>
"""

import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from joli import posterior as P

PRIOR = ("dirichlet", 1.0)
WEIGHTS = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
TAUS = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0]
NU = 3.0
DEVS = {"hier": None, "hiert": NU}


def row(draws, setting, cell, rep, g, prob):
    q05, q95 = np.quantile(draws, [0.05, 0.95], axis=0)
    return pd.DataFrame({"setting": setting, "cell": cell, "rep": rep, "gene": g, "transcript": prob["names"],
                         "truth": prob["truth"], "mean": draws.mean(0), "sd": draws.std(0), "q05": q05, "q95": q95})


def main(pdir):
    pdir = Path(pdir)
    rows, ev = [], []
    for f in sorted(pdir.glob("*_problems.pkl")):
        cell, rep = f.name.split("_")[:2]
        probs = pd.read_pickle(f)
        for g, prob in probs["LR"].items():
            rows.append(row(P.laplace(prob["libs"], PRIOR), "LR", cell, rep, g, prob))
        for g, prob in probs["SR+LR"].items():
            libs, lib = prob["libs"], prob["lib"]
            for w in WEIGHTS:
                wts = [w if li == 0 else 1.0 for li in lib]
                rows.append(row(P.laplace(libs, PRIOR, weights=wts), f"temper_{w:g}", cell, rep, g, prob))
            if len(libs) < 2:
                continue
            for dev, nu in DEVS.items():
                for tau in TAUS:
                    d, e = P.hier_laplace(libs, PRIOR, tau, return_evidence=True, nu=nu)
                    rows.append(row(d, f"{dev}_{tau:g}", cell, rep, g, prob))
                    ev.append({"dev": dev, "cell": cell, "rep": rep, "gene": g, "tau": tau, "evidence": e})
        print(f.name, flush=True)
    r = pd.concat(rows, ignore_index=True)
    ev = pd.DataFrame(ev)
    ev.to_csv(pdir / "calibration_evidence.tsv", sep="\t", index=False, float_format="%.10g")
    best = ev.groupby(["dev", "cell", "rep", "tau"]).evidence.sum().reset_index()
    print("evidence by tau (summed over genes):\n" + best.pivot_table(index=["dev", "cell", "rep"], columns="tau",
                                                                    values="evidence").round(0).to_string())
    best = best.loc[best.groupby(["dev", "cell", "rep"]).evidence.idxmax()]
    print("tau chosen by evidence per replicate:\n" + best[["dev", "cell", "rep", "tau"]].to_string(index=False))
    eb = [r[(r.setting == f"{dv}_{t:g}") & (r.cell == c) & (r.rep == rp)].assign(setting=f"{dv}_eb")
          for dv, c, rp, t in best[["dev", "cell", "rep", "tau"]].itertuples(index=False)]
    r = pd.concat([r] + eb, ignore_index=True)
    r["mix"] = np.where(r.cell == "H9", "SIRV-4", np.where(r.gene.str.startswith("SIRV"), "SIRV E2", "sequins"))
    r.to_csv(pdir / "calibration_settings.tsv", sep="\t", index=False, float_format="%.5g")

    out = []
    for (s, mix), d in r.groupby(["setting", "mix"]):
        w = d.pivot_table(index=["cell", "gene", "transcript"], columns="rep", values=["mean", "sd"])
        z = []
        for i, j in permutations(sorted(d.rep.unique()), 2):
            if ("mean", i) in w and ("mean", j) in w:
                z.append((np.abs(w[("mean", i)] - w[("mean", j)]) / np.sqrt(w[("sd", i)] ** 2 + w[("sd", j)] ** 2)).to_numpy())
        z = np.concatenate(z) if z else np.array([np.nan])
        psi = d.assign(err=(d["mean"] - d.truth).abs() / 2).groupby(["cell", "rep", "gene"]).err.sum()
        out.append({"setting": s, "mix": mix, "replicate_z": np.nanmedian(z),
                    "coverage": ((d.truth >= d.q05) & (d.truth <= d.q95)).mean(),
                    "width": (d.q95 - d.q05).median(), "gene_tv": psi.median()})
    o = pd.DataFrame(out)
    order = ["LR"] + [f"temper_{w:g}" for w in WEIGHTS] + [f"{dv}_{t:g}" for dv in DEVS for t in TAUS] + \
        [f"{dv}_eb" for dv in DEVS]
    o["setting"] = pd.Categorical(o.setting, categories=order)
    pd.set_option("display.width", 220)
    print(o.pivot_table(index="setting", columns="mix", values=["replicate_z", "coverage", "width", "gene_tv"],
                        observed=True).round(3).to_string())
    o.to_csv(pdir / "calibration_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
