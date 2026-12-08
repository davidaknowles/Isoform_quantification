"""
Summary of posterior_compare.py outputs.

  vs MCMC     per model, prior and approximation: median ratio of the posterior SD of within-gene fractions to the
              MCMC SD under the same prior, and median absolute difference of posterior means (transcripts of genes
              with >= 2 isoforms; vb_dir against MCMC with its Dirichlet prior on read shares).
  vs truth    coverage of the true fraction by the 90% interval [q05, q95] and the median interval width, by spike-in
              mix (sirv4 = H9, SIRV E2 and sequins = HEYA8).
  SR effect   median ratio of joint (SR+LR) to long-read interval widths per transcript (MCMC, each prior).

Run: python analyses/sgnex/posterior_summary.py <posterior_dir> [out_prefix]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(pdir, out_prefix=None):
    parts = []
    for f in sorted(Path(pdir).glob("*_posterior.tsv.gz")):
        cell, rep = f.name.split("_")[:2]
        parts.append(pd.read_csv(f, sep="\t").assign(cell=cell, rep=rep))
    d = pd.concat(parts, ignore_index=True)
    d["mix"] = np.where(d.cell == "H9", "SIRV-4", np.where(d.gene.str.startswith("SIRV"), "SIRV E2", "sequins"))
    d["width"] = d.q95 - d.q05
    d["covered"] = (d.truth >= d.q05) & (d.truth <= d.q95)
    key = ["model", "prior", "cell", "rep", "gene", "transcript"]
    ref = d[d.method == "mcmc"].set_index(key)[["mean", "sd"]]
    a = d[d.method != "mcmc"].join(ref, on=key, rsuffix="_mcmc")
    vs = a.assign(sd_ratio=a.sd / a.sd_mcmc.replace(0, np.nan), mean_diff=(a["mean"] - a.mean_mcmc).abs()) \
        .groupby(["model", "prior", "method"])[["sd_ratio", "mean_diff"]].median().round(3)
    pd.set_option("display.width", 200)
    print("approximation vs MCMC (same prior): median SD ratio, median |mean difference|")
    print(vs.to_string())
    cal = d.groupby(["model", "prior", "method", "mix"]).agg(coverage=("covered", "mean"),
                                                            width=("width", "median")).round(3)
    print("\n90% interval coverage of the true fraction, and median width")
    print(cal.unstack("mix").to_string())
    m = d[d.method == "mcmc"].pivot_table(index=["prior", "cell", "rep", "gene", "transcript"], columns="model",
                                         values="width")
    m = m.dropna()
    sr = (m["SR+LR"] / m["LR"]).groupby(level="prior").median().round(3)
    print("\nMCMC interval width, joint / long reads alone (median over transcripts)")
    print(sr.to_string())
    if out_prefix:
        vs.to_csv(f"{out_prefix}_vs_mcmc.tsv", sep="\t")
        cal.to_csv(f"{out_prefix}_calibration.tsv", sep="\t")


if __name__ == "__main__":
    main(*sys.argv[1:3])
