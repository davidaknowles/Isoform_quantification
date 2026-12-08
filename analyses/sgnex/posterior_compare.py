"""
Posterior families and priors for within-gene isoform fractions on SG-NEx spike-ins (joli.posterior).

For one replicate: the long-read fit (ONT direct cDNA, AnchoredTruncationModel, score weights; readend_variants.py
anch+asD5) and the joint fit (SR fragments + both ONT protocols, each with its own read-end model), bias models
fitted by fit_bias. For every spike-in gene with >= 2 isoforms, the gene's one-gene ECs at the fitted bias weights
give a gene problem, and each method draws within-gene fractions:
    prior Dirichlet(1):        mcmc (reference), laplace, advi, bootstrap
    prior logistic normal s=3: mcmc (reference), laplace, advi
    long reads only:           vb_dir (mean-field Dirichlet on read shares) and its reference mcmc_phi (MCMC with the
                               same Dirichlet(1) prior on read shares)
Gene problems are conditional on the fit's other transcripts (joli.posterior), so the joint fit's shared gene totals
are kept.
Writes {out_dir}/{cell}_rep{rep}_posterior.tsv.gz: model, prior, method, gene, transcript, truth psi, mean, sd, q05,
q95 of the transcript's within-gene fraction.

With "problems" as a fifth argument, only the gene problems of both fits are saved, to
{out_dir}/{cell}_rep{rep}_problems.pkl ({model: {gene: problem}}, libraries of the joint fit: 0 SR, 1 direct cDNA,
2 PCR cDNA), with the true within-gene fractions; the calibration experiments (posterior_calibrate.py) start from them.

Run: python analyses/sgnex/posterior_compare.py <cell> <rep> <sgnex_dir> <out_dir> [problems]
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readend_variants import lr_library  # noqa: E402

from joli import posterior as P  # noqa: E402
from joli.joint import JointEM  # noqa: E402
from joli.lr_bias import FragmentModel, fit_bias  # noqa: E402
from joli.paf import read_fasta_lengths, read_paf  # noqa: E402
from joli.salmon_io import library_from_fragments, read_fragments  # noqa: E402

MIXES = {"H9": ["sirv4"], "HEYA8": ["sequinA_v2", "sirv_E2"]}
VARIANT = "anch+asD5"
PRIORS = {"dirichlet": ("dirichlet", 1.0), "logistic_normal": ("lognormal", 3.0)}


def summarise(draws, model, prior, method, gene, tx_names, truth):
    q05, q95 = np.nanquantile(draws, [0.05, 0.95], axis=0)
    return pd.DataFrame({"model": model, "prior": prior, "method": method, "gene": gene, "transcript": tx_names,
                         "truth": truth, "mean": draws.mean(axis=0), "sd": draws.std(axis=0), "q05": q05, "q95": q95})


def main(cell, rep, sgnex_dir, out_dir, mode="compare"):
    d, out = Path(sgnex_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{cell}_rep{rep}"
    names, tx_len = read_fasta_lengths(d / "ref" / "hg38_sequins_SIRV_ERCCs_longSIRVs_cdna.fa")
    names = np.asarray(names)
    truth = pd.read_csv(d / "ref" / "spikein_truth.tsv", sep="\t")
    truth = truth[truth["mix"].isin(MIXES[cell])].set_index("transcript")
    gene_of = pd.Series(names).map(truth["gene"]).fillna("").to_numpy()   # "" for non-spike-in targets
    sizes = truth.groupby("gene").size()
    genes = [g for g in sizes.index[sizes >= 2]]
    psi_true = truth["rel_molarity"] / truth.groupby("gene")["rel_molarity"].transform("sum")

    # fits
    libs_lr, models_lr = [], []
    for proto in ["directcDNA", "cDNA"]:
        raw = read_paf(d / "minimap2" / f"{stem}_{proto}.paf.gz")
        lib, model, _ = lr_library({}, raw, proto, names, tx_len, VARIANT)
        libs_lr.append(lib)
        models_lr.append(model)
        del raw
    t0 = time.time()
    em_lr = JointEM([libs_lr[0]], units=[0])
    res_lr = fit_bias(em_lr, trunc={0: models_lr[0]}, n_outer=8)
    print(f"LR fit {time.time() - t0:.0f} s", flush=True)
    fdir = d / "sr_fragments" / f"{stem}_Illumina"
    frag_init = FragmentModel(tx_len)
    frags = read_fragments(fdir / "fragments.tsv.gz", fdir / "refs.txt", names)
    srf = library_from_fragments("SR:frag", frags, names, tx_len, frag_init)
    del frags
    em_j = JointEM([srf] + libs_lr, units=[0, 0, 0])
    fm = FragmentModel(tx_len)
    fm.pf = frag_init.pf.copy()
    t0 = time.time()
    # the long-read models were updated by the LR fit; the joint fit refits them from there
    res_j = fit_bias(em_j, trunc={1: models_lr[0], 2: models_lr[1]}, frag={0: fm}, n_outer=8)
    print(f"joint fit {time.time() - t0:.0f} s", flush=True)

    if mode == "problems":
        probs = {model: P.gene_problems(em, gene_of, genes, theta=res.theta[0])
                 for model, em, res in [("LR", em_lr, res_lr), ("SR+LR", em_j, res_j)]}
        for pr in probs.values():
            for g, prob in pr.items():
                prob["names"] = names[prob["tx"]]
                prob["truth"] = psi_true.reindex(prob["names"]).to_numpy()
        pd.to_pickle(probs, out / f"{stem}_problems.pkl")
        return
    rows = []
    for model, em, res in [("LR", em_lr, res_lr), ("SR+LR", em_j, res_j)]:
        probs = P.gene_problems(em, gene_of, genes, theta=res.theta[0])
        for g, prob in probs.items():
            tx = prob["tx"]
            tnames = names[tx]
            tp = psi_true.reindex(tnames).to_numpy()
            libs = prob["libs"]
            t0 = time.time()
            for pname, prior in PRIORS.items():
                for mname, fn in [("mcmc", P.mcmc), ("laplace", P.laplace), ("advi", P.advi)]:
                    rows.append(summarise(fn(libs, prior), model, pname, mname, g, tnames, tp))
                if pname == "dirichlet":
                    rows.append(summarise(P.bootstrap(libs, prior), model, pname, "bootstrap", g, tnames, tp))
            if model == "LR":
                b = libs[0][2]
                rs = [(libs[0][0], libs[0][1] / b, np.ones_like(b))]      # factorised read-share problem
                m = P.mcmc(rs, ("dirichlet", 1.0)) / b
                rows.append(summarise(m / m.sum(axis=1, keepdims=True), model, "dirichlet_reads", "mcmc", g, tnames, tp))
                rows.append(summarise(P.vb_dir(libs, 1.0), model, "dirichlet_reads", "vb_dir", g, tnames, tp))
            print(f"{model} {g}: {len(tx)} isoforms, {sum(len(lib[0]) for lib in libs)} ECs ({time.time() - t0:.0f} s)",
                  flush=True)
    pd.concat(rows, ignore_index=True).to_csv(out / f"{stem}_posterior.tsv.gz", sep="\t", index=False,
                                              float_format="%.5g")


if __name__ == "__main__":
    main(*sys.argv[1:6])
