"""
Single-nucleus long-read reference for the human-brain atlas from the Hardwick et al. 2022 PacBio SnISOr-Seq nuclei
(frontal cortex, donors FCtx1 -> M1 and FCtx2 -> M2), in the format of analyses/mouse_brain/truth.py so that
mouse_brain/evaluate.py scores human fits unchanged.

Cell classes from CellTypist Adult_Human_MTG supertypes (hardwick_run.sh combine; majority voting) mapped to the Allen
subclasses and classes of make_groups.py. Per donor x class, the molecules (one read per cell and UMI,
kinnex_parse/molecules.py combine) are fitted by long reads alone (JointEM, one unit, AnchoredTruncationModel with
the uniform component on unspliced targets, poly(dT) rates and alignment-score weights as the atlas fits); the truth
counts are the fitted molecule shares of spliced transcripts times the group's molecules. The capture (whole-exome
probes) changes gene coverage more than within-gene isoform fractions, which are what evaluate.py scores.

Writes <out.tsv.gz>: transcripts x "Cortex|<class>|<M1|M2>" and "Cortex|<class>|all" (sum), and <out>.groups.tsv
(group, nuclei, molecules).

Run: python analyses/human_brain/hardwick_truth.py <hardwick_dir> <ref_dir> <out.tsv.gz>
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from joli.alevin import primer_rates
from joli.joint import JointEM
from joli.lr_bias import AnchoredTruncationModel, fit_bias
from joli.paf import read_fasta_lengths
from joli.rad import libraries_from_molecules

KAPPA0 = np.exp(-8.6)
DONOR = {"FCtx1": "M1", "FCtx2": "M2"}
SUBCLASS = [(r"^L2/3_IT|^L6_IT_\d|^L5_IT", "IT"), (r"^L4_IT", "L4 IT"), (r"^L6_IT_Car3", "L5/6 IT Car3"),
            (r"^L5/6_NP", "L5/6 NP"), (r"^L5_ET", "L5 ET"), (r"^L6_CT", "L6 CT"), (r"^L6b", "L6b"),
            (r"^Vip|^Sncg", "VIP"), (r"^Pvalb|^Chandelier", "PVALB"), (r"^Sst", "SST"), (r"^Lamp5", "LAMP5"),
            (r"^Pax6", "PAX6"), (r"^Oligo", "oligodendrocyte"), (r"^Astro", "astrocyte"), (r"^OPC", "OPC"),
            (r"^Micro", "microglia"), (r"^Endo|^VLMC|^Pericyte|^SMC", "endothelial")]
GLUT = {"IT", "L4 IT", "L5/6 IT Car3", "L5/6 NP", "L5 ET", "L6 CT", "L6b"}
GABA = {"VIP", "PVALB", "SST", "LAMP5", "PAX6"}


def cell_class(supertype):
    for pat, s in SUBCLASS:
        if re.search(pat, supertype):
            return "glutamatergic" if s in GLUT else "GABAergic" if s in GABA else s
    return None


def main(hdir, ref_dir, out):
    hdir, ref = Path(hdir), Path(ref_dir)
    names, tx_len = read_fasta_lengths(ref / "spliceu.fa")
    names = np.asarray(names)
    unspliced = np.char.endswith(names.astype(str), "-U")
    cells = pd.read_csv(hdir / "cells.tsv", sep="\t")
    order = pd.unique(cells["cell"])
    donor = cells.drop_duplicates("cell").set_index("cell")["donor"].reindex(order)
    lab = pd.read_csv(hdir / "celltypist.tsv", sep="\t").set_index("cell")["cell_type"]
    cls = lab.reindex(order).map(lambda s: cell_class(s) if isinstance(s, str) else None)
    print(pd.crosstab(cls.fillna("unlabelled"), donor).to_string(), flush=True)
    group = np.array([f"{c}|{DONOR[d]}" if isinstance(c, str) else "none" for c, d in zip(cls, donor)], dtype=object)

    z = np.load(hdir / "molecules" / "alignments.npz")
    aln = pd.DataFrame({"read": z["mol"], "cell": z["cell"], "tx_idx": z["tx_idx"], "start": z["tstart"],
                        "end": z["tend"], "tlen": z["tlen"], "as_gap": z["as_gap"]})
    aln = aln[group[aln["cell"].to_numpy()] != "none"]
    rates_b = primer_rates("poly(dT)", tx_len, 0, unspliced, kappa=KAPPA0)
    groups = sorted(set(group) - {"none"})
    model = AnchoredTruncationModel(tx_len, uniform=unspliced)
    libs = libraries_from_molecules(aln, group, names, {g: rates_b for g in groups}, model=model, platform="long")
    n_mol = aln.groupby(group[aln["cell"].to_numpy()])["read"].nunique()
    n_nuc = pd.Series(group).value_counts()
    cols, rows = {}, []
    for g in groups:
        em = JointEM([libs[g]], units=[0])
        tm = AnchoredTruncationModel(tx_len, uniform=unspliced)
        res = fit_bias(em, trunc={0: tm}, n_outer=8)
        share = res.theta[0] * rates_b
        share = np.where(unspliced, 0.0, share / share.sum())
        c, rep = g.split("|")
        cols[f"Cortex|{c}|{rep}"] = share * n_mol[g]
        rows.append({"group": g, "nuclei": int(n_nuc[g]), "molecules": int(n_mol[g]), "n_iter": res.n_iter})
        print(rows[-1], flush=True)
    df = pd.DataFrame(cols, index=names)
    df = df[~unspliced]
    for c in sorted({k.split("|")[1] for k in cols}):
        df[f"Cortex|{c}|all"] = df[[k for k in df.columns if k.startswith(f"Cortex|{c}|M")]].sum(axis=1)
    df = df[(df > 0).any(axis=1)]
    df.to_csv(out, sep="\t", float_format="%.4g")
    pd.DataFrame(rows).to_csv(str(out).replace(".tsv.gz", "") + ".groups.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
