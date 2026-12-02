"""
Single-nucleus long-read reference for the human-brain atlas from the Hardwick et al. 2022 PacBio SnISOr-Seq nuclei
(frontal cortex, donors FCtx1 -> M1 and FCtx2 -> M2), in the format of analyses/mouse_brain/truth.py so that
mouse_brain/evaluate.py scores human fits unchanged.

Cell classes from hardwick_labels.py (short-read CellTypist Adult_Human_MTG for FCtx1, a long-read classifier trained
on FCtx1 for FCtx2), as the Allen classes of make_groups.py. Per donor x class, the molecules (one read per cell and UMI,
kinnex_parse/molecules.py combine) are fitted by long reads alone (JointEM, one unit, AnchoredTruncationModel with
the uniform component on unspliced targets, poly(dT) rates and alignment-score weights as the atlas fits); the truth
counts are the fitted molecule shares of spliced transcripts times the group's molecules. The capture (whole-exome
probes) changes gene coverage more than within-gene isoform fractions, which are what evaluate.py scores.

Writes <out.tsv.gz>: transcripts x "Cortex|<class>|<M1|M2>" and "Cortex|<class>|all" (sum), and <out>.groups.tsv
(group, nuclei, molecules).

With several molecule directories (PacBio and ONT, same cells and labels), each donor x class is one unit fitted to
all its libraries jointly, each library with its own read-end model; molecules are summed over platforms (ONT UMIs are
deduplicated exactly, so ONT UMI errors leave some duplicates counted as molecules).

Run: python analyses/human_brain/hardwick_truth.py <hardwick_dir>[,<hardwick_dir>/ont_quant] <ref_dir> <out.tsv.gz>
"""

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
def main(hdirs, ref_dir, out):
    """hdirs: comma-separated molecule directories (PacBio, then optionally ONT) with the same cells.tsv and labels."""
    dirs, ref = [Path(d) for d in hdirs.split(",")], Path(ref_dir)
    names, tx_len = read_fasta_lengths(ref / "spliceu.fa")
    names = np.asarray(names)
    unspliced = np.char.endswith(names.astype(str), "-U")
    cells = pd.read_csv(dirs[0] / "cells.tsv", sep="\t")
    order = pd.unique(cells["cell"])
    donor = cells.drop_duplicates("cell").set_index("cell")["donor"].reindex(order)
    cls = pd.read_csv(dirs[0] / "labels.tsv", sep="\t").set_index("cell")["cell_class"].reindex(order)
    print(pd.crosstab(cls.fillna("unlabelled"), donor).to_string(), flush=True)
    group = np.array([f"{c}|{DONOR[d]}" if isinstance(c, str) else "none" for c, d in zip(cls, donor)], dtype=object)
    rates_b = primer_rates("poly(dT)", tx_len, 0, unspliced, kappa=KAPPA0)
    groups = sorted(set(group) - {"none"})
    model = AnchoredTruncationModel(tx_len, uniform=unspliced)
    libs, n_mol = [], pd.Series(0, index=groups)
    for d in dirs:
        if not (pd.unique(pd.read_csv(d / "cells.tsv", sep="\t")["cell"]) == order).all():
            raise ValueError(f"{d}: cells.tsv differs from {dirs[0]}")
        z = np.load(d / "molecules" / "alignments.npz")
        aln = pd.DataFrame({"read": z["mol"], "cell": z["cell"], "tx_idx": z["tx_idx"], "start": z["tstart"],
                            "end": z["tend"], "tlen": z["tlen"], "as_gap": z["as_gap"]})
        aln = aln[group[aln["cell"].to_numpy()] != "none"]
        libs.append(libraries_from_molecules(aln, group, names, {g: rates_b for g in groups}, model=model,
                                             platform="long"))
        n_mol = n_mol.add(aln.groupby(group[aln["cell"].to_numpy()])["read"].nunique(), fill_value=0)
        del aln, z
    n_nuc = pd.Series(group).value_counts()
    cols, rows = {}, []
    for g in groups:
        gl = [lb[g] for lb in libs if g in lb]
        em = JointEM(gl, units=[0] * len(gl))
        res = fit_bias(em, trunc={i: AnchoredTruncationModel(tx_len, uniform=unspliced) for i in range(len(gl))},
                       n_outer=8)
        share = res.theta[0] * rates_b
        share = np.where(unspliced, 0.0, share / share.sum())
        c, rep = g.split("|")
        cols[f"Cortex|{c}|{rep}"] = share * n_mol[g]
        rows.append({"group": g, "nuclei": int(n_nuc[g]), "molecules": int(n_mol[g]), "libraries": len(gl),
                     "n_iter": res.n_iter})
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
