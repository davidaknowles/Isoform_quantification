"""
Example-gene figures, one per data vignette: isoform structures, long-read and short-read support on the genome, and
isoform fractions (analyses/figures/tracks.py).

  sirv7       SG-NEx HEYA8 replicate 1, SIRV7 (SIRV Set 1 mix E2): ONT direct cDNA reads, Illumina fragments, and
              within-gene fractions of the truth, JOLI with long reads alone and JOLI with short + long reads (replicate
              means). SIRV7 is where short reads improve isoform fractions most on SIRV E2 after SIRV6 (gene TV 0.145 to
              0.088 over three replicates); on other SIRV genes they help less or not at all (paper, Fig. 1).

Writes figures/<name>.pdf / .png / .tsv.

Run: ~/venv/joli/bin/python analyses/figures/gene_figures.py [name ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from plotnine import labs, scale_fill_manual, theme

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracks as T  # noqa: E402
from make_figures import BLUE, DARK, PUB, WIDTH, letter  # noqa: E402

J = Path("/gpfs/commons/groups/knowles_lab/daknowles/JOLI")
OUT = Path(__file__).resolve().parents[2] / "figures"
ISO = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SRC_COL = {"Truth": DARK, "JOLI, long reads": "#9dc8f7", "JOLI, short + long reads": BLUE}


def save(build, df, name, w, h):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        (build() & theme(figure_size=(w, h))).save(OUT / f"{name}.{ext}", **kw)
    df.to_csv(OUT / f"{name}.tsv", sep="\t", index=False)


def sirv7():
    S = J / "sgnex"
    gene = "SIRV7"
    exons = T.gene_exons(S / "ref/hg38_sequins_SIRV_ERCCs_longSIRVs_v5_reformatted.gtf", gene)
    txs = sorted(exons.transcript.unique())
    tm = T.TxMap(exons)
    lo, hi = tm.lo, tm.hi
    colors = T.colors_for(txs, ISO)
    truth = pd.read_csv(S / "ref/spikein_truth.tsv", sep="\t")
    t = truth[truth["mix"] == "sirv_E2"].set_index("transcript").reindex(txs)
    rows = [{"source": "Truth", "transcript": tx, "fraction": f} for tx, f in
            zip(txs, t.rel_molarity / t.rel_molarity.sum())]
    for src, d, col in [("JOLI, long reads", "readend", "directcDNA+anch+asD5"),
                        ("JOLI, short + long reads", "readend2", "SRfrag+allLR+anch+asD5")]:
        fr = []
        for rep in (1, 2, 3):
            x = pd.read_csv(S / d / f"HEYA8_rep{rep}_tpm.tsv.gz", sep="\t", index_col=0)[col].reindex(txs).fillna(0)
            fr.append(x / x.sum())
        for tx, f in pd.concat(fr, axis=1).mean(axis=1).items():
            rows.append({"source": src, "transcript": tx, "fraction": f})
    fr = pd.DataFrame(rows)
    tv = {src: 0.5 * np.abs(fr[fr.source == src].set_index("transcript").fraction
                            - fr[fr.source == "Truth"].set_index("transcript").fraction).sum()
          for src in ("JOLI, long reads", "JOLI, short + long reads")}
    fr["group"] = (f"SIRV E2, HEYA8, mean of 3 replicates; TV to truth {tv['JOLI, long reads']:.3f} (long reads), "
                   f"{tv['JOLI, short + long reads']:.3f} (short + long)")
    fr["source"] = pd.Categorical(fr.source, categories=list(SRC_COL))

    aln = T.lr_alignments_paf(S / "minimap2/HEYA8_rep1_directcDNA.paf.gz", txs)
    reads = T.assign_reads(aln)
    frags = T.sr_fragments(S / "sr_fragments/HEYA8_rep1_Illumina/fragments.tsv.gz",
                           S / "sr_fragments/HEYA8_rep1_Illumina/refs.txt", txs)
    cov, junc = T.coverage(tm, frags, lo, hi)
    print(f"{gene}: {reads.read.nunique()} long reads ({(reads.label == 'ambiguous').mean():.2f} ambiguous), "
          f"{len(frags)} fragments", flush=True)

    cx = T.Compress(exons)

    def build():
        pa = letter(T.structure_panel(exons, txs, colors, cx, PUB) + labs(subtitle=f"{gene} isoforms"), "a")
        pb = letter(T.lr_panel(reads, tm, colors, cx, PUB, n_max=70, ylab="ONT direct cDNA reads"), "b")
        pc = letter(T.sr_panel(cov, junc, cx, PUB, ylab="Illumina fragments",
                               xlab="Exons to scale, introns shortened (minus strand, 3' end on the left)"), "c")
        pd_ = letter(T.fraction_panel(fr, txs, colors, PUB) + scale_fill_manual(values=SRC_COL), "d")
        return pa / pb / pc / pd_
    save(build, fr, "fig5_sirv7", WIDTH, 8.4)


VIGNETTES = {"sirv7": sirv7}

if __name__ == "__main__":
    for name in sys.argv[1:] or VIGNETTES:
        VIGNETTES[name]()
