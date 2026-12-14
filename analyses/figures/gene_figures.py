"""
Example-gene figures, one per data vignette: isoform structures, long-read and short-read support on the genome, and
isoform fractions (analyses/figures/tracks.py).

  sirv7       SG-NEx HEYA8 replicate 1, SIRV7 (SIRV Set 1 mix E2): ONT direct cDNA reads, Illumina fragments, and
              within-gene fractions of the truth, JOLI with long reads alone and JOLI with short + long reads (replicate
              means). SIRV7 is where short reads improve isoform fractions most on SIRV E2 after SIRV6 (gene TV 0.145 to
              0.088 over three replicates); on other SIRV genes they help less or not at all (paper, Fig. 1).

Writes figures/<name>.pdf / .png / .tsv.

  bin1        mouse brain atlas, Bin1 in cortex: ENCODE PacBio reads, Smart-seq short reads per class, isoform
              fractions of the Joglekar reference, JOLI and bulk long reads alone.
  pfn2        human brain atlas, PFN2: ENCODE DLPFC PacBio reads, SMART-seq v4 short reads per class, fractions of
              the Hardwick reference, JOLI and bulk long reads alone.
  stxbp1      same-cell IGVF B6J cortex nuclei, Stxbp1: ONT molecules and Parse short reads per cell type, fractions
              of long reads alone and JOLI at 5% long-read training and long reads at 90% (reference).
The atlas and same-cell vignettes read their reads from a cache (<JOLI>/figure_cache/<figure>/) written by the extract
step, which scans the large read files (run it as a batch job).

Run: ~/venv/joli/bin/python analyses/figures/gene_figures.py [extract] [name ...]
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from plotnine import element_text, labs, scale_fill_manual, theme
from plotnine.composition import Stack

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
        pc = letter(T.sr_panel({"": (cov, junc)}, cx, PUB, ylab="Illumina fragments", label=T.alt_junctions(exons, txs),
                               xlab="Exons to scale, introns shortened (minus strand, 3' end on the left)"), "c")
        pd_ = letter(T.fraction_panel(fr, txs, colors, PUB) + scale_fill_manual(values=SRC_COL), "d")
        return pa / pb / pc / pd_
    save(build, fr, "figS1_sirv7", WIDTH, 8.4)


# ------------------------------------------------------------------ atlas and same-cell vignettes (cached reads)

CACHE = J / "figure_cache"
SRC3 = {"Reference": DARK, "Bulk long reads alone": "#9dc8f7", "JOLI": BLUE}


def show_isoforms(fr, txs, min_frac=0.05, max_n=6):
    """Isoforms with at least min_frac of the gene in some source and group, largest first (at most max_n)."""
    m = fr.groupby("transcript").fraction.max().reindex(txs).fillna(0)
    return list(m[m >= min_frac].sort_values(ascending=False).index[:max_n])


def tx_labels(gtf, txs):
    """transcript_id -> transcript_name from a GTF."""
    out = {}
    with open(gtf) as fh:
        for line in fh:
            if "\ttranscript\t" not in line:
                continue
            m = re.search(r'transcript_id "([^"]+)"', line)
            if m and m.group(1) in txs:
                out[m.group(1)] = re.search(r'transcript_name "([^"]+)"', line).group(1)
    return out


def extract_atlas(name, gene, gtf, lr_files, sr_groups, fasta):
    """Cache long-read alignments (PAF) and short-read fragments (per class, summed over groups) for one gene."""
    d = CACHE / name
    d.mkdir(parents=True, exist_ok=True)
    exons = T.gene_exons(gtf, gene)
    txs = sorted(exons.transcript.unique())
    exons.to_csv(d / "exons.tsv", sep="\t", index=False)
    parts = []
    for f in lr_files:
        a = T.lr_alignments_paf(f, txs)
        parts.append(a.assign(library=Path(f).name.split(".")[0]))
        print(f"{name}: {f.name}: {a.read.nunique()} reads", flush=True)
    pd.concat(parts).to_csv(d / "lr.tsv.gz", sep="\t", index=False)
    for cls, groups in sr_groups.items():
        fr = []
        for gdir in groups:
            x = T.sr_fragments(gdir / "fragments.tsv.gz", gdir / "refs.txt", txs)
            fr.append(x.assign(group=gdir.name))
            print(f"{name}: {gdir.name}: {len(x)} fragments", flush=True)
        pd.concat(fr).to_csv(d / f"sr_{cls}.tsv.gz", sep="\t", index=False)


CLASS_LABEL = {"neuron": "Neurons", "oligodendrocyte": "Oligodendrocytes", "astrocyte": "Astrocytes",
               "microglia": "Microglia", "glutamatergic": "Glutamatergic", "GABAergic": "GABAergic"}


def atlas_figure(name, gene, gtf, fractions, classes, lr_label, sr_label, title, h=10.5):
    d = CACHE / name
    exons = pd.read_csv(d / "exons.tsv", sep="\t")
    txs = sorted(exons.transcript.unique())
    tm = T.TxMap(exons)
    show = show_isoforms(fractions, txs)
    lab = tx_labels(gtf, set(txs))
    colors = T.colors_for(show, ISO)
    ex = exons[exons.transcript.isin(show)]
    cx = T.Compress(ex)
    reads = T.assign_reads(pd.read_csv(d / "lr.tsv.gz", sep="\t"))
    tracks = {}
    for cls in classes:
        fr = pd.read_csv(d / f"sr_{cls}.tsv.gz", sep="\t")
        tracks[CLASS_LABEL[cls]] = T.coverage(tm, fr, int(ex.start.min()), int(ex.end.max()))
    f = fractions[fractions.transcript.isin(show)].copy()
    f["group"] = pd.Categorical(f.group.map(CLASS_LABEL), categories=[CLASS_LABEL[c] for c in classes])
    strand = exons.strand.iloc[0]
    xl = "Exons to scale, introns shortened" + (" (minus strand, 3' end on the left)" if strand == "-" else "")

    def build():
        pa = letter(T.structure_panel(ex, show, colors, cx, PUB, labels=lab) + labs(subtitle=title), "a")
        pb = letter(T.lr_panel(reads, tm, colors, cx, PUB, n_max=60, ylab=lr_label), "b")
        pc = letter(T.sr_panel(tracks, cx, PUB, ylab=sr_label, xlab=xl, label=T.alt_junctions(ex, show), panel_h=h / 3 - 0.5), "c")
        pd_ = letter(T.fraction_panel(f, show, colors, PUB, labels=lab) + scale_fill_manual(values=SRC3)
                     + theme(axis_text_x=element_text(size=6.5, angle=30, ha="right")), "d")
        return Stack([Stack([pa, pb]), pc, pd_])
    save(build, f, name, WIDTH, h)


def class_fractions(fit, truth, gene_txs, classes):
    """Within-gene fractions per class: reference (mean over the truth table's per-sample columns Cortex|<class>|<id>),
    JOLI (joint|Cortex|<class>) and bulk long reads alone (LR_bulk|Cortex)."""
    tpm = pd.read_csv(fit, sep="\t", index_col=0).reindex(gene_txs).fillna(0)
    tr = pd.read_csv(truth, sep="\t", index_col=0).reindex(gene_txs).fillna(0)

    def norm(x):
        return x / x.sum() if x.sum() > 0 else x * np.nan
    rows = []
    for c in classes:
        reps = [norm(tr[col]) for col in tr.columns if col.startswith(f"Cortex|{c}|") and not col.endswith("|all")]
        ref = pd.concat(reps, axis=1).mean(axis=1)
        for src, x in [("Reference", ref), ("JOLI", norm(tpm[f"joint|Cortex|{c}"])),
                       ("Bulk long reads alone", norm(tpm["LR_bulk|Cortex"]))]:
            for tx, v in x.items():
                rows.append({"group": c, "source": src, "transcript": tx, "fraction": v})
    out = pd.DataFrame(rows)
    out["source"] = pd.Categorical(out.source, categories=list(SRC3))
    return out


def bin1(extract=False):
    gtf = J / "ref/gencodeM37/basic.gtf"
    classes = ["neuron", "oligodendrocyte", "astrocyte", "microglia"]
    if extract:
        files = pd.read_csv(J / "mouse_brain/lr/files.tsv", sep="\t")
        acc = files[files.tissue == "Cortex"].accession
        paf = sorted([J / f"mouse_brain/lr/minimap2/{a}.paf.gz" for a in acc], key=lambda p: -p.stat().st_size)[:3]
        S = J / "mouse_brain_allen/sr"
        sr = {"neuron": [S / "Cortex_neuron_Allen_Glut", S / "Cortex_neuron_Allen_GABA"],
              "oligodendrocyte": [S / "Cortex_oligodendrocyte_3m", S / "Cortex_oligodendrocyte_18m"],
              "astrocyte": [S / "Cortex_astrocyte_3m", S / "Cortex_astrocyte_18m"],
              "microglia": [S / "Cortex_microglia_3m", S / "Cortex_microglia_18m"]}
        extract_atlas("figS3_bin1", "Bin1", gtf, paf, sr, None)
        return
    exons = pd.read_csv(CACHE / "figS3_bin1/exons.tsv", sep="\t")
    fr = class_fractions(J / "mouse_brain_allen/fit_srw0.3/tpm.tsv.gz", J / "mouse_brain/truth_joglekar_p56.tsv.gz",
                         sorted(exons.transcript.unique()), classes)
    atlas_figure("figS3_bin1", "Bin1", gtf, fr, classes, "ENCODE cortex\nPacBio reads", "Smart-seq short reads",
                 "Bin1, mouse cortex: isoforms with at least 5% of the gene in some class")


def human(gene, name, extract=False):
    gtf = J / "ref/gencode49/basic.gtf"
    classes = ["glutamatergic", "GABAergic", "oligodendrocyte", "astrocyte"]
    if extract:
        paf = sorted((J / "human_brain/lr/minimap2").glob("*.paf.gz"), key=lambda p: -p.stat().st_size)[:3]
        S = J / "human_brain_frontal/sr"
        sr = {"glutamatergic": [S / "Cortex_glutamatergic_IT", S / "Cortex_glutamatergic_L6_CT"],
              "GABAergic": [S / "Cortex_GABAergic_PVALB", S / "Cortex_GABAergic_SST"],
              "oligodendrocyte": [S / "Cortex_oligodendrocyte_all"], "astrocyte": [S / "Cortex_astrocyte_all"]}
        extract_atlas(name, gene, gtf, paf, sr, None)
        return
    exons = pd.read_csv(CACHE / name / "exons.tsv", sep="\t")
    fr = class_fractions(J / "human_brain_frontal/fit_srw0.3/tpm.tsv.gz", J / "hardwick/truth_hardwick_pb_ont.tsv.gz",
                         sorted(exons.transcript.unique()), classes)
    atlas_figure(name, gene, gtf, fr, classes, "ENCODE DLPFC\nPacBio reads", "SMART-seq v4 short reads",
                 f"{gene}, human cortex: isoforms with at least 5% of the gene in some class")


def samecell(gene, name, extract=False):
    """Same-cell IGVF B6J cortex nuclei: ONT molecules and Parse short reads per cell type; fractions from long reads
    alone at 5% training, JOLI with short reads at 5%, and long reads alone at 90% (reference)."""
    import json
    from joli.paf import read_fasta_lengths
    from joli.rad import decode_2bit, load_rad_dump
    gtf = J / "ref/gencodeM37/basic.gtf"
    D = J / "igvf_13H"
    types = ["L2/3_IT_CTX", "Astro", "Oligo"]
    pretty = {"L2/3_IT_CTX": "L2/3 IT neurons", "Astro": "Astrocytes", "Oligo": "Oligodendrocytes"}
    d = CACHE / name
    if extract:
        d.mkdir(parents=True, exist_ok=True)
        exons = T.gene_exons(gtf, gene)
        txs = sorted(exons.transcript.unique())
        exons.to_csv(d / "exons.tsv", sep="\t", index=False)
        names, _ = read_fasta_lengths(J / "ref/gencodeM37/spliceu.fa")
        idx = {i: t for i, t in enumerate(names) if t in set(txs)}
        cell_names = np.array((D / "molecules/cells.txt").read_text().split())
        ct = pd.read_csv(D / "celltypist.tsv", sep="\t").set_index("cell")["cell_type"]
        z = np.load(D / "molecules/alignments.npz")
        sel = np.isin(z["tx_idx"], list(idx))
        lr = pd.DataFrame({"read": z["mol"][sel], "cell": cell_names[z["cell"][sel]], "tx": [idx[i] for i in z["tx_idx"][sel]],
                           "tstart": z["tstart"][sel], "tend": z["tend"][sel], "AS": -z["as_gap"][sel]})
        lr["group"] = lr.cell.map(ct)
        lr.to_csv(d / "lr.tsv.gz", sep="\t", index=False)
        dump = load_rad_dump(D / "sr_quant/rad_dump")
        ridx = {i: t for i, t in enumerate(dump["refs"]) if t in set(txs)}
        a = np.flatnonzero(np.isin(np.asarray(dump["aln_ref"]), list(ridx)))
        reads = dump["aln_read"][a]
        bc = decode_2bit(np.asarray(dump["read_bc"])[reads], dump["meta"]["cblen"])
        bmap = pd.read_csv(D / "sr_barcodes.tsv", sep="\t").set_index("barcode")["cell"]
        sr = pd.DataFrame({"fragment": reads, "tx": [ridx[i] for i in np.asarray(dump["aln_ref"])[a]],
                           "start": np.asarray(dump["aln_start"])[a],
                           "length": np.asarray(dump["aln_end"])[a] - np.asarray(dump["aln_start"])[a],
                           "cell": bmap.reindex(bc).to_numpy()})
        sr["group"] = sr.cell.map(ct)
        sr.dropna(subset=["group"]).drop_duplicates("fragment").to_csv(d / "sr.tsv.gz", sep="\t", index=False)
        print(f"{name}: {lr.read.nunique()} long-read molecules, {sr.fragment.nunique()} short reads", flush=True)
        return
    exons = pd.read_csv(d / "exons.tsv", sep="\t")
    txs = sorted(exons.transcript.unique())
    a5 = pd.read_csv(D / "heldout_sw/train_0.05/tpm.tsv.gz", sep="\t", index_col=0).reindex(txs).fillna(0)
    a90 = pd.read_csv(D / "heldout_sw/train_0.9/tpm.tsv.gz", sep="\t", index_col=0).reindex(txs).fillna(0)
    src = {"Long reads, 90% (reference)": DARK, "Long reads alone, 5%": "#9dc8f7", "JOLI, 5% long + short reads": BLUE}
    rows = []
    for c in types:
        for s_, x in [("Long reads, 90% (reference)", a90[f"LR|{c}"]), ("Long reads alone, 5%", a5[f"LR_design_ct0.5|{c}@LR"]),
                      ("JOLI, 5% long + short reads", a5[f"joint_dgene_ct0.5|{c}@LR"])]:
            for tx, v in (x / max(x.sum(), 1e-12)).items():
                rows.append({"group": c, "source": s_, "transcript": tx, "fraction": v})
    fr = pd.DataFrame(rows)
    fr["source"] = pd.Categorical(fr.source, categories=list(src))
    show = show_isoforms(fr, txs)
    lab = tx_labels(gtf, set(txs))
    colors = T.colors_for(show, ISO)
    ex = exons[exons.transcript.isin(show)]
    cx = T.Compress(ex)
    tm = T.TxMap(exons)
    lr = pd.read_csv(d / "lr.tsv.gz", sep="\t")
    lr = lr[lr.group.isin(types)]
    reads = T.assign_reads(lr)
    reads["group"] = pd.Categorical(reads.group.map(pretty), categories=[pretty[t] for t in types])
    reads = reads.sort_values("group")
    sr = pd.read_csv(d / "sr.tsv.gz", sep="\t")
    tracks = {pretty[c]: T.coverage(tm, sr[sr.group == c], int(ex.start.min()), int(ex.end.max())) for c in types}
    f = fr[fr.transcript.isin(show)].copy()
    f["group"] = pd.Categorical(f.group.map(pretty), categories=[pretty[t] for t in types])
    strand = exons.strand.iloc[0]
    xl = "Exons to scale, introns shortened" + (" (minus strand, 3' end on the left)" if strand == "-" else "")

    def build():
        pa = letter(T.structure_panel(ex, show, colors, cx, PUB, labels=lab)
                    + labs(subtitle=f"{gene}, mouse cortex nuclei (B6J): isoforms with at least 5% of the gene"), "a")
        pb = letter(T.lr_panel(reads, tm, colors, cx, PUB, n_max=35, ylab="ONT molecules"), "b")
        pc = letter(T.sr_panel(tracks, cx, PUB, min_frac=0.1, min_count=3, ylab="Parse short reads", xlab=xl,
                               label=T.alt_junctions(ex, show), panel_h=10.5 / 3 - 0.5), "c")
        pd_ = letter(T.fraction_panel(f, show, colors, PUB, labels=lab) + scale_fill_manual(values=src)
                     + theme(axis_text_x=element_text(size=6.5, angle=30, ha="right")), "d")
        return Stack([Stack([pa, pb]), pc, pd_])
    save(build, f, name, WIDTH, 10.5)


# Same-cell gene choice: among genes with at least 30 TPM in L2/3 IT neurons, astrocytes and oligodendrocytes,
# differential isoform use between two of them (TV > 0.3), JOLI at 5% within TV 0.25 of the 90% reference in all three
# and mean TV gain over long reads alone > 0.1, Stxbp1 is a well-known neuronal gene whose isoforms differ by one exon.
# Human gene choice: the isoform with the largest neuron - glia difference in the Hardwick reference (|delta psi| > 0.3)
# where JOLI's delta psi is within 0.15 of it, gene at least 5 TPM in every class; PFN2 (isoforms that differ in the
# acceptor of the last exon) is the most expressed gene among these with few isoforms. NF1 (exon 23a) was tried first but the DLPFC long reads
# cover mostly its 3' end.
VIGNETTES = {"sirv7": sirv7, "bin1": bin1, "pfn2": lambda extract=False: human("PFN2", "figS4_pfn2", extract),
             "stxbp1": lambda extract=False: samecell("Stxbp1", "figS2_stxbp1", extract)}

if __name__ == "__main__":
    args = sys.argv[1:]
    extract = "extract" in args
    names = [a for a in args if a != "extract"] or list(VIGNETTES)
    for name in names:
        VIGNETTES[name](extract=True) if extract and name != "sirv7" else VIGNETTES[name]()
