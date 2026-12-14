"""
Gene track figures: isoform structures, isoform fractions per condition, long-read and short-read support, on one
genomic axis (plotnine).

Read support is read from transcriptome alignments and projected to the genome through each transcript's exons:
long reads (minimap2 PAF, or molecule alignments) are drawn one per row as their genomic blocks, coloured by the
isoform with the best alignment score (grey when several isoforms tie); short-read fragments (salmon mappings, one
alignment per fragment) give coverage and the junctions between consecutive genomic blocks of a fragment (a fragment
whose mates do not reach a junction still spans it, so junction counts are fragment spans, as a sashimi plot of
inserts).

Functions:
  gene_exons(gtf, gene)                    exons of a gene's transcripts (by gene_id or gene_name)
  TxMap(exons).blocks(tx, a, b)             genomic blocks of transcript positions [a, b) (0-based, 5' to 3')
  lr_alignments_paf(paf, transcripts)       PAF rows on the transcripts: read, tx, tstart, tend, AS
  assign_reads(aln)                         one row per read: best transcript, or "ambiguous" for ties
  sr_fragments(fragments, refs, transcripts)  one alignment per fragment: fragment, tx, start, length
  coverage(txmap, frags, lo, hi)            per-base coverage and junction counts over [lo, hi]
  structure_panel, fraction_panel, lr_panel, sr_panel   plotnine panels sharing the genomic x limits
"""

import gzip
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from plotnine import (geom_blank, aes, element_blank, element_text, facet_grid, geom_col, geom_line, geom_path, geom_rect,
                      geom_ribbon, geom_segment, geom_text, ggplot, guides, labs, position_dodge, scale_color_manual,
                      scale_fill_manual, scale_x_continuous, scale_y_continuous, theme)

AMBIG = "#bdbdbd"


# ------------------------------------------------------------------ annotation

def gene_exons(gtf, gene):
    """DataFrame of exons (transcript, start, end 1-based inclusive, strand, chrom) for gene_id or gene_name `gene`."""
    pat_id, pat_name = f'gene_id "{gene}"', f'gene_name "{gene}"'
    rows = []
    opener = gzip.open if str(gtf).endswith(".gz") else open
    with opener(gtf, "rt") as fh:
        for line in fh:
            if (pat_id not in line and pat_name not in line) or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if f[2] != "exon":
                continue
            tx = re.search(r'transcript_id "([^"]+)"', f[8]).group(1)
            rows.append({"transcript": tx, "chrom": f[0], "start": int(f[3]), "end": int(f[4]), "strand": f[6]})
    if not rows:
        raise ValueError(f"{gene} not in {gtf}")
    return pd.DataFrame(rows)


class TxMap:
    """Transcript-to-genome coordinates from exons (5' to 3' transcript order on either strand)."""

    def __init__(self, exons):
        self.ex = {}
        for tx, d in exons.groupby("transcript"):
            d = d.sort_values("start", ascending=d.strand.iloc[0] == "+")
            self.ex[tx] = (d.strand.iloc[0], d[["start", "end"]].to_numpy())
        self.lo, self.hi = int(exons.start.min()), int(exons.end.max())

    def length(self, tx):
        return int((self.ex[tx][1][:, 1] - self.ex[tx][1][:, 0] + 1).sum())

    def blocks(self, tx, a, b):
        """Genomic (start, end) blocks, 1-based inclusive, of transcript positions [a, b)."""
        strand, ex = self.ex[tx]
        out, pos = [], 0
        for s, e in ex:
            n = e - s + 1
            lo, hi = max(a, pos), min(b, pos + n)
            if lo < hi:
                if strand == "+":
                    out.append((s + lo - pos, s + hi - pos - 1))
                else:
                    out.append((e - (hi - pos) + 1, e - (lo - pos)))
            pos += n
        return sorted(out)


class Compress:
    """
    Genomic x positions with introns shortened: exonic intervals (union over transcripts) keep their length, each gap
    between them becomes `gap` bases wide (default 3% of the exonic total, at least 30). Callable on arrays.
    """

    def __init__(self, exons, gap=None):
        iv = exons[["start", "end"]].sort_values("start").to_numpy()
        merged = [list(iv[0])]
        for a, b in iv[1:]:
            if a <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        self.iv = np.array(merged, dtype=float)
        exonic = (self.iv[:, 1] - self.iv[:, 0] + 1).sum()
        self.gap = gap if gap is not None else max(30.0, 0.03 * exonic)
        # breakpoints: genomic -> compressed, piecewise linear
        gx, cx, c = [], [], 0.0
        for i, (a, b) in enumerate(self.iv):
            if i:
                c += self.gap
            gx += [a, b]
            cx += [c, c + (b - a)]
            c += b - a
        self.gx, self.cx = np.array(gx), np.array(cx)
        self.lo, self.hi = 0.0, c

    def __call__(self, x):
        return np.interp(np.asarray(x, dtype=float), self.gx, self.cx)


# ------------------------------------------------------------------ reads

def lr_alignments_paf(paf, transcripts):
    """Alignments of a minimap2 PAF (gzipped) to the given transcripts: read, tx, tstart, tend, AS."""
    names = set(transcripts)
    pat = "|".join(re.escape(t) for t in names)
    cmd = f"zcat {paf} | grep -P '\\t({pat})\\t'"
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    rows = []
    for line in res.stdout.splitlines():
        f = line.split("\t")
        if f[5] not in names:
            continue
        as_ = next((int(x[5:]) for x in f[12:] if x.startswith("AS:i:")), 0)
        rows.append({"read": f[0], "tx": f[5], "tstart": int(f[7]), "tend": int(f[8]), "AS": as_, "strand": f[4]})
    return pd.DataFrame(rows, columns=["read", "tx", "tstart", "tend", "AS", "strand"])


def assign_reads(aln):
    """Per read, the alignment with the best score; label = its transcript, or 'ambiguous' if several tie."""
    best = aln.groupby("read").AS.transform("max")
    top = aln[aln.AS == best]
    n = top.groupby("read").tx.transform("nunique")
    one = top.drop_duplicates("read").copy()
    one["label"] = np.where(n.loc[one.index] > 1, "ambiguous", one.tx)
    return one


def sr_fragments(fragments, refs, transcripts):
    """Salmon fragment mappings (fragment, @SQ index, start, length, AS) on the transcripts, one per fragment."""
    ref_names = Path(refs).read_text().split()
    idx = {i: t for i, t in enumerate(ref_names) if t in set(transcripts)}
    keys = "|".join(str(i) for i in idx)
    cmd = f"zcat {fragments} | awk -F'\\t' 'BEGIN{{split(\"{keys}\", k, \"|\"); for (i in k) want[k[i]] = 1}} ($2 in want)'"
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    d = pd.DataFrame([l.split("\t") for l in res.stdout.splitlines()], columns=["fragment", "ref", "start", "length", "AS"])
    if d.empty:
        return pd.DataFrame(columns=["fragment", "tx", "start", "length"])
    d = d.astype({"ref": int, "start": int, "length": int})
    d["tx"] = d.ref.map(idx)
    return d.drop_duplicates("fragment")[["fragment", "tx", "start", "length"]]


def coverage(txmap, frags, lo, hi):
    """(coverage over lo..hi as a DataFrame pos, depth; junctions DataFrame donor, acceptor, count)."""
    cov = np.zeros(hi - lo + 1)
    junc = {}
    for tx, s, n in zip(frags.tx, frags.start, frags.length):
        bl = txmap.blocks(tx, s, s + n)
        for a, b in bl:
            a2, b2 = max(a, lo), min(b, hi)
            if a2 <= b2:
                cov[a2 - lo:b2 - lo + 1] += 1
        for (a1, b1), (a2, b2) in zip(bl[:-1], bl[1:]):
            junc[(b1, a2)] = junc.get((b1, a2), 0) + 1
    c = pd.DataFrame({"pos": np.arange(lo, hi + 1), "depth": cov})
    j = pd.DataFrame([{"donor": a, "acceptor": b, "count": n} for (a, b), n in junc.items()],
                     columns=["donor", "acceptor", "count"])
    return c, j


def alt_junctions(exons, transcripts):
    """Annotated introns (exon end, next exon start) that some transcript spans without containing: the alternative
    junctions among `transcripts`."""
    intr, span = {}, {}
    for tx, d in exons[exons.transcript.isin(transcripts)].groupby("transcript"):
        e = d.sort_values("start")[["start", "end"]].to_numpy()
        intr[tx] = {(int(a[1]), int(b[0])) for a, b in zip(e[:-1], e[1:])}
        span[tx] = (e[0, 0], e[-1, 1])
    alljs = set().union(*intr.values()) if intr else set()
    return {j for j in alljs if any(span[t][0] < j[0] and j[1] < span[t][1] and j not in intr[t] for t in intr)}


# ------------------------------------------------------------------ panels

def colors_for(isoforms, palette):
    return {t: palette[i % len(palette)] for i, t in enumerate(isoforms)}


def xscale(lo, hi):
    pad = 0.01 * (hi - lo)
    return scale_x_continuous(limits=(lo - pad, hi + pad), breaks=[])


def few_pos(lim):
    """Two or three nice ticks from 0 to the top of the coverage range (none below 0)."""
    top = lim[1]
    if top <= 0:
        return [0]
    step = 10 ** np.floor(np.log10(top / 2))
    for m in (1, 2, 2.5, 5, 10):
        if top / (m * step) <= 2:
            step = m * step
            break
    return list(np.arange(0, top + 1e-9, step))


def compact(v):
    return f"{v / 1e6:.1f}M" if v >= 1e6 else (f"{v / 1e3:.0f}k" if v >= 1e4 else f"{v:,.0f}")


def structure_panel(exons, order, colors, cx, base, labels=None):
    """Isoform structures: one row per transcript (order top to bottom), exons as boxes, introns as lines."""
    lo, hi = cx.lo, cx.hi
    ex = exons[exons.transcript.isin(order)].copy()
    ex["start"], ex["end"] = cx(ex.start), cx(ex.end)
    ypos = {t: len(order) - i for i, t in enumerate(order)}
    ex["y"] = ex.transcript.map(ypos)
    span = ex.groupby("transcript").agg(s=("start", "min"), e=("end", "max")).reset_index()
    span["y"] = span.transcript.map(ypos)
    lab = labels or {t: t for t in order}
    return (ggplot()
            + geom_segment(span, aes(x="s", xend="e", y="y", yend="y"), color="black", size=0.4)
            + geom_rect(ex, aes(xmin="start", xmax="end", ymin="y - 0.32", ymax="y + 0.32", fill="transcript"),
                        color="black", size=0.2)
            + scale_fill_manual(values=colors) + guides(fill=False)
            + scale_y_continuous(breaks=[ypos[t] for t in order], labels=[lab[t] for t in order], expand=(0, 0.6))
            + xscale(lo, hi) + labs(x="", y="") + base
            + theme(axis_ticks_major_x=element_blank(), axis_line_x=element_blank(), panel_grid_major=element_blank()))


def fraction_panel(fr, order, colors, base, labels=None):
    """Isoform fractions: fr has columns group, source, transcript, fraction; bars per transcript, facets by group."""
    d = fr[fr.transcript.isin(order)].copy()
    lab = labels or {t: t for t in order}
    d["transcript"] = pd.Categorical(d.transcript.map(lab), categories=[lab[t] for t in order])
    return (ggplot(d, aes("transcript", "fraction", fill="source"))
            + geom_col(position=position_dodge(width=0.8), width=0.75)
            + facet_grid(". ~ group")
            + scale_y_continuous(limits=(0, 1), breaks=[0, 0.5, 1])
            + labs(x="", y="Fraction of gene") + base + theme(axis_text_x=element_text(size=7)))


OTHER = "#8c8c8c"


def lr_panel(reads, txmap, colors, cx, base, n_max=60, seed=0, ylab="Long reads"):
    """
    Long reads as genomic blocks joined by thin lines, one per row, sorted by isoform and start. With a `group`
    column, one facet row per group (each sampled to n_max reads). Labels not in `colors` (other isoforms) are
    drawn in dark grey, 'ambiguous' in light grey.
    """
    rng = np.random.default_rng(seed)
    r0 = reads.copy()
    if "group" not in r0:
        r0["group"] = ""
    r0["label"] = np.where(r0.label.isin(list(colors)) | (r0.label == "ambiguous"), r0.label, "other")
    blocks, lines = [], []
    for grp, r in r0.groupby("group", sort=False):
        if len(r) > n_max:
            parts = []
            for lab, d in r.groupby("label"):
                k = max(2, int(round(n_max * len(d) / len(r))))
                parts.append(d.iloc[rng.permutation(len(d))[:k]])
            r = pd.concat(parts)
        rank = {lab: i for i, lab in enumerate(list(colors) + ["other", "ambiguous"])}
        r = r.assign(o=r.label.map(rank)).sort_values(["o", "tstart"]).reset_index(drop=True)
        for i, row in r.iterrows():
            bl = txmap.blocks(row.tx, row.tstart, row.tend)
            if not bl:
                continue
            y = len(r) - i
            lines.append({"group": grp, "x": cx(bl[0][0]), "xend": cx(bl[-1][1]), "y": y, "label": row.label})
            for a, b in bl:
                blocks.append({"group": grp, "xmin": cx(a), "xmax": cx(b), "ymin": y - 0.38, "ymax": y + 0.38,
                               "label": row.label})
    B, L = pd.DataFrame(blocks), pd.DataFrame(lines)
    order = list(pd.unique(r0.group))
    for d in (B, L):
        d["group"] = pd.Categorical(d.group, categories=order)
    cols = dict(colors, ambiguous=AMBIG, other=OTHER)
    p = (ggplot()
         + geom_segment(L, aes(x="x", xend="xend", y="y", yend="y", color="label"), size=0.15)
         + geom_rect(B, aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax", fill="label"))
         + scale_fill_manual(values=cols) + scale_color_manual(values=cols) + guides(fill=False, color=False)
         + scale_y_continuous(breaks=[]) + xscale(cx.lo, cx.hi) + labs(x="", y=ylab) + base
         + theme(axis_ticks_major_x=element_blank(), panel_grid_major=element_blank()))
    if len(order) > 1 or order[0]:
        p = p + facet_grid("group ~ .", scales="free_y") + theme(strip_text_y=element_text(angle=0, ha="left"))
    return p


def sr_panel(tracks, cx, base, min_frac=0.02, min_count=1, color="#4d4d4d", ylab="Short-read\ncoverage", xlab="",
             label=None, panel_h=2.0):
    """
    Coverage areas with junction arcs (half ellipses, height ~ count, alternating above and below the track as in
    sashimi plots), junctions with at least min_frac of the group's largest count, labelled in compact numbers.
    tracks: {group: (coverage DataFrame pos, depth; junctions DataFrame donor, acceptor, count)}; one facet row per
    group when there are several (free y scales). label: set of (donor, acceptor) junctions to label with counts
    (default all drawn). panel_h: approximate height of the whole panel in inches, used to keep count labels apart.
    """
    covs, arcs, labs_ = [], [], []
    for grp, (cov, junc) in tracks.items():
        c = cov.assign(x=cx(cov.pos), group=grp)
        # at most ~800 points per track (maximum depth per bin) to keep vector output small
        step = (cx.hi - cx.lo) / 800
        if step > 1:
            c = (c.assign(b=np.floor((c.x - cx.lo) / step)).groupby("b", as_index=False)
                 .agg(x=("x", "mean"), depth=("depth", "max"), pos=("pos", "first"))).assign(group=grp)
        covs.append(c)
        ymax = c.depth.max() if len(c) and c.depth.max() > 0 else 1
        depth_at = cov.set_index("pos").depth
        if len(junc):
            top = junc["count"].max()
            j = junc[(junc["count"] >= min_frac * top) & (junc["count"] >= min_count)].sort_values("donor")
            for k, (a0, b0, n) in enumerate(j[["donor", "acceptor", "count"]].itertuples(index=False)):
                a, b = float(cx(a0)), float(cx(b0))
                h = ymax * (0.12 + 0.35 * n / top)
                t = np.linspace(0, np.pi, 40)
                up = k % 2 == 0
                # upper arcs leave the coverage at the donor's last and the acceptor's first exonic base; lower arcs
                # hang from zero
                ya, yb = (float(depth_at.get(a0, 0.0)), float(depth_at.get(b0, 0.0))) if up else (0.0, 0.0)
                sgn = 1 if up else -1
                chord = ya + (yb - ya) * (1 - np.cos(t)) / 2
                arcs.append(pd.DataFrame({"x": (a + b) / 2 - (b - a) / 2 * np.cos(t),
                                          "y": chord + sgn * h * np.sin(t), "j": f"{grp}_{k}", "group": grp}))
                if label is not None and (a0, b0) not in label:
                    continue
                mid = (ya + yb) / 2
                labs_.append({"x": (a + b) / 2, "y": mid + sgn * h, "n": compact(n),
                              "va": "bottom" if up else "top", "group": grp, "pad": mid + sgn * (h + 0.22 * ymax)})
    # move count labels that would overlap a neighbour on the same side of the track by one text height
    # a text line is ~0.11 in; each group's facet is panel_h / n_groups tall and spans its arcs plus 15% padding
    frac = 0.11 / (panel_h / max(len(tracks), 1))
    span = {}
    for A0 in arcs:
        g0 = A0.group.iloc[0]
        lo_, hi_ = span.get(g0, (0.0, 0.0))
        span[g0] = (min(lo_, A0.y.min()), max(hi_, A0.y.max()))
    for c in covs:
        g0 = c.group.iloc[0]
        lo_, hi_ = span.get(g0, (0.0, 0.0))
        span[g0] = (lo_, max(hi_, c.depth.max()))
    placed = []
    for lab in sorted(labs_, key=lambda d: d["x"]):
        lo_, hi_ = span[lab["group"]]
        th, sgn = frac * 1.3 * (hi_ - lo_), (1 if lab["va"] == "bottom" else -1)
        half = 0.0065 * (cx.hi - cx.lo) * len(lab["n"])
        moved = True
        while moved:
            moved = False
            for o in placed:
                if (o["group"] == lab["group"] and o["va"] == lab["va"] and abs(o["x"] - lab["x"]) < half + o["half"]
                        and abs(o["y"] - lab["y"]) < 0.99 * th):
                    lab["y"] = o["y"] + sgn * th
                    moved = True
        lab["half"] = half
        lab["pad"] = lab["y"] + sgn * th
        placed.append(lab)
    labs_ = [{k: v for k, v in d.items() if k != "half"} for d in placed]
    order = list(tracks)
    C = pd.concat(covs)
    C["group"] = pd.Categorical(C.group, categories=order)
    p = (ggplot(C, aes("x", "depth"))
         + geom_ribbon(aes(ymin=0, ymax="depth"), fill=color, color=None)
         + scale_y_continuous(breaks=lambda lim: [v for v in few_pos(lim)], labels=lambda b: [compact(v) for v in b],
                              expand=(0.15, 0))
         + xscale(cx.lo, cx.hi) + labs(x=xlab, y=ylab) + base + theme(panel_grid_major=element_blank()))
    if arcs:
        A = pd.concat(arcs)
        A["group"] = pd.Categorical(A.group, categories=order)
        Lb = pd.DataFrame(labs_, columns=["x", "y", "n", "va", "group", "pad"])
        Lb["group"] = pd.Categorical(Lb.group, categories=order)
        p = p + geom_path(A, aes("x", "y", group="j"), color="black", size=0.35) + geom_blank(Lb, aes("x", "pad"))
        for va in ("bottom", "top"):
            if (Lb.va == va).any():
                p = p + geom_text(Lb[Lb.va == va], aes("x", "y", label="n"), size=6.5, va=va)
    if len(order) > 1:
        p = p + facet_grid("group ~ .", scales="free_y") + theme(strip_text_y=element_text(angle=0, ha="left"))
    return p
