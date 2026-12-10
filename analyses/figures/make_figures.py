"""
Paper figures (plotnine), publication layout: 180 mm wide (7.1 in), black text of 7.5-9 pt at print size, bold panel
letters. Writes figures/<name>.pdf and .png (300 dpi) and the plotted values as figures/<name>.tsv.

  fig1_spikeins  bulk spike-in benchmarks. SG-NEx (ONT direct cDNA; JOLI long reads alone and short + both ONT
                 protocols) and LRGASP (PacBio poly(A) and CapTrap, WTC11 and H1). (a) gene TV of within-gene
                 isoform fractions, (b) SD of log abundance ratios; replicate means with replicate points. LRGASP
                 abundance is scored on the 67 SIRV isoforms with reads (SIRV311 and SIRV618, 161 and 189 nt, are
                 below the size selection).
  fig2_samecell  same-cell Parse short reads + ONT long reads (IGVF mouse cortex B6J and CAST/EiJ; SCOTCH human
                 PBMC): held-out long-read log-likelihood gain per molecule over the long-read design-prior fit,
                 by long-read training fraction, (a) all molecules, (b) within gene.
  fig3_atlas     (a) mouse brain Δψ correlation per region and class against the Joglekar truth; (b, c) mouse Δψ
                 correlation per truth replicate and gene TV by short-read weight; (d) human Δψ correlation per truth
                 donor by short-read weight; (e) human Δψ correlation per class, frontal and all-area short reads,
                 with the other donor's truth as ceiling.
  fig4_uncertainty  SG-NEx spike-ins: (a) posterior SD of within-gene fractions relative to MCMC (10/50/90%
                 quantiles over transcripts) per approximation; (c) 90% interval coverage of the true fraction against
                 median interval width for tempered short reads and the hierarchical model (Gaussian and Student-t
                 deviations) over their weight / tau grids; (b) mouse brain atlas, sign agreement with the
                 single-cell truth of Δψ calls whose bootstrap 90% interval excludes or includes 0 (fit.py boot refits:
                 read weights, and read + library weights; boot_diu.py).

Colours: the validated categorical palette (dataviz skill reference palette, light mode), fixed order; published
methods and reference marks in dark grey.

Run: ~/venv/joli/bin/python analyses/figures/make_figures.py [out_dir]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from mizani.breaks import breaks_extended
from plotnine import (aes, guide_legend, scale_x_continuous, element_blank, element_line, element_text, facet_grid, facet_wrap, geom_hline,
                      geom_line, geom_linerange, geom_point, geom_vline, ggplot, guides, labs, position_dodge,
                      coord_flip, scale_color_manual, scale_x_log10, scale_y_continuous, scale_y_log10, theme,
                      theme_classic)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sgnex"))
from spikein_eval import score  # noqa: E402

J = Path("/gpfs/commons/groups/knowles_lab/daknowles/JOLI")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
DARK = "#4d4d4d"
WIDTH = 7.1
PUB = theme_classic(base_size=8) + theme(
    text=element_text(color="black", size=8),
    axis_text=element_text(color="black", size=7.5),
    axis_title=element_text(color="black", size=8.5),
    axis_line=element_line(color="black", size=0.5),
    axis_ticks=element_line(color="black", size=0.5),
    panel_grid_major=element_line(color="#e3e3e3", size=0.35),
    strip_background=element_blank(),
    strip_text=element_text(color="black", size=8, weight="bold"),
    legend_position="bottom",
    legend_title=element_blank(),
    legend_text=element_text(color="black", size=8),
    legend_key=element_blank(),
    plot_title=element_text(color="black", size=11, weight="bold", ha="left"),
    plot_subtitle=element_text(color="black", size=8.5, ha="left"),
    panel_spacing_x=0.025,
)


def few_breaks(lims):
    """Ticks at a nice step (1, 2, 2.5 or 5 x 10^k) inside the limits, preferring 3, then 4, 2 and 5 ticks."""
    lo, hi = lims
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return [lo]
    best = None
    for k in range(int(np.floor(np.log10(span))) - 2, int(np.floor(np.log10(span))) + 2):
        for m in (1, 2, 2.5, 5):
            step = m * 10.0 ** k
            br = np.arange(np.ceil(lo / step - 1e-9) * step, hi + 1e-9 * step, step)
            rank = {3: 0, 4: 1, 2: 2, 5: 3}.get(len(br))
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, list(np.round(br, 10)))
    return best[1] if best else [lo, hi]


def letter(p, s):
    return p + labs(title=s)


def save(build, df, out, name, w, h):
    """
    A composed figure (build() returns a plotnine composition) at w x h inches, as PDF and 300-dpi PNG, with its data
    as TSV. The composition is rebuilt for each file: a nested composition drawn once fails to draw again (plotnine 0.15).
    """
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        (build() & theme(figure_size=(w, h))).save(out / f"{name}.{ext}", **kw)
    df.to_csv(out / f"{name}.tsv", sep="\t", index=False)


# ---------------------------------------------------------------- figure 1
METHOD = {"JOLI": "JOLI, long reads", "JOLI SR+LR": "JOLI, short + long reads", "oarfish+trunc": "oarfish (truncation)",
          "oarfish": "oarfish (coverage)", "IsoQuant": "IsoQuant", "lr-kallisto": "lr-kallisto",
          "NanoCount": "NanoCount", "miniQuant": "miniQuant", "miniQuant SR+LR": "miniQuant, short + long reads"}
GROUP_COL = {"JOLI, long reads": BLUE, "JOLI, short + long reads": ORANGE, "published methods": DARK}


def sgnex_scores():
    truth = pd.read_csv(J / "sgnex/ref/spikein_truth.tsv", sep="\t")
    mixes = {"H9": ["sirv4"], "HEYA8": ["sequinA_v2", "sirv_E2"]}
    rows = []
    cols = {"directcDNA+anch+asD5": "JOLI", "SRfrag+allLR+anch+asD5": "JOLI SR+LR"}
    for d in ["readend", "readend2"]:
        for f in sorted((J / "sgnex" / d).glob("*_tpm.tsv.gz")):
            cell, rep = f.name.split("_")[:2]
            df = pd.read_csv(f, sep="\t", index_col=0)
            for c, m in cols.items():
                if c in df:
                    for mix in mixes[cell]:
                        t = truth[truth["mix"] == mix].set_index("transcript")
                        rows.append({"cell": cell, "rep": rep, "mix": mix, "method": m, **score(df[c], t)})
    b = pd.read_csv(J / "sgnex/baselines/scores_baselines.tsv", sep="\t")
    keep = {"oarfish+trunc:directcDNA": "oarfish+trunc", "oarfish:directcDNA": "oarfish",
            "IsoQuant:directcDNA": "IsoQuant", "lr-kallisto:directcDNA": "lr-kallisto",
            "NanoCount:directcDNA": "NanoCount", "miniQuant:directcDNA": "miniQuant",
            "miniQuant:SR+directcDNA": "miniQuant SR+LR"}
    b = b[b.fit.isin(keep)].assign(method=lambda x: x.fit.map(keep))
    s = pd.concat([pd.DataFrame(rows), b], ignore_index=True)
    s["panel"] = s["mix"].map({"sirv4": "SG-NEx SIRV-4", "sequinA_v2": "SG-NEx sequins", "sirv_E2": "SG-NEx SIRV E2"})
    return s.rename(columns={"gene_tv_median": "tv", "sd_log_ratio": "sd_log"})[["panel", "cell", "rep", "method", "tv", "sd_log"]]


def lrgasp_scores():
    truth = pd.read_csv(J / "sgnex/ref/spikein_truth.tsv", sep="\t")
    t = truth[truth["mix"] == "sirv4"].set_index("transcript")
    iso = t[t.gene.str.match(r"^SIRV[1-7]$")]
    keep = iso.index.difference(["SIRV311", "SIRV618"])
    L = J / "lrgasp"
    rows = []
    for d in [L / "baselines/quant", L / "quant_joli"]:
        for f in sorted(d.glob("*_tpm.tsv.gz")):
            cell, rep = f.name.split("_")[:2]
            df = pd.read_csv(f, sep="\t", index_col=0)
            for fit in df.columns:
                plat = "CapTrap" if "CapTrap" in fit else "PacBio"
                m = fit.split(":")[0] if ":" in fit else ("JOLI" if fit.endswith("+anch+asD5") else None)
                if m is None or m not in METHOD:
                    continue
                x = df[fit].reindex(keep).fillna(0.0)
                floor = 1e-3 * x[x > 0].median()
                rows.append({"panel": f"LRGASP {plat}", "cell": cell, "rep": rep, "method": m,
                             "tv": score(df[fit], iso)["gene_tv_median"], "sd_log": float(np.log(x + floor).std())})
    return pd.DataFrame(rows)


def fig1(out):
    s = pd.concat([sgnex_scores(), lrgasp_scores()], ignore_index=True)
    s["method"] = s["method"].map(METHOD)
    panels = ["SG-NEx SIRV-4", "SG-NEx SIRV E2", "SG-NEx sequins", "LRGASP PacBio", "LRGASP CapTrap"]
    long = s.melt(id_vars=["panel", "cell", "rep", "method"], value_vars=["tv", "sd_log"], var_name="metric")
    m = long.groupby(["panel", "method", "metric"], as_index=False)["value"].mean()
    order = m[m.metric == "tv"].groupby("method")["value"].mean().sort_values(ascending=False).index
    for d in (long, m):
        d["method"] = pd.Categorical(d["method"], categories=list(order))
        d["panel"] = pd.Categorical(d["panel"], categories=panels)
        d["group"] = np.where(d["method"].astype(str).str.startswith("JOLI"), d["method"].astype(str), "published methods")
        d["group"] = pd.Categorical(d["group"], categories=list(GROUP_COL))

    def panel(metric, xlab, lab, legend):
        mm, ll = m[m.metric == metric], long[long.metric == metric]
        p = (ggplot(mm, aes("value", "method", color="group"))
             + geom_point(ll, aes("value", "method", color="group"), size=0.9, alpha=0.45)
             + geom_point(size=2.4)
             + facet_wrap("~panel", nrow=1, scales="free_x")
             + scale_x_continuous(breaks=few_breaks, labels=lambda b: [f"{x:g}" for x in b])
             + scale_color_manual(values=GROUP_COL, drop=False)
             + labs(x=xlab, y="") + PUB)
        if not legend:
            p = p + guides(color=False)
        return letter(p, lab)

    save(lambda: panel("tv", "Isoform fractions: median gene TV against truth (lower is better)", "a", False)
         / panel("sd_log", "Abundance: SD of log(estimate / truth) across the mix (lower is better)", "b", True),
         m, out, "fig1_spikeins", WIDTH, 6.2)


# ---------------------------------------------------------------- figure 2
def fig2(out):
    sets = {"Mouse cortex nuclei, B6J": J / "igvf_13H/heldout_sw",
            "Mouse cortex nuclei, CAST/EiJ": J / "igvf_13H_cast/heldout",
            "Human PBMC": J / "scotch/Sample8/heldout_sw"}
    rows = []
    for name, d in sets.items():
        f = d / "rescore_summary_LR_design_ct0.5.tsv"
        if f.exists():
            rows.append(pd.read_csv(f, sep="\t").assign(dataset=name))
    s = pd.concat(rows, ignore_index=True)
    fits = {"joint_dgene_ct0.5": "JOLI (design prior, short reads per gene)", "joint": "JOLI (shared profiles)"}
    s = s[s.fit.isin(fits)].assign(fit=lambda x: x.fit.map(fits))
    s["dataset"] = pd.Categorical(s["dataset"], categories=list(sets))
    col = {list(fits.values())[0]: BLUE, list(fits.values())[1]: ORANGE}

    def panel(score_name, lab, ylab, legend):
        d = s[s.score == score_name]
        p = (ggplot(d, aes("lr_train_fraction", "gain_per_molecule", color="fit"))
             + geom_hline(yintercept=0, color="black", size=0.4)
             + geom_line(size=0.8) + geom_point(size=2.2)
             + facet_wrap("~dataset", nrow=1)
             + scale_x_log10(breaks=[0.05, 0.25, 0.9], labels=lambda b: [f"{x:.0%}" for x in b], expand=(0.12, 0))
             + scale_color_manual(values=col)
             + labs(x="Long-read molecules used for training", y=ylab) + PUB)
        if not legend:
            p = p + guides(color=False) + theme(axis_title_x=element_blank())
        return letter(p, lab)

    save(lambda: panel("all", "a", "Gain per held-out molecule (nats)\nall molecules", False)
         / panel("within_gene", "b", "Gain per held-out molecule (nats)\nwithin gene", True),
         s, out, "fig2_samecell", WIDTH, 5.0)


# ---------------------------------------------------------------- figure 3
def fig3(out):
    M = J / "mouse_brain_allen"
    r = pd.read_csv(M / "fit_srw0.3/evaluation_diu.tsv", sep="\t")
    r = r[r.estimate == "joint_consensus"].copy()
    order = r.groupby("cell_class").dpsi_pearson.mean().sort_values().index
    r["cell_class"] = pd.Categorical(r["cell_class"], categories=list(order))
    r["bulk"] = np.where(r.region.isin(["Cortex", "Hippocampus"]), "with bulk long reads", "no bulk long reads")
    r["region"] = pd.Categorical(r["region"], categories=["Cortex", "Hippocampus", "Striatum", "Cerebellum"])
    pa = (ggplot(r, aes("dpsi_pearson", "cell_class", color="bulk"))
          + geom_vline(xintercept=0, color="black", size=0.4)
          + geom_point(size=2.4)
          + facet_wrap("~region", nrow=1)
          + scale_color_manual(values={"with bulk long reads": BLUE, "no bulk long reads": AQUA})
          + labs(x="Mouse brain: Δψ correlation with single-cell long reads", y="") + PUB)
    pa = letter(pa, "a")

    rows = []
    for w in ["0.01", "0.03", "0.1", "0.3", "1"]:
        d = M / f"fit_srw{w}"
        rr = pd.read_csv(d / "evaluation_diu_replicates.tsv", sep="\t")
        rr = rr[rr.estimate == "joint_consensus"]
        for rep, g in rr.groupby("replicate"):
            rows.append({"organism": "mouse", "srw": float(w), "series": f"truth replicate {rep[-1]}",
                         "metric": "dpsi", "value": g.dpsi_pearson.median()})
        c = pd.read_csv(d / "evaluation_common.tsv", sep="\t")
        rows.append({"organism": "mouse", "srw": float(w), "series": "pooled truth", "metric": "tv",
                     "value": c[c.estimate == "joint_consensus"].tv.median()})
    H = J / "human_brain"
    g = pd.read_csv(H / "srw_grid_pb_ont.tsv", sep="\t")
    g = g[(g.estimate == "joint_consensus") & (g.genes >= 20)]
    for (fit, rep), x in g.groupby(["fit", "scored_on"]):
        rows.append({"organism": "human", "srw": float(fit.split("srw")[-1]), "series": f"truth replicate {rep[-1]}",
                     "metric": "dpsi", "value": x.dpsi_pearson.median()})
    a = pd.DataFrame(rows)
    rep_col = {"truth replicate 1": BLUE, "truth replicate 2": ORANGE, "pooled truth": DARK}

    def curve(d, ylab, lab, legend=False):
        p = (ggplot(d, aes("srw", "value", color="series"))
             + geom_line(size=0.8) + geom_point(size=2.2)
             + scale_x_log10(breaks=[0.01, 0.03, 0.1, 0.3, 1, 3], labels=lambda b: [f"{x:g}" for x in b])
             + scale_y_continuous(breaks=breaks_extended(n=4), labels=lambda b: [f"{x:g}" for x in b])
             + scale_color_manual(values=rep_col)
             + labs(x="Short-read weight", y="", subtitle=ylab) + PUB)
        if not legend:
            p = p + guides(color=False)
        return letter(p, lab)

    pb = curve(a[(a.organism == "mouse") & (a.metric == "dpsi")], "Mouse, Δψ correlation", "b", True)
    pc = curve(a[(a.organism == "mouse") & (a.metric == "tv")], "Mouse, gene TV", "c")
    pd_ = curve(a[(a.organism == "human") & (a.metric == "dpsi")], "Human, Δψ correlation", "d")

    s = pd.read_csv(J / "human_brain_frontal" / "score_vs_all_areas.tsv", sep="\t")
    s = s[(s.genes >= 20) & (s.estimate.isin(["joint_consensus", "truth"]))].copy()
    whats = ["JOLI, frontal-area short reads", "JOLI, all-area short reads", "other donor's truth (ceiling)"]
    s["what"] = np.where(s.estimate == "truth", whats[2], np.where(s.fit.str.contains("frontal"), whats[0], whats[1]))
    s["what"] = pd.Categorical(s["what"], categories=whats)
    s["scored_on"] = s["scored_on"].map({"M1": "Scored on donor 1", "M2": "Scored on donor 2"})
    order = s[s.what == whats[0]].groupby("cell_class").dpsi_pearson.mean().sort_values().index
    s["cell_class"] = pd.Categorical(s["cell_class"], categories=list(order))
    pe = (ggplot(s, aes("dpsi_pearson", "cell_class", color="what"))
          + geom_vline(xintercept=0, color="black", size=0.4)
          + geom_point(size=2.4, position=position_dodge(width=0.6))
          + facet_wrap("~scored_on", nrow=1)
          + scale_color_manual(values={whats[0]: BLUE, whats[1]: AQUA, whats[2]: DARK})
          + labs(x="Human brain: Δψ correlation with single-nucleus long reads", y="") + PUB)
    pe = letter(pe, "e")
    save(lambda: pa / (pb | pc | pd_) / pe, pd.concat([r.assign(panel="a"), a.assign(panel="b-d"), s.assign(panel="e")], ignore_index=True),
         out, "fig3_atlas", WIDTH, 9.0)


# ---------------------------------------------------------------- figure 4
def fig4(out):
    P = J / "sgnex/posterior"
    parts = []
    for f in sorted(P.glob("*_posterior.tsv.gz")):
        cell, rep = f.name.split("_")[:2]
        parts.append(pd.read_csv(f, sep="\t").assign(cell=cell, rep=rep))
    d = pd.concat(parts, ignore_index=True)
    key = ["model", "prior", "cell", "rep", "gene", "transcript"]
    ref = d[d.method == "mcmc"].set_index(key)["sd"]
    a = d[d.method != "mcmc"].join(ref.rename("sd_mcmc"), on=key)
    a = a[a.sd_mcmc > 0]
    a["ratio"] = a.sd / a.sd_mcmc
    names = {("laplace", "dirichlet"): "Logistic normal, Laplace", ("advi", "dirichlet"): "Logistic normal, full-rank VI",
             ("bootstrap", "dirichlet"): "Bootstrap", ("vb_dir", "dirichlet_reads"): "Mean-field Dirichlet VB"}
    a["approx"] = [names.get((m, p)) for m, p in zip(a.method, a.prior)]
    a = a.dropna(subset=["approx"])
    q = a.groupby(["model", "approx"]).ratio.quantile([0.1, 0.5, 0.9]).unstack().reset_index()
    q.columns = ["model", "approx", "q10", "q50", "q90"]
    q["model"] = q["model"].map({"LR": "Long reads", "SR+LR": "Short + long reads"})
    q["approx"] = pd.Categorical(q["approx"], categories=list(names.values())[::-1])
    pa = (ggplot(q, aes(x="approx", color="model"))
          + geom_hline(yintercept=1, color="black", size=0.4)
          + geom_linerange(aes(ymin="q10", ymax="q90"), size=0.8, position=position_dodge(width=0.5))
          + geom_point(aes(y="q50"), size=2.4, position=position_dodge(width=0.5))
          + scale_y_log10(breaks=[0.5, 1, 2, 4], labels=lambda b: [f"{x:g}" for x in b])
          + coord_flip()
          + scale_color_manual(values={"Long reads": BLUE, "Short + long reads": ORANGE})
          + guides(color=guide_legend(nrow=2))
          + labs(y="Posterior SD / MCMC SD", x="") + PUB)
    pa = letter(pa, "a")

    c = pd.read_csv(P / "calibration_summary.tsv", sep="\t")
    c["family"] = np.select([c.setting.str.startswith("temper"), c.setting.str.match(r"^hier_\d"),
                             c.setting.str.match(r"^hiert_\d"), c.setting == "LR"],
                            ["Tempered short reads", "Hierarchical, Gaussian", "Hierarchical, Student-t",
                             "Long reads alone"], default="")
    c = c[c.family != ""].copy()
    c["par"] = c.setting.str.split("_").str[-1].replace("LR", "nan").astype(float)
    c = c.sort_values(["family", "mix", "width"])
    c["mix"] = pd.Categorical(c["mix"], categories=["SIRV-4", "SIRV E2", "sequins"])
    fam_col = {"Long reads alone": DARK, "Tempered short reads": ORANGE, "Hierarchical, Gaussian": AQUA,
               "Hierarchical, Student-t": BLUE}
    pb = (ggplot(c, aes("width", "coverage", color="family"))
          + geom_hline(yintercept=0.9, color="black", size=0.4, linetype="dashed")
          + geom_line(c[c.family != "Long reads alone"], size=0.8) + geom_point(size=2.0)
          + facet_wrap("~mix", nrow=1)
          + scale_x_log10()
          + scale_y_continuous(limits=(0, 1), breaks=[0, 0.25, 0.5, 0.75, 0.9, 1])
          + scale_color_manual(values=fam_col)
          + guides(color=guide_legend(nrow=2))
          + labs(x="Median width of 90% interval (log scale)", y="Coverage of true fraction") + PUB)
    pb = letter(pb, "c")

    bt = pd.read_csv(J / "mouse_brain_allen/boot/diu.tsv", sep="\t")
    bt = bt[bt.truth == "all"].melt(id_vars=["boot", "confident_share"],
                                    value_vars=["sign_agree_confident", "sign_agree_other"], var_name="calls")
    bt["calls"] = bt["calls"].map({"sign_agree_confident": "Interval excludes 0", "sign_agree_other": "Interval includes 0"})
    bt["boot"] = bt["boot"].map({"read": "Reads", "lib": "Reads + libraries"})
    pc = (ggplot(bt, aes("value", "calls", color="boot"))
          + geom_vline(xintercept=0.5, color="black", size=0.4, linetype="dashed")
          + geom_point(size=2.6, position=position_dodge(width=0.5))
          + scale_x_continuous(limits=(0.4, 1.0), breaks=[0.4, 0.6, 0.8, 1.0],
                               labels=lambda b: [f"{x:g}" for x in b])
          + scale_color_manual(values={"Reads": DARK, "Reads + libraries": BLUE})
          + guides(color=guide_legend(nrow=2))
          + labs(x="Δψ sign agreement with truth", y="") + PUB)
    pc = letter(pc, "b")
    save(lambda: (pa | pc) / pb, pd.concat([q.assign(panel="a"), c.assign(panel="b"), bt.assign(panel="c")],
                                         ignore_index=True), out, "fig4_uncertainty", WIDTH, 6.6)


def main(out_dir=Path(__file__).resolve().parents[2] / "figures"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4):
        f(out)
        print(f.__name__, "done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
