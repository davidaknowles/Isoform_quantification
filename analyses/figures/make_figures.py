"""
Paper figures (plotnine) from the result tables of the analyses; writes figures/<name>.pdf and .png plus the plotted
values as figures/<name>.tsv (a table view of every panel).

  fig1_spikeins  bulk spike-in benchmarks. SG-NEx (ONT direct cDNA; JOLI long reads alone and short + both ONT
                 protocols) and LRGASP (PacBio poly(A) and CapTrap, WTC11 and H1): gene TV of isoform fractions and SD
                 of log abundance, per method, replicate means with replicate points. LRGASP abundance is scored on the
                 67 SIRV isoforms with reads (SIRV311 and SIRV618, 161 and 189 nt, are below the size selection).
  fig2_samecell  same-cell Parse short reads + ONT long reads (IGVF mouse cortex B6J, CAST/EiJ when present; SCOTCH
                 human PBMC): held-out long-read log-likelihood gain per molecule over the long-read design-prior fit
                 (LR_design), by long-read training fraction, all molecules and within gene.
  fig3_atlas     mouse brain (Allen neurons + Tabula Muris Senis glia, ENCODE PacBio) against the Joglekar single-cell
                 long-read truth: differential isoform usage (Δψ Pearson, joint consensus) and gene TV by SR weight,
                 scored on each truth replicate; human brain (Allen frontal-area nuclei, ENCODE DLPFC PacBio) against
                 Hardwick 2022 per class, with the other donor's truth as ceiling.

Colours: the validated categorical palette (dataviz skill reference palette, light mode), fixed order.

Run: ~/venv/joli/bin/python analyses/figures/make_figures.py [out_dir]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from plotnine import (aes, element_blank, element_line, element_text, facet_grid, facet_wrap, geom_hline, geom_vline,
                      geom_line, geom_point, ggplot, labs, position_dodge, scale_color_manual, scale_x_log10,
                      theme, theme_minimal)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sgnex"))
from spikein_eval import score  # noqa: E402

J = Path("/gpfs/commons/groups/knowles_lab/daknowles/JOLI")
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GRAY = "#9c9c9c"
BASE = theme_minimal(base_size=9) + theme(panel_grid_minor=element_blank(),
                                          panel_grid_major=element_line(color="#e6e6e6", size=0.4),
                                          strip_text=element_text(weight="bold"), legend_position="bottom")


def save(p, df, out, name, w, h):
    p.save(out / f"{name}.pdf", width=w, height=h, verbose=False)
    p.save(out / f"{name}.png", width=w, height=h, dpi=200, verbose=False)
    df.to_csv(out / f"{name}.tsv", sep="\t", index=False)


# ---------------------------------------------------------------- figure 1
METHOD = {"JOLI": "JOLI", "JOLI SR+LR": "JOLI SR+LR", "oarfish+trunc": "oarfish (truncation)",
          "oarfish": "oarfish (coverage)", "IsoQuant": "IsoQuant", "lr-kallisto": "lr-kallisto",
          "NanoCount": "NanoCount", "miniQuant": "miniQuant", "miniQuant SR+LR": "miniQuant SR+LR"}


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
    long = s.melt(id_vars=["panel", "cell", "rep", "method"], value_vars=["tv", "sd_log"], var_name="metric")
    long["metric"] = long["metric"].map({"tv": "isoform fractions: gene TV", "sd_log": "abundance: SD of log ratio"})
    m = long.groupby(["panel", "method", "metric"], as_index=False)["value"].mean()
    order = (m[m.metric.str.startswith("isoform")].groupby("method")["value"].mean().sort_values(ascending=False).index)
    for d in (long, m):
        d["method"] = pd.Categorical(d["method"], categories=list(order))
        d["panel"] = pd.Categorical(d["panel"], categories=["SG-NEx SIRV-4", "SG-NEx sequins", "SG-NEx SIRV E2",
                                                           "LRGASP PacBio", "LRGASP CapTrap"])
        d["group"] = np.where(d["method"].astype(str).str.startswith("JOLI"), "JOLI", "published methods")
    for d in (long, m):
        d["metric"] = pd.Categorical(d["metric"], categories=["isoform fractions: gene TV", "abundance: SD of log ratio"])
    p = (ggplot(m, aes("value", "method", color="group"))
         + geom_point(long, aes("value", "method", color="group"), size=1, alpha=0.5)
         + geom_point(size=2.6)
         + facet_wrap("~metric + panel", ncol=5, scales="free_x")
         + scale_color_manual(values={"JOLI": PALETTE[0], "published methods": GRAY})
         + labs(x="error (lower is better); large points: mean over replicates", y="", color="")
         + BASE + theme(figure_size=(12, 5.2), strip_text=element_text(size=7.5, weight="bold")))
    save(p, m, out, "fig1_spikeins", 12, 5.2)


# ---------------------------------------------------------------- figure 2
def fig2(out):
    sets = {"IGVF mouse cortex (B6J)": J / "igvf_13H/heldout_sw", "IGVF mouse cortex (CAST/EiJ)": J / "igvf_13H_cast/heldout",
            "SCOTCH human PBMC": J / "scotch/Sample8/heldout_sw"}
    rows = []
    for name, d in sets.items():
        f = d / "rescore_summary_LR_design_ct0.5.tsv"
        if f.exists():
            rows.append(pd.read_csv(f, sep="\t").assign(dataset=name))
    s = pd.concat(rows, ignore_index=True)
    s = s[s.fit.isin(["joint_dgene_ct0.5", "joint", "LR_design_ct0.5"])]
    s["fit"] = s["fit"].map({"joint_dgene_ct0.5": "JOLI (design prior, SR per gene)", "joint": "JOLI (shared profiles)",
                             "LR_design_ct0.5": "long reads alone (design prior)"})
    s["score"] = s["score"].map({"all": "all held-out molecules", "within_gene": "within gene"})
    fits = ["JOLI (design prior, SR per gene)", "JOLI (shared profiles)"]
    p = (ggplot(s[s.fit.isin(fits)], aes("lr_train_fraction", "gain_per_molecule", color="fit"))
         + geom_hline(yintercept=0, color=GRAY, size=0.6)
         + geom_line(size=0.8) + geom_point(size=2.4)
         + facet_grid("score ~ dataset", scales="free_y")
         + scale_x_log10(breaks=[0.05, 0.25, 0.9])
         + scale_color_manual(values={fits[0]: PALETTE[0], fits[1]: PALETTE[1]})
         + labs(x="fraction of long-read molecules used for training",
                y="held-out log-likelihood gain per molecule\nover long reads alone (design prior, at 0)", color="")
         + BASE + theme(figure_size=(9, 4.8)))
    save(p, s, out, "fig2_samecell", 9, 4.8)


# ---------------------------------------------------------------- figure 3
def fig3(out):
    M = J / "mouse_brain_allen"
    rows = []
    for w in ["0.01", "0.03", "0.1", "0.3", "1"]:
        d = M / f"fit_srw{w}"
        r = pd.read_csv(d / "evaluation_diu_replicates.tsv", sep="\t")
        r = r[r.estimate == "joint_consensus"]
        for rep, g in r.groupby("replicate"):
            rows.append({"organism": "mouse brain", "srw": float(w), "series": f"Δψ r, truth replicate {rep[-1]}",
                         "value": g.dpsi_pearson.median()})
        c = pd.read_csv(d / "evaluation_common.tsv", sep="\t")
        rows.append({"organism": "mouse brain", "srw": float(w), "series": "gene TV (pooled truth)",
                     "value": c[c.estimate == "joint_consensus"].tv.median()})
    H = J / "human_brain"
    g = pd.read_csv(H / "srw_grid_pb_ont.tsv", sep="\t")
    g = g[(g.estimate == "joint_consensus") & (g.genes >= 20)]
    for (fit, rep), x in g.groupby(["fit", "scored_on"]):
        w = float(fit.split("srw")[-1])
        rows.append({"organism": "human brain (all areas)", "srw": w,
                     "series": f"Δψ r, truth replicate {rep[-1]}", "value": x.dpsi_pearson.median()})
    for w in ["0.03", "0.1", "0.3", "1", "3"]:
        f = H / f"fit_srw{w}" / ("eval_pb_ont" if w == "0.3" else "") / "evaluation_common.tsv"
        c = pd.read_csv(f, sep="\t")
        rows.append({"organism": "human brain (all areas)", "srw": float(w), "series": "gene TV (pooled truth)",
                     "value": c[c.estimate == "joint_consensus"].tv.median()})
    a = pd.DataFrame(rows)
    a["panel"] = np.where(a.series.str.startswith("gene TV"), "gene TV (lower is better)", "Δψ Pearson (higher is better)")
    series = sorted(a.series.unique())
    colors = {s: PALETTE[i] for i, s in enumerate(series)}
    pa = (ggplot(a, aes("srw", "value", color="series"))
          + geom_line(size=0.8) + geom_point(size=2.4)
          + facet_wrap("~panel + organism", ncol=2, scales="free_y")
          + scale_x_log10() + scale_color_manual(values=colors)
          + labs(x="short-read weight", y="", color="") + BASE + theme(figure_size=(8, 5)))
    save(pa, a, out, "fig3a_srweight", 8, 5)

    F = J / "human_brain_frontal" / "score_vs_all_areas.tsv"
    s = pd.read_csv(F, sep="\t")
    s = s[(s.genes >= 20) & (s.estimate.isin(["joint_consensus", "truth"]))]
    s["what"] = np.where(s.estimate == "truth", "other donor's truth (ceiling)",
                         np.where(s.fit.str.contains("frontal"), "JOLI, frontal-area short reads",
                                  "JOLI, all-area short reads"))
    s["scored_on"] = s["scored_on"].map({"M1": "scored on donor 1", "M2": "scored on donor 2"})
    whats = ["JOLI, frontal-area short reads", "JOLI, all-area short reads", "other donor's truth (ceiling)"]
    s["what"] = pd.Categorical(s["what"], categories=whats)
    order = s[s.what == whats[0]].groupby("cell_class").dpsi_pearson.mean().sort_values().index
    s["cell_class"] = pd.Categorical(s["cell_class"], categories=list(order))
    pb = (ggplot(s, aes("dpsi_pearson", "cell_class", color="what"))
          + geom_point(size=2.6, position=position_dodge(width=0.5))
          + facet_wrap("~scored_on")
          + scale_color_manual(values={whats[0]: PALETTE[0], whats[1]: PALETTE[2], whats[2]: GRAY})
          + labs(x="Δψ Pearson, class vs mean of other classes (human brain, Hardwick truth)", y="", color="")
          + BASE + theme(figure_size=(8, 3.8)))
    save(pb, s[["scored_on", "cell_class", "what", "dpsi_pearson", "genes"]], out, "fig3b_human", 8, 3.8)

    r = pd.read_csv(M / "fit_srw0.3/evaluation_diu.tsv", sep="\t")
    r = r[r.estimate.isin(["joint_consensus", "joint"])]   # bulk long reads alone give every class one profile: Δψ = 0
    r["estimate"] = r["estimate"].map({"joint_consensus": "JOLI (consensus)", "joint": "JOLI (unit)"})
    pc = (ggplot(r, aes("dpsi_pearson", "cell_class", color="estimate"))
          + geom_point(size=2.6, position=position_dodge(width=0.5))
          + facet_wrap("~region", nrow=1)
          + geom_vline(xintercept=0, color=GRAY, size=0.6)
          + scale_color_manual(values={"JOLI (consensus)": PALETTE[0], "JOLI (unit)": PALETTE[1]})
          + labs(x="Δψ Pearson vs Joglekar single-cell long reads (mouse brain, SR weight 0.3; bulk long reads alone: 0;\n"
                   "striatum and cerebellum have no bulk long reads)", y="", color="")
          + BASE + theme(figure_size=(10, 3.6)))
    save(pc, r[["region", "cell_class", "estimate", "dpsi_pearson", "sign_agree", "genes"]], out, "fig3c_mouse", 10, 3.6)


def main(out_dir=Path(__file__).resolve().parents[2] / "figures"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3):
        f(out)
        print(f.__name__, "done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
