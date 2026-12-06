"""
Human-brain SR-weight grid against the Hardwick truth: differential isoform usage (mouse_brain/evaluate.py diu: each
class against the mean of the other classes) of each fit's joint and consensus profiles, scored separately on each
truth donor (M1 = FCtx1, M2 = FCtx2), with the other donor's truth as a ceiling; and median common-gene TV. Choosing
the weight on one donor and reading the other is the selection rule used for mouse (Joglekar M1 -> M2).

Writes <out.tsv> (fit, estimate, scored_on, cell_class, dpsi_pearson, sign_agree, genes) and prints medians over
classes.

Run: python analyses/human_brain/score_grid.py <truth.tsv.gz> <ref_dir> <out.tsv> <fit_dir> [<fit_dir> ...]
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mouse_brain"))
import evaluate as E  # noqa: E402


def main(truth_path, ref_dir, out, *fit_dirs):
    truth = pd.read_csv(truth_path, sep="\t", index_col=0)
    t2g = pd.read_csv(Path(ref_dir) / "t2g.tsv", sep="\t", header=None, index_col=0)[1]
    classes = sorted({c.split("|")[1] for c in truth.columns})
    rows = []
    tpm = None
    for fd in fit_dirs:
        tpm = pd.read_csv(Path(fd) / "tpm.tsv.gz", sep="\t", index_col=0)
        tpm = tpm[~tpm.index.str.endswith("-U")]
        g = t2g.reindex(tpm.index)
        for rep in ("M1", "M2"):
            d = E.diu(tpm, truth, g, rep)
            rows.append(d[d.estimate.isin(["joint", "joint_consensus"])].assign(fit=f"{Path(fd).parent.name}/{Path(fd).name}", scored_on=rep))
    g = t2g.reindex(tpm.index)
    for rep, other in (("M1", "M2"), ("M2", "M1")):
        fake = pd.DataFrame({f"joint|Cortex|{c}": truth[f"Cortex|{c}|{other}"] for c in classes}).reindex(tpm.index)
        fake = fake.fillna(0.0)
        d = E.diu(fake, truth, g, rep)
        rows.append(d[d.estimate == "joint"].assign(fit=f"truth_{other}", estimate="truth", scored_on=rep))
    r = pd.concat(rows, ignore_index=True)
    r.to_csv(out, sep="\t", index=False)
    r = r[r.genes >= 20]
    print(r.pivot_table(index=["fit", "estimate"], columns="scored_on", values="dpsi_pearson", aggfunc="median")
          .round(3).to_string())
    print(r.pivot_table(index=["fit", "estimate"], columns="scored_on", values="sign_agree", aggfunc="median")
          .round(3).to_string())
    print(r[r.estimate == "joint_consensus"].pivot_table(index="cell_class", columns=["scored_on", "fit"],
                                                          values="dpsi_pearson").round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4], *sys.argv[4:])
