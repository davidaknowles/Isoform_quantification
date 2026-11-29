"""
Short-read groups for the mouse-brain pilot with Allen SMART-seq v4 neurons (Yao et al. 2021) in place of the Tabula
Muris Senis cortex and hippocampus neurons (which express little Slc17a7 and are few: 50 and 16 cells).

Allen cells (allen_srr_map.py) of VISp (-> Cortex, matching the visual cortex of the long-read truth) and HIP
(-> Hippocampus), glutamatergic and GABAergic classes, paired-end FASTQs on disk; at most MAX_CELLS per group sampled
(fixed seed). Groups are "<region>|neuron|Allen_<Glut|GABA>": cell class neuron (as the truth), the third field in the
age slot, so both are short-read units of the region's neuron base unit and separate components in composition.py.
The other Tabula Muris Senis groups are kept and their directories linked.

Writes <out_dir>/sr/groups.tsv, cells.tsv (group, cell, FASTQ directory for sr_group.sh) and links
<out_dir>/sr/<tms group> and <out_dir>/lr to the existing mouse-brain directory.

Run: python analyses/mouse_brain/allen_groups.py <srr_cells.tsv.gz> <allen SRA/data dir> <mouse_brain_dir> <out_dir>
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REGION = {"VISp": "Cortex", "HIP": "Hippocampus"}
CLASS = {"Glutamatergic": "Allen_Glut", "GABAergic": "Allen_GABA"}
MAX_CELLS = 300


def main(cells_tsv, fastq_dir, mb_dir, out_dir):
    mb, out, fq = Path(mb_dir), Path(out_dir), Path(fastq_dir)
    (out / "sr").mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(cells_tsv, sep="\t", low_memory=False)
    m = m[m.region_label.isin(REGION) & m.class_label.isin(CLASS)].copy()
    m["region"] = m.region_label.map(REGION)
    m["age"] = m.class_label.map(CLASS)
    m["group"] = m.region + "|neuron|" + m.age
    rng = np.random.default_rng(0)
    keep = []
    for g, d in m.groupby("group"):
        d = d.iloc[rng.permutation(len(d))]
        ok = [all((fq / r / f"{r}_{k}.fastq.gz").exists() for k in (1, 2)) for r in d.run]
        keep.append(d[ok].iloc[:MAX_CELLS])
    a = pd.concat(keep)
    a["cell_class"] = "neuron"
    a["clean_cell_id"] = a.run
    a["bam"] = [str(fq / r) for r in a.run]
    tg = pd.read_csv(mb / "sr" / "groups.tsv", sep="\t")
    tg = tg[~((tg.cell_class == "neuron") & tg.region.isin(REGION.values()))]
    tc = pd.read_csv(mb / "sr" / "cells.tsv", sep="\t")
    tc = tc[tc.group.isin(tg.group)]
    ag = a.groupby("group").agg(region=("region", "first"), cell_class=("cell_class", "first"), age=("age", "first"),
                                n_cells=("bam", "size")).reset_index()
    groups = pd.concat([tg, ag], ignore_index=True)
    groups.to_csv(out / "sr" / "groups.tsv", sep="\t", index=False)
    pd.concat([tc, a[["group", "clean_cell_id", "bam"]]]).to_csv(out / "sr" / "cells.tsv", sep="\t", index=False)
    for g in tg.group:
        name = g.translate(str.maketrans("|/ ", "___"))
        link = out / "sr" / name
        if not link.exists():
            os.symlink(mb / "sr" / name, link)
    if not (out / "lr").exists():
        os.symlink(mb / "lr", out / "lr")
    print(ag.to_string(index=False))
    print(a.groupby("group").external_donor_name_label.nunique().rename("donors").to_string())
    print(f"{len(groups)} groups ({len(ag)} Allen)")


if __name__ == "__main__":
    main(*sys.argv[1:5])
