"""
Short-read pseudobulk groups for the human-brain atlas from Allen human multiple-cortical-area SMART-seq v4 nuclei
(controlled access; six areas, three postmortem donors, NeuN-sorted so about 90% neurons).

One group per Allen subclass, pooled over areas and donors (no area matches the bulk long reads, which are
dorsolateral prefrontal cortex): "Cortex|<class>|<subclass>". Classes: glutamatergic and GABAergic neurons,
oligodendrocyte, astrocyte, OPC, microglia, endothelial (with pericyte); outliers, VLMC and subclasses with fewer than
MIN_CELLS nuclei left out. At most MAX_CELLS nuclei per group are sampled (fixed seed), from nuclei with both FASTQs
on disk. Subclass groups enter the fit as short-read units of their class (the age slot holds the subclass).

Writes <out_dir>/sr/groups.tsv (group, region, cell_class, age, n_cells) and cells.tsv (group, cell, FASTQ directory
for analyses/mouse_brain/sr_group.sh).

With an area list (comma-separated region_label values), only nuclei of those areas are used. Default for the atlas:
CgG,M1lm,M1ul (cingulate and motor cortex, the sampled areas nearest the DLPFC bulk long reads; better differential
isoform usage against the frontal-cortex truth than all six areas), with the all-area endothelial group added (too
few endothelial nuclei in those areas).

Run: python analyses/human_brain/make_groups.py <metadata.csv> <data_dir (one directory of FASTQs per nucleus)> <out_dir> [areas]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASS = {"Glutamatergic": "glutamatergic", "GABAergic": "GABAergic"}
GLIA = {"Oligodendrocyte": "oligodendrocyte", "Astrocyte": "astrocyte", "OPC": "OPC", "Microglia": "microglia",
        "Endothelial": "endothelial", "Pericyte": "endothelial"}
MIN_CELLS, MAX_CELLS = 30, 300


def main(meta_csv, data_dir, out_dir, areas=None):
    out, data = Path(out_dir), Path(data_dir)
    (out / "sr").mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(meta_csv, low_memory=False)
    m = m[~m.outlier_call.astype(str).eq("True") & m.subclass_label.notna()].copy()
    if areas:
        m = m[m.region_label.isin(areas.split(","))]
    m["cell_class"] = m.class_label.map(CLASS).fillna(m.subclass_label.map(GLIA))
    m = m.dropna(subset=["cell_class"])
    m["age"] = m.subclass_label.str.replace(r"[ /]", "_", regex=True)
    m.loc[m.subclass_label.isin(GLIA), "age"] = "all"
    m["group"] = "Cortex|" + m.cell_class + "|" + m.age
    rng = np.random.default_rng(0)
    keep = []
    for g, d in m.groupby("group"):
        d = d.iloc[rng.permutation(len(d))]
        ok = [all((data / s / f"{s}_R{k}.fastq.gz").exists() for k in (1, 2)) for s in d.sample_name]
        d = d[ok]
        if len(d) >= MIN_CELLS:
            keep.append(d.iloc[:MAX_CELLS])
    cells = pd.concat(keep)
    cells["region"] = "Cortex"
    cells["bam"] = [str(data / s) for s in cells.sample_name]
    groups = cells.groupby("group").agg(region=("region", "first"), cell_class=("cell_class", "first"),
                                        age=("age", "first"), n_cells=("bam", "size"),
                                        donors=("external_donor_name_label", "nunique"),
                                        areas=("region_label", "nunique")).reset_index()
    groups.to_csv(out / "sr" / "groups.tsv", sep="\t", index=False)
    cells.rename(columns={"sample_name": "clean_cell_id"})[["group", "clean_cell_id", "bam"]].to_csv(
        out / "sr" / "cells.tsv", sep="\t", index=False)
    print(groups.to_string(index=False))
    print(f"{len(groups)} groups, {len(cells)} nuclei")


if __name__ == "__main__":
    main(*sys.argv[1:5])
