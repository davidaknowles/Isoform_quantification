"""
Map Allen mouse cortex + hippocampus SMART-seq v4 SRA runs (one run per cell) to the GEO cell metadata (GSE185862).
The SRA records each run's submitted FASTQ names; the last column of GSE185862_metadata_ssv4.csv.gz holds the cell's
read-1 FASTQ name, which joins the two. Writes run, sample_name and the metadata columns used for grouping.

Run: python analyses/mouse_brain/allen_srr_map.py <srx_xml dir (efetch db=sra per experiment)> <GSE185862_metadata_ssv4.csv.gz> <out.tsv.gz>
"""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

COLS = ["sample_name", "donor_sex_label", "region_label", "class_label", "subclass_label", "cluster_label",
        "external_donor_name_label"]


def runs(xml_dir):
    rows = []
    for p in sorted(Path(xml_dir).glob("*.xml")):
        for _, el in ET.iterparse(p):
            if el.tag != "RUN":
                continue
            r1 = [f.get("filename") for f in el.iter("SRAFile") if (f.get("filename") or "").endswith("_R1.fastq.gz")]
            rows.append({"run": el.get("accession"), "fastq": r1[0] if r1 else None})
            el.clear()
    return pd.DataFrame(rows).drop_duplicates("run")


def main(xml_dir, meta_path, out):
    r = runs(xml_dir)
    meta = pd.read_csv(meta_path, index_col=0)
    meta = meta.rename(columns={meta.columns[-1]: "fastq"})[COLS + ["fastq"]]
    m = r.merge(meta, on="fastq", how="inner")
    print(f"runs {len(r)}, with R1 name {r['fastq'].notna().sum()}, metadata cells {len(meta)}, matched {len(m)}, "
          f"duplicated fastq {m['fastq'].duplicated().sum()}")
    m.to_csv(out, sep="\t", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
