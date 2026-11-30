"""
Cells for the Hardwick et al. 2022 long reads: the BLAZE2 barcode whitelists of both donors (hardwick_run.sh blaze),
named "<donor>_<barcode>". For FCtx1, the share of whitelisted barcodes in the GEO 10x short-read matrix (GSE178175
ships the FCtx1 matrix under both donors' names) is printed as a check.

Writes <out_dir>/cells.tsv (barcode, cell, donor) for analyses/kinnex_parse/molecules.py.

Run: python analyses/human_brain/hardwick_cells.py <out_dir>
"""

import sys
from pathlib import Path

import pandas as pd


def main(out_dir):
    out = Path(out_dir)
    rows = []
    for donor in ["FCtx1", "FCtx2"]:
        wl = pd.read_csv(out / "blaze" / donor / "whitelist.csv", header=None)[0].str.replace("-1", "", regex=False)
        rows.append(pd.DataFrame({"barcode": donor + "_" + wl, "donor": donor}))
        print(f"{donor}: {len(wl)} whitelisted barcodes", flush=True)
    c = pd.concat(rows, ignore_index=True)
    c["cell"] = c["barcode"]
    geo = out / "geo" / "GSM5381311_FCtx1_10X_sc_barcodes.tsv.gz"
    if geo.exists():
        g = set("FCtx1_" + pd.read_csv(geo, header=None)[0].str.replace("-1", "", regex=False))
        for donor in ["FCtx1", "FCtx2"]:
            b = c.barcode[c.donor == donor].str.replace("FCtx2_", "FCtx1_", regex=False)
            print(f"{donor} whitelist in the GEO matrix: {b.isin(g).mean():.3f} (GEO cells {len(g)})")
    c[["barcode", "cell", "donor"]].to_csv(out / "cells.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
