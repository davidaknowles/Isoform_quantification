"""
BLAZE-demultiplexed Hardwick et al. 2022 PacBio reads (10x 3' v3 SnISOr-Seq, re-stranded to the transcript strand,
barcode / UMI / poly(T) removed) to the analyses/kinnex_parse chunk layout: <out>/reads/cdna_<donor>_<k>.fa.gz (reads
named by integer id donor_index * 1e10 + n) and reads_<donor>_<k>.tsv.gz (read, cb "<donor>_<barcode>", umi, primer
"poly(dT)", kit "3p", cdna_len), CHUNK reads per chunk.

Run: python analyses/human_brain/hardwick_reads.py <matched_reads.fastq.gz> <out_dir> <donor> <donor_index>
"""

import gzip
import sys
from pathlib import Path

CHUNK = 5_000_000


def main(fastq, out_dir, donor, donor_index):
    rd = Path(out_dir) / "reads"
    rd.mkdir(parents=True, exist_ok=True)
    base = int(donor_index) * 10_000_000_000
    fa = tsv = None
    n = 0
    with gzip.open(fastq, "rt") as fh:
        while True:
            head = fh.readline()
            if not head:
                break
            seq = fh.readline().strip()
            fh.readline(); fh.readline()
            if n % CHUNK == 0:
                if fa:
                    fa.close(); tsv.close()
                k = n // CHUNK
                fa = gzip.open(rd / f"cdna_{donor}_{k:03d}.fa.gz", "wt", compresslevel=1)
                tsv = gzip.open(rd / f"reads_{donor}_{k:03d}.tsv.gz", "wt", compresslevel=1)
                tsv.write("read\tcb\tumi\tprimer\tkit\tcdna_len\n")
            bc_umi = head[1:].split("#", 1)[0]
            bc, umi = bc_umi.split("_", 1)
            rid = base + n
            fa.write(f">{rid}\n{seq}\n")
            tsv.write(f"{rid}\t{donor}_{bc}\t{umi}\tpoly(dT)\t3p\t{len(seq)}\n")
            n += 1
    if fa:
        fa.close(); tsv.close()
    print(f"{donor}: {n} reads", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
