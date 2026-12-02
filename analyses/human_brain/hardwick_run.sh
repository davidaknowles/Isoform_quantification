#!/bin/bash
# Hardwick et al. 2022 SnISOr-Seq PacBio (human frontal cortex, donors FCtx1 / FCtx2): single-nucleus long-read truth
# for the human-brain atlas.
#   blaze <donor>   BLAZE2 (10x 3' v3) on the donor's PacBio runs: barcode whitelist (expected nuclei from the paper),
#                   reads assigned to it, re-stranded; then hardwick_reads.py chunks
#   align           one task per chunk (chunks.txt): minimap2 map-hifi to the spliceu transcripts
#   molecules       one task per chunk: sense alignments joined to cells (kinnex_parse/molecules.py)
#   combine         one read per (cell, UMI); cell x gene counts
# ONT runs (same 10x cDNA; HW_OUT=<hardwick>/ont_quant PRESET=map-ont for align / molecules / combine):
#   ont_dump <run>      fasterq-dump of <hardwick>/ont/<run>.sra, gzipped
#   ont_blaze <donor>   BLAZE2 assignment to the donor's PacBio whitelist (no whitelisting, so the cells and labels are
#                       the PacBio ones), then hardwick_reads.py chunks into <hardwick>/ont_quant
#      cp <hardwick>/{cells,labels}.tsv <hardwick>/ont_quant/ ; chunks.txt as above
# then (login shell, module load python/3.12): ~/venv/celltypist/bin/python analyses/human_brain/hardwick_labels.py <out>
# and hardwick_truth.py
#
# Run: sbatch analyses/human_brain/hardwick_run.sh blaze FCtx1 ; ... blaze FCtx2
#      python analyses/human_brain/hardwick_cells.py <out>       (cells.tsv from the BLAZE whitelists)
#      ls <out>/reads/cdna_*.fa.gz | sed 's/.*cdna_//; s/.fa.gz//' > <out>/chunks.txt
#      sbatch --array=1-<n> analyses/human_brain/hardwick_run.sh align ; ... molecules ; sbatch ... combine
#SBATCH -J hardwick
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
set -euo pipefail
HW=/gpfs/commons/groups/knowles_lab/daknowles/JOLI/hardwick
OUT=${HW_OUT:-$HW}
PRESET=${PRESET:-map-hifi}
REF=/gpfs/commons/groups/knowles_lab/daknowles/JOLI/ref/gencode49
REPO=/gpfs/commons/home/daknowles/projects/JOLI/Isoform_quantification
MM=/nfs/sw/easybuild/software/minimap2/2.29/minimap2
T=${SLURM_CPUS_PER_TASK:-16}
mkdir -p $OUT/blaze $OUT/minimap2 $OUT/molecules
cd $REPO
case $1 in
  blaze)
    donor=$2
    declare -A NCELLS=([FCtx1]=7314 [FCtx2]=6486)
    declare -A IDX=([FCtx1]=1 [FCtx2]=2)
    D=$OUT/blaze/$donor
    mkdir -p $D/in
    awk -F'\t' -v s="${donor}_PacBio" '$2==s {print $1}' $OUT/pacbio/runs_pacbio.tsv | while read r; do
      ln -sf $OUT/pacbio/$r.fastq.gz $D/in/$r.fastq.gz; done
    ~/venv/blaze/bin/blaze --kit-version 3v3 --expect-cells ${NCELLS[$donor]} --threads $T --minimal_stdout \
      --output-prefix $D/ $D/in
    ~/venv/joli/bin/python analyses/human_brain/hardwick_reads.py $D/matched_reads.fastq.gz $OUT $donor ${IDX[$donor]} ;;
  align)
    k=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $OUT/chunks.txt)
    $MM -c -x $PRESET -N 100 -t $T $REF/spliceu.${PRESET#map-}.mmi $OUT/reads/cdna_$k.fa.gz 2> $OUT/minimap2/cdna_$k.log \
      | gzip -1 > $OUT/minimap2/cdna_$k.paf.gz ;;
  ont_dump)
    module load SRA-Toolkit/3.2.0-gompi-2023b
    mkdir -p $HW/ont/fastq
    fasterq-dump -e $T -t $HW/ont/fastq -O $HW/ont/fastq $HW/ont/$2.sra
    pigz -p $T $HW/ont/fastq/$2*.fastq ;;
  ont_blaze)
    donor=$2
    declare -A IDX=([FCtx1]=3 [FCtx2]=4)
    D=$HW/ont_quant/blaze/$donor
    mkdir -p $D/in
    awk -F'\t' -v s="${donor}_ONT" '$2==s {print $1}' $HW/runs.tsv | while read r; do
      for f in $HW/ont/fastq/$r*.fastq.gz; do ln -sf $f $D/in/; done; done
    ~/venv/blaze/bin/blaze --kit-version 3v3 --no-whitelisting --known-bc-list $HW/blaze/$donor/whitelist.csv \
      --threads $T --minimal_stdout --output-prefix $D/ $D/in
    ~/venv/joli/bin/python analyses/human_brain/hardwick_reads.py $D/matched_reads.fastq.gz $HW/ont_quant $donor ${IDX[$donor]} ;;
  molecules)
    k=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $OUT/chunks.txt)
    ~/venv/joli/bin/python analyses/kinnex_parse/molecules.py $OUT $REF chunk $k ;;
  combine)
    ~/venv/joli/bin/python analyses/kinnex_parse/molecules.py $OUT $REF combine ;;
esac
