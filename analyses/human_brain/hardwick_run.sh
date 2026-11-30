#!/bin/bash
# Hardwick et al. 2022 SnISOr-Seq PacBio (human frontal cortex, donors FCtx1 / FCtx2): single-nucleus long-read truth
# for the human-brain atlas.
#   blaze <donor>   BLAZE2 (10x 3' v3) on the donor's PacBio runs: barcode whitelist (expected nuclei from the paper),
#                   reads assigned to it, re-stranded; then hardwick_reads.py chunks
#   align           one task per chunk (chunks.txt): minimap2 map-hifi to the spliceu transcripts
#   molecules       one task per chunk: sense alignments joined to cells (kinnex_parse/molecules.py)
#   combine         one read per (cell, UMI); cell x gene counts; CellTypist Adult_Human_MTG labels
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
OUT=/gpfs/commons/groups/knowles_lab/daknowles/JOLI/hardwick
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
    $MM -c -x map-hifi -N 100 -t $T $REF/spliceu.hifi.mmi $OUT/reads/cdna_$k.fa.gz 2> $OUT/minimap2/cdna_$k.log \
      | gzip -1 > $OUT/minimap2/cdna_$k.paf.gz ;;
  molecules)
    k=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $OUT/chunks.txt)
    ~/venv/joli/bin/python analyses/kinnex_parse/molecules.py $OUT $REF chunk $k ;;
  combine)
    ~/venv/joli/bin/python analyses/kinnex_parse/molecules.py $OUT $REF combine
    module load python/3.12 2>/dev/null || true
    ~/venv/celltypist/bin/python analyses/kinnex_parse/celltypist_labels.py $OUT/molecules $OUT/celltypist.tsv 200 \
      Adult_Human_MTG.pkl ;;
esac
