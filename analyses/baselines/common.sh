# Shared paths and task lookup for the baseline scripts (sourced, not run).
# DATASET=sgnex (default): long-read tasks are the ONT cDNA and direct cDNA rows of sgnex/tasks.tsv (12 rows:
# H9 rep2-4 and HEYA8 rep1-3). DATASET=lrgasp: the PacBio poly(A) and CapTrap rows of lrgasp/tasks.tsv (12 rows:
# WTC11 and H1, LRGASP, SIRV Set 4), mapped to the same spike-in reference. Array index i selects the i-th row.
# Platform settings: MM_PRESET (minimap2), IQ_TYPE (IsoQuant --data_type), KAL_P (kallisto quant-tcc -P),
# MQ_PREP (miniQuant --long_reads_library_prep).
DATASET=${DATASET:-sgnex}
D=/gpfs/commons/groups/knowles_lab/daknowles/JOLI/sgnex
if [ "$DATASET" = lrgasp ]; then
  TASKS=/gpfs/commons/groups/knowles_lab/daknowles/JOLI/lrgasp/tasks.tsv
  B=/gpfs/commons/groups/knowles_lab/daknowles/JOLI/lrgasp/baselines
  LR_PROTOS="PacBio CapTrap"; MM_PRESET=map-hifi; IQ_TYPE=pacbio_ccs; KAL_P=PacBio; MQ_PREP=cDNA-PacBio
else
  TASKS=$D/tasks.tsv
  B=$D/baselines
  LR_PROTOS="cDNA directcDNA"; MM_PRESET=map-ont; IQ_TYPE=nanopore; KAL_P=ONT; MQ_PREP=cDNA-ONT
fi
T=/gpfs/commons/groups/knowles_lab/daknowles/JOLI/tools/bin
REF=$D/ref
CDNA=$REF/hg38_sequins_SIRV_ERCCs_longSIRVs_cdna.fa
GTF=$REF/hg38_sequins_SIRV_ERCCs_longSIRVs_v5_reformatted.gtf
GENOME=$REF/genome/hg38_sequins_SIRV_ERCCs_longSIRVs.fa
VENV=$HOME/venv/baselines
export PATH=$T:$PATH

lr_task() {  # sets cell rep proto reads for long-read task $1 (1-based)
  local row
  row=$(awk -F'\t' -v p="$LR_PROTOS" 'BEGIN {n = split(p, a, " "); for (i = 1; i <= n; i++) ok[a[i]] = 1} ok[$3]' $TASKS | sed -n "${1}p")
  IFS=$'\t' read -r cell rep proto reads _ <<< "$row"
  name=${cell}_rep${rep}_${proto}
}

sr_reads() {  # sets r1 r2 for the Illumina run of $cell $rep
  local row
  row=$(awk -F'\t' -v c=$cell -v r=$rep '$1==c && $2==r && $3=="Illumina"' $TASKS)
  IFS=$'\t' read -r _ _ _ r1 r2 <<< "$row"
}
