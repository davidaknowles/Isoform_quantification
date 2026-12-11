# Lab notebook

See `HANDOVER.md` for the code/data map left by the previous developer. This file records model components, findings and plans from the takeover onward.

## Current model (as inherited, 2026-10-27)

For sample $s \in \{1..S\}$ with transcript abundances $\theta_s \in \Delta^{T-1}$ ($T \approx 2\times10^5$ transcripts), reads are summarized as equivalence-class (EC) counts from `kallisto bus`/`bustools`. Each sample has its own EM. Samples are coupled by a shared prior $\theta_s \sim \mathrm{Dir}(\alpha)$, $\alpha \in \mathbb{R}_+^T$, with MAP M-step $\theta_{st} \propto n_{st} + \alpha_t$ where $n_{st}$ is the expected count of transcript $t$ in sample $s$.

- $\alpha$ is fit by Adam on the Dirichlet log-likelihood of the plug-in point estimates $\hat\theta_s$, with zeros floored to $10^{-10}$ (`JOLI_Kallisto/core/dirichlet_optimizer.py`). This is not a marginal likelihood, and it is the source of the $\alpha$ blow-ups (up to $1.9\times10^8$) and the `em_include_single_tx`/`gd_include_single_tx` workarounds.
- One concentration per transcript over the full transcriptome, so gene expression level and isoform usage share one prior and the mean and precision of each $\alpha_t$ are not separable.
- SR+LR combination: in `AT_code` (exp 2/5) SR and LR reads are pooled into one read dictionary with one $\theta$. `JOLI_Kallisto` has no joint SR+LR likelihood. SR and LR libraries can only enter as separate "samples" that share $\alpha$. Neither version models the different sampling of SR (fragments, proportional to $\theta_t \tilde{\ell}_t$ where $\tilde{\ell}_t$ is effective length) and LR (roughly one read per molecule, with length and 5'-truncation biases).
- The AT_code VI path (`--EM_type VI --dirichlet_process expectation_log_theta`) is the closest thing to a proper empirical Bayes fit of $\alpha$, since it uses $E_q[\log\theta]$.

## Findings

### 2026-10-27 Evaluation ground truth

The simulation (`sim_real_data`) provides three truths per sample: `sample{1,2}_gt.tsv` (generating abundances, ~150k expressed transcripts), `PB_sample*_gt.tsv` (realized LR read counts, ~71-79k transcripts) and `ill_sample*_gt.tsv` (RSEM estimate on simulated SR). `run_gt_comparison.py` scores against `PB_sample*_gt`, so a transcript that is expressed but drew no long reads counts as a false positive.

Across samples, the generating truth has Spearman 0.85 (union of nonzero), so the samples share substantial structure.

Re-scoring sim1 from the best inherited runs (SS = `exprmnt_2026_05_18__12_46_25`, MS = `exprmnt_2026_05_20__13_04_38`):

| | nonzero | FP vs PB GT | of those expressed in generating GT | FP TPM | Spearman vs generating GT | Pearson log1p vs generating GT |
|---|---|---|---|---|---|---|
| SS | 68,270 | 6,084 | 59% | 27,346 | 0.788 | 0.921 |
| MS | 85,351 | 16,066 | 72% | 9,197 | 0.830 | 0.936 |

Most MS "false positives" are expressed transcripts, and MS puts less total TPM on false positives than SS. Against the PB GT, MS is worse on GT-nonzero Spearman (0.814 vs 0.824) and Pearson (0.947 vs 0.967), so conclusions depend on which truth is used. Score against the generating truth from now on.

Within-gene isoform fractions ($\psi_t = \mathrm{TPM}_t / \sum_{t' \in g(t)} \mathrm{TPM}_{t'}$, genes with ≥2 transcripts and true gene TPM ≥1, ~12.7k genes) also favour MS (`analyses/sim_rescore.py`, `joli/evaluate.py`): sim1 $\psi$ Pearson 0.891 → 0.905, median per-gene total-variation error 0.162 → 0.140, major-isoform accuracy 0.757 → 0.777. JK SS reproduces lr-kallisto exactly.

### 2026-10-27 Packaging

`JOLI_Kallisto/core` is now the package `joli/` (relative imports, `pyproject.toml`, installed editable into a uv venv with CPU torch). The student's scripts and tests import `joli.*`. Two tests already failed on the original code (`test_JolitoKallisto.py` looks for `main_joli.py` in `test/`; `test_main_multisample_joli.py` calls an old signature); one stale attribute in `test_em_algorithm.py` was fixed. New tests are in `tests/` (pytest).

### 2026-10-27 Joint SR+LR likelihood (`joli/joint.py`)

Units $k$ have molar abundances $\theta_k \in \Delta^{T-1}$. Library $l$ observes $\mu_l = \sum_k \pi_{lk}\theta_k$, with $\pi \in \mathbb{R}_+^{L\times K}$ the molecule fractions of each unit in each library (one-hot for a library from one sample). A read of library $l$ falls in EC $e$ with probability $P(e \mid l) = \sum_{t\in e} \mu_{lt} c_{let} / \sum_t \mu_{lt} b_{lt}$, where $b_{lt}$ is the sampling rate of transcript $t$ (effective length for SR, 1 for LR) and $c_{let}$ the relative compatibility weight (1 for now; bias models enter through $b$ and $c$). With $b$ the effective length and $c=1$ this is kallisto's SR likelihood in molar units. The $-N_l \log B_l$ normaliser, $B_l = \sum_t \mu_{lt} b_{lt}$, is minorised by its tangent, giving the MM update $\theta_{kt} = (Z_{kt} + a_{kt})/(D_{kt} + \lambda_k)$ with $Z_{kt}$ the expected reads of $(k,t)$ summed over libraries, $D_{kt} = \sum_l N_l \pi_{lk} b_{lt}/B_l$, Dirichlet pseudo-counts $a_{kt}$, and $\lambda_k$ normalising. For one LR library this is JoliEM's MAP update. Tests check agreement with JoliEM (LR) and kallisto's $\rho$ (SR), monotone likelihood, recovery of mixture components, and that joint beats either platform on synthetic data.

Iterates use SQUAREM (scheme S3) with a fallback to the plain MM step when the extrapolated point has lower log posterior. On the 0.9M-read LR sample it reaches the plain-EM optimum (log-likelihood −8,018,894.43) in 372 MM steps (6 s) against ~2,000 plain steps. After convergence, transcripts with < 0.01 expected reads are zeroed and one more MM step is run (kallisto's finalRound): many MLEs sit on the simplex boundary, and without this the number of nonzero transcripts depends on the iteration count (73k at 500 plain steps, 66k at 2,000, 81k with SQUAREM). Spearman on the union of nonzero transcripts tracks this count (0.808 → 0.794 between 500 and 2,000 steps at near-identical likelihood), so it is a poor primary metric. Use log-Pearson, MARD and the $\psi$ metrics.

lr-kallisto's long-read EM (single-transcript ECs left out of the EM loop and added afterwards) is not the MLE. On sim1 LR its log-likelihood is −8,039,332 against −8,018,894 for the MLE, with lower log-Pearson to the generating truth (0.921 vs 0.925).

Simulation, SR+LR per sample against the generating truth (`analyses/sim_joint.py`, 9.5M SR pairs and 0.9M LR reads per sample, no cross-sample prior):

| sample | fit | log-Pearson | MARD | FN | FP | $\psi$ Pearson | gene TV median | major-isoform acc |
|---|---|---|---|---|---|---|---|---|
| sim1 | LR | 0.925 | 0.674 | 88,456 | 2,196 | 0.895 | 0.141 | 0.772 |
| sim1 | SR | 0.893 | 0.662 | 74,387 | 5,031 | 0.830 | 0.200 | 0.687 |
| sim1 | SR+LR | 0.933 | 0.608 | 71,442 | 4,156 | 0.899 | 0.125 | 0.780 |
| sim2 | LR | 0.921 | 0.642 | 83,525 | 2,214 | 0.893 | 0.143 | 0.765 |
| sim2 | SR | 0.885 | 0.642 | 71,635 | 4,802 | 0.828 | 0.209 | 0.678 |
| sim2 | SR+LR | 0.929 | 0.581 | 68,109 | 4,028 | 0.897 | 0.127 | 0.770 |

SR+LR improves on both platforms on every metric except FP count (between the two). SR alone is worse than LR for isoform fractions despite 10× the reads. Fits take 5 s (LR), 60–100 s (SR) and 11–23 s (SR+LR, LR resolves the ambiguity SR converges slowly on) in numpy.

### 2026-10-28 Read-level inputs: salmon for SR, minimap2 for LR

Bias models need per-read positions, which kallisto's TCCs drop. Two loaders now produce JointEM libraries from aligners:

- `joli/salmon_io.py` reads salmon's rich equivalence classes (`salmon quant --dumpEq --dumpEqWeights`) and its effective lengths (which absorb `--seqBias/--gcBias/--posBias`). The dumped weights are salmon's combined weights $v_{et} \propto w_{et}/l_t$ (auxiliary weight over effective length), normalised within the class. With $b_t = l_t$ and $c_{et} = v_{et} l_t$, salmon's own estimate is a fixed point of JointEM (expected reads agree to 80 of 9.8M); with $c_{et}=v_{et}$ the estimates disagree badly.
- `joli/paf.py` reads minimap2 transcriptome alignments (`-c -N 100`), keeps per read the alignments within a score threshold of the best, and collapses reads into ECs, optionally keyed by integer per-alignment features (exact for any bias model that depends on those features only).

The score threshold matters a lot. On the simulation the 0.95-of-best threshold (oarfish's default) admits isoforms differing by whole exons (median score gap among admitted non-best alignments 122) and gives LR-only log-Pearson 0.74. Keeping only best-score ties gives 0.96, well above lr-kallisto's TCCs (0.925). Soft weights $\exp(-\beta\,\Delta\mathrm{AS})$ collapsed into rich ECs do not recover this (0.83 even at $\beta=4$): averaging within a transcript set mixes tied reads with reads that have large gaps, the problem salmon's range factorisation addresses.

### 2026-10-28 Long-read truncation model (`joli/lr_bias.py`)

A read aligned to transcript $t$ of length $L_t$ at $[s,e)$ leaves $d_5 = s$ and $d_3 = L_t - e$ uncovered bases. $P(d_5, d_3 \mid t) = q_5(d_5 \mid L_t)\, q_3(d_3 \mid L_t)$ with $q(d\mid L) = (p_j/w_j)/F(L)$ for $d$ in bin $j$ of width $w_j$, $p \in \Delta^{J-1}$ over $J=19$ log-spaced bins, and $F(L) = \sum_j p_j o_j(L)$ the probability mass that fits in a transcript of length $L$ ($o_j(L)$ the fraction of bin $j$ below $L+1$). Weights enter JointEM as $c_{et} = q_5 q_3$. Given expected reads per alignment, the M-step maximises $\sum_j A_j \log p_j - \sum_t Z_t \log F_t(p)$ ($A_j$ expected reads in bin $j$, $Z_t$ expected reads of $t$), solved by the fixed point $p_j \propto A_j / \sum_t Z_t o_{tj}/F_t$ restricted to bins reachable by some expressed transcript. Outer iterations alternate this with warm-started JointEM runs. The model distinguishes a short isoform from the 3' end of a long one, which plain LR EM cannot. On a toy simulation of nested isoforms it cuts the L1 error from 1.03 to 0.08.

Simulation, LR input (`analyses/sim_lr_paf.py`, sim1; sim2 within 0.01):

| LR input | fit | log-Pearson | MARD | $\psi$ Pearson | gene TV median | major-isoform acc |
|---|---|---|---|---|---|---|
| lr-kallisto TCC | LR | 0.925 | 0.674 | 0.895 | 0.141 | 0.772 |
| minimap2, AS ≥ 0.95 best | LR | 0.740 | 0.752 | 0.721 | 0.327 | 0.567 |
| minimap2, best ties | LR | 0.961 | 0.582 | 0.935 | 0.053 | 0.865 |
| minimap2, best ties + truncation | LR | 0.968 | 0.573 | 0.942 | 0.041 | 0.872 |
| lr-kallisto TCC | SR+LR | 0.934 | 0.605 | 0.900 | 0.123 | 0.781 |
| minimap2, best ties | SR+LR | 0.955 | 0.547 | 0.922 | 0.082 | 0.819 |
| minimap2, best ties + truncation | SR+LR | 0.961 | 0.541 | 0.927 | 0.075 | 0.824 |

The learned profiles are 3'-anchored (87% of reads within 1 base of the 3' end) with 37% full length at the 5' end and the rest spread over 3–100 bases.

With the better LR input, adding SR now makes $\psi$ worse (gene TV 0.053 → 0.082), in every LR-depth stratum including genes with > 1,000 LR reads (0.001 → 0.004), so the SR contribution is biased rather than noisy. The SR generation itself matches the model: true SR read counts per transcript (recovered from RSEM read names) match truth × effective length within Poisson noise, start positions are uniform, and SR alone has the expected log-likelihood gap between MLE and truth (52k for ~81k nonzero transcripts). Gene-level SR and LR sampling rates agree with the truth within 3% across length deciles, and changing $b$ for the 100-nt poly(A) tail that the simulator's RSEM reference appends had no effect. Read-to-EC assignment is not the cause: on 500k simulated SR pairs with known origin, salmon's mapped set contains the true transcript for 99.98% of mapped reads. Convergence is not the cause either: a 30,000-iteration fit at relative tolerance 1e-4, started from the LR-only solution, reaches the same optimum (gene TV 0.082). Effective lengths are calibrated: replacing salmon's with RSEM's own, or with $l_t^{0.8}$ or $l_t^{1.2}$, is worse.

The cause is the simulation. The SR reads behave like a sample from the truth: the realized isoform fractions (true-origin counts over effective length) have gene TV 0.0173 against the truth, equal to the multinomial expectation for 10M reads (0.0174). The LR reads do not. The LR-only estimate has gene TV 0.004 for genes with 200–1,000 LR reads and 0.001 above 1,000, several times below the multinomial floor (≈ 0.015 at 500 reads). So the simulated LR molecules track the truth almost deterministically, which favours any estimator that reproduces the LR counts. On this simulation, comparisons of SR+LR against LR alone are biased towards LR, and SR+LR versus SR alone or versus other LR inputs remain valid. A fair simulation needs multinomial sampling of LR molecules. Spike-ins in real data (below) avoid the issue.

Short-read input (`analyses/sim_salmon.py`): salmon selective alignment is slightly better than kallisto (SR-only log-Pearson 0.898 vs 0.893, $\psi$ 0.835 vs 0.830; salmon's own quant.sf 0.901). Rich weights make no difference here. Salmon's bias correction slightly hurts (0.889), as expected for data simulated without bias.

### 2026-10-28 WTC11, four platforms on three biosamples

ENCSR450EXF (Illumina SE100), ENCSR507JOF (PacBio poly(A)), ENCSR309IKK (PacBio CapTrap) and ENCSR392BGY (ONT direct RNA) share biosamples ENCBS944CBA, ENCBS593PKA and ENCBS474NOC. Reference GENCODE v38. SR with salmon (genome decoys), LR with minimap2 (`analyses/wtc11/align.sh`, `quant.py`, `compare.py`).

Long-read platforms agree. PB vs ONT gives $\psi$ Pearson 0.94 and gene TV 0.08 (genes with ≥ 2 isoforms, ≥ 5 TPM in both). SR agrees with none of them ($\psi$ Pearson ≈ 0.59, gene TV ≈ 0.58) but is reproducible across biosamples ($\psi$ Pearson 0.97). The SR libraries are total RNA-seq (rRNA-depleted). 55–60% of reads map to transcripts rather than genome decoys, and 73% of SR TPM goes to misc_RNA (7SK/7SL), snRNA, ribozymes and snoRNAs, against 0% in PB. Retained-intron transcripts are 10% of the protein-coding plus retained-intron TPM in SR, against 2% in PB. Every WTC11 and H1 SR experiment in the student's ENCODE set is total RNA (the others are 32-nt PE), so WTC11 has no poly(A) SR partner for its LR. salmon's sequence and positional bias correction lowers SR–LR agreement further ($\psi$ Pearson 0.44).

The truncation model slightly lowers cross-platform LR agreement (PB vs ONT $\psi$ Pearson 0.941 → 0.920). Agreement is not accuracy, since plain models on two platforms can share the same error (e.g. assigning truncated reads to short isoforms). Real-data accuracy needs spike-ins with known isoform molarities: SIRVs in the WTC11 PacBio libraries, and SIRV/sequins in SG-NEx.

### 2026-10-28 WTC11 SIRV Set 4 ground truth

The WTC11 LR libraries carry Lexogen SIRV Set 4: 69 SIRV isoforms in 7 genes (mix E0) and 15 single-isoform long SIRVs (4–12 kb), all at 0.6 fmol, plus ERCCs. The truth is therefore $\psi = 1/n$ within each SIRV gene and equal molar abundance across all 84. LR reads were remapped to GENCODE v38 plus the spike-in transcripts (built from Lexogen's sequences and correct annotation) and scored with `analyses/wtc11/sirv_eval.py` (means over the three biosamples):

| fit | SIRV gene TV median | SD log abundance, 69 isoforms | long / isoform mean abundance |
|---|---|---|---|
| PB | 0.374 | 2.05 | 2.19 |
| PB, AS ≥ 0.95 best | 0.415 | 2.38 | 2.19 |
| PB + truncation | 0.319 | 1.56 | 2.19 |
| CT | 0.217 | 1.86 | 0.033 |
| CT, AS ≥ 0.95 best | 0.222 | 2.18 | 0.033 |
| CT + truncation | 0.209 | 1.40 | 0.033 |
| ONT dRNA | 0.131 | 1.22 | 0.22 |
| ONT dRNA, AS ≥ 0.95 best | 0.206 | 1.73 | 0.22 |
| ONT dRNA + truncation | 0.123 | 0.40 | 0.22 |

On spike-ins with known molarity, best-score ties beat the 0.95 threshold on every platform, and the truncation model improves every platform (for ONT the spread of log abundances drops from 1.22 to 0.40). Long SIRVs are over-sampled 2× by PacBio poly(A), under-sampled 30× by CapTrap and 5× by ONT direct RNA, so length-dependent sampling is large and platform specific. A per-library length bias $b_t = \exp(x_t^\top w)$ (`LengthBias` in `joli/lr_bias.py`, piecewise-linear in $\log L_t$) is identifiable only when $\theta$ is shared with a library whose rates are fixed, e.g. poly(A) SR with effective lengths, or several LR protocols on one RNA sample. PacBio remains far from the truth even with truncation (TV 0.32), possibly from PCR and size selection in library prep.

### 2026-10-29 SG-NEx spike-ins: SR, three ONT protocols, joint fits

SG-NEx H9 (SIRV Set 4: equimolar isoforms and long SIRVs) and HEYA8 (sequins Mix A v2 and SIRV Set 1 mix E2, isoforms at known unequal ratios), three replicates each, poly(A) Illumina PE150 (salmon) and ONT direct RNA, direct cDNA and PCR-cDNA (minimap2, best-score ties). Scored with `analyses/sgnex/spikein_eval.py` (means over replicates; gene TV median of isoform fractions against truth, and Pearson / SD of log abundance ratio across the mix's transcripts; SIRV-4 truth is constant, so its Pearson is undefined):

| fit | SIRV-4 TV | SIRV-4 SD log | sequins TV | sequins log-Pearson | SIRV E2 TV | SIRV E2 log-Pearson |
|---|---|---|---|---|---|---|
| SR | 0.260 | 1.80 | 0.133 | 0.900 | 0.246 | 0.832 |
| SR, salmon bias correction | 0.253 | 1.83 | 0.122 | 0.894 | 0.293 | 0.825 |
| dRNA | 0.113 | 1.97 | 0.240 | 0.699 | 0.118 | 0.664 |
| dRNA + trunc | **0.100** | 1.72 | 0.243 | 0.690 | **0.076** | **0.857** |
| SR + dRNA + trunc | 0.217 | 1.78 | 0.115 | 0.896 | 0.219 | 0.838 |
| dcDNA | 0.235 | 2.12 | 0.074 | 0.947 | 0.245 | 0.579 |
| dcDNA + trunc | 0.170 | **1.44** | 0.077 | **0.948** | 0.186 | 0.837 |
| SR + dcDNA + trunc | 0.136 | 1.61 | 0.099 | 0.910 | 0.215 | 0.855 |
| PCR-cDNA | 0.363 | 2.23 | 0.120 | 0.939 | 0.254 | 0.564 |
| PCR-cDNA + trunc | 0.263 | 1.62 | 0.123 | 0.938 | 0.249 | 0.777 |
| SR + PCR-cDNA + trunc | 0.134 | 1.57 | **0.070** | 0.914 | 0.143 | 0.856 |
| SR + all LR + trunc + length | 0.175 | 1.59 | 0.101 | 0.919 | 0.206 | 0.851 |

(dRNA detects few sequins: 120 of 164 at zero, so its sequin columns reflect depth.) Adding a length-bias term to an SR + LR fit makes every mix worse (e.g. SIRV-4 TV with dcDNA 0.136 → 0.215).

Findings. (1) The truncation model improves every ONT protocol on SIRVs, most in abundance (SIRV E2 log-Pearson 0.66 → 0.86 dRNA, 0.58 → 0.84 dcDNA, 0.56 → 0.78 PCR-cDNA), replicating the WTC11 SIRV result. (2) Joint SR + LR beats both inputs for the PCR-cDNA protocol on SIRV-4 and sequins and is better than SR alone throughout, but with direct RNA (the most accurate LR here) adding SR makes isoform fractions much worse (SIRV E2 TV 0.076 → 0.219): SR has tens of times more reads and its own isoform-level bias dominates the joint likelihood. (3) The length-bias term, with SR as the fixed reference, pulls LR towards SR's own biases. Decision (2026-10-29): ONT direct RNA is dropped as an LR input (too low throughput); the LR work uses cDNA protocols (PacBio, Kinnex, ONT direct cDNA and PCR-cDNA), where joint SR + LR helps. The next modelling steps are an SR bias model that is not taken as truth (e.g. SR positional/fragment model fitted jointly, or tempering SR's likelihood by an estimated weight) and treating no platform as the fixed length reference.

### 2026-10-28 Parse single-cell processing with salmon/alevin-fry

Parse short reads go through a patched salmon 1.10.3 (`salmon alevin --splitseqV2 --rad`, patch from tealeaf) whose RAD records carry, per alignment, the score, start, end and transcript length, then a patched alevin-fry 0.16 that parses those records and dumps transcript-level ECs (t2t map) with per-UMI probability vectors. Read positions are therefore kept for a primer-specific positional model. Cells come from tealeaf's per-series recipes: each 24-nt barcode (bc3+bc2+bc1, salmon's `--splitseqV2` order) is tagged with subject, cell type and RT primer, and alevin-fry's permit list is restricted to those barcodes (`--valid-bc`). The poly(dT) and random-hexamer halves of a cell stay separate barcodes.

Reference: GENCODE v49 basic (280,000 spliced transcripts, as in tealeaf's PBMC work) plus one unspliced target per gene spanning the gene (78,691), without genome decoys because salmon's RAD mode rejects decoy indices. Comprehensive v49 has 507k transcripts, mostly new lncRNA models, and would make 150-nt reads much more ambiguous.

`joli/alevin.py` sums per-cell EC counts into pseudobulk libraries (subject × cell type × primer), pooling ECs across sublibraries by transcript set. Poly(dT) libraries get $b_t = 1$ (one 3' priming site per molecule) and random-hexamer libraries $b_t$ = effective length. The two primer libraries of a group share one unit $\theta$, so `LengthBias` can learn the hexamer library's departure from that with poly(dT) as reference. Positional ($c$) models from the RAD positions are the next step.

Checks on 200k read pairs of GSE246624 (WT mini, 2 donors): `--softclip` (for reads starting with the template-switch oligo) raises the mapping rate from 52.8% to 55.0%. Forward alignments give 76k reads under labelled barcodes against 19k reverse, consistent with read 1 being sense. Of the UMIs, 69% (poly(dT)) and 71% (random hexamer) fall in ECs of unspliced targets only, 20–23% in ECs mixing spliced and unspliced targets (exonic reads), and 8–9% in spliced-only ECs (junction reads). The unspliced-only UMIs are spread over long genes (top 15 genes hold 5%: LINC-PINT, FYN, ARHGAP15, BACH2, …), i.e. intronic reads from pre-mRNA and internal priming, not an artefact of a few loci. `alevin-fry view` cannot parse the patched records (it assumes the standard layout), so reading positions needs a RAD reader for the 5-tag records.

### 2026-10-28 RAD positions, Parse position model, first primer comparison

`rust/radpos` dumps the patched RAD records (score, start, end, transcript length per alignment) to flat arrays; counts match salmon (109,930 mapped reads on the 200k-pair subset) and alevin-fry (76,083 reads in 5,242 cells). `joli/rad.py` keeps one read per (cell, UMI), within 0.2% of alevin-fry's UMI count, and builds pseudobulk libraries keyed by binned position. `ReadPositionModel` (in `joli/lr_bias.py`) learns the read-start distribution: distance to the 3' end in bases for poly(dT), relative position for random hexamers; `fit_bias` sets $c_{et} = b_t\, q(\text{position} \mid t)$. On spliced transcripts poly(dT) reads pile up at 3' ends (18% of starts in the last tenth) while hexamer reads lean 5' (3% in the last tenth). On a toy alternative-poly(A) simulation the position model cuts the L1 error from 1.01 to 0.06.

First primer comparison (`analyses/parse/position_fit.py`, GSE246624, 5% of molecules, 21 subject × cell type units with ≥ 200 cells, 40k–580k molecules per primer library): poly(dT)-only and hexamer-only fits barely agree, even at the gene level (log-Pearson 0.27–0.40 over genes > 50 TPM). With position models, $\psi$ Pearson 0.17 → 0.25 and gene TV 0.98 → 0.95, so the comparison is dominated by something else. Two causes:

- Unspliced targets take 83–87% of the poly(dT) TPM but 28–31% of the hexamer TPM. With $b_t = 1$ for poly(dT) every intronic UMI counts as a whole pre-mRNA molecule, but intronic poly(dT) reads come mostly from internal priming at A-rich stretches along the gene body, at a rate that grows with length like hexamer priming. Unspliced targets need a length-proportional rate under poly(dT) as well, with a learned scale (internal priming events per base relative to one 3' priming per molecule), identifiable when poly(dT) and hexamer libraries share $\theta$. Planned as extra covariates in `LengthBias` (an unspliced indicator times log length).
- Depth: about 15% of UMIs are spliced-informative, so a 5% subsample leaves a few spliced molecules per gene per library. The comparison needs all molecules and genes restricted by coverage.

### 2026-10-31 Jointly fitted SR fragment model on SG-NEx spike-ins

`FragmentModel` (fragment-length distribution and relative-start coverage profile, effective lengths from the fitted fld) on salmon fragment alignments (`--writeMappings`, 30–41M fragments per replicate), fitted jointly with the ONT cDNA libraries (truncation model on LR). Means over replicates, against the salmon-EC SR runs:

| fit | SIRV-4 TV | sequins TV | sequins log-Pearson | SIRV E2 TV | SIRV E2 log-Pearson |
|---|---|---|---|---|---|
| dcDNA + trunc (LR alone) | 0.170 | 0.077 | 0.948 | 0.186 | 0.837 |
| SR (salmon ECs) + dcDNA + trunc | 0.136 | 0.099 | 0.910 | 0.215 | 0.855 |
| SR fragment model + dcDNA + trunc | 0.168 | 0.079 | 0.916 | **0.157** | 0.772 |
| SR (salmon ECs) + PCR-cDNA + trunc | 0.134 | 0.070 | 0.914 | 0.143 | 0.856 |
| SR fragment model + PCR-cDNA + trunc | 0.148 | 0.067 | 0.918 | 0.145 | 0.816 |
| SR fragment model + both LR + trunc | 0.143 | **0.064** | 0.925 | **0.132** | 0.820 |

With the fragment model, adding SR to direct cDNA now improves SIRV E2 isoform fractions over LR alone (0.186 → 0.157; with salmon ECs SR made them worse, 0.215), and SR + both LR protocols gives the best isoform fractions on sequins and SIRV E2. On SIRV-4 it is mixed (0.136 → 0.168 with dcDNA), and abundance accuracy drops on SIRV E2 (log-Pearson 0.855 → 0.772–0.820), probably from what the fragment model leaves out relative to salmon (sequence and GC bias, alignment-score weights) and its midpoint approximation of effective lengths.

### 2026-10-30 Parse primers on all molecules; first Parse + Kinnex cell-type fit

Primer comparison on all GSE246624 molecules (65M and 59M; 2.4M poly(dT) and 1.5M hexamer molecules per median library) with the unspliced-rate fix: gene-level agreement of poly(dT)-only and hexamer-only fits rises from 0.27–0.40 (5%, old rates) to 0.70 (log-Pearson over genes > 10 TPM in both). The joint poly(dT) + hexamer fits learn log κ = −8.6 (−8.2 with position models), i.e. about 2e-4 internal-priming reads per base of pre-mRNA relative to one 3' priming per molecule, and put 43–48% of TPM on unspliced targets (hexamer alone: 32%). Isoform-level agreement stays poor: $\psi$ Pearson 0.25 → 0.32 and gene TV median 0.85 → 0.74 with the position models (major isoform 0.18 → 0.23).

First joint fit of Parse SR (GSE246624, 10% of molecules, 60 libraries) and Kinnex Parse LR (25% of molecules, 20.2M in labelled cells, 28 libraries) over 15 CellTypist types (11 on both platforms). SR-only and LR-only isoform fractions per cell type agree poorly ($\psi$ Pearson 0.25–0.56, gene TV 0.54–0.96), best for the largest type (Tcm/naive helper T: 0.55, 0.54), and the bias models do not change this (0.345 → 0.352 mean $\psi$ Pearson). Fits with bias models stop at the 5,000-step cap. The learned LR length curves (relative to SR poly(dT)) rise about fourfold from 300 nt to 16 kb for poly(dT) and are flat for hexamer.

Interpretation: the per-gene isoform comparison is dominated by isoforms that a platform cannot tell apart. With short reads (Parse SR, 3' or partial coverage) and short cDNAs (Kinnex Parse median 340 nt) many isoforms fall in the same ECs, the MLE puts their mass on an arbitrary member, and two platforms disagree even when both fit their data. Agreement scales with depth (best for the largest cell type). Next: score agreement on identifiable groups (isoforms merged where a platform's ECs never separate them), with posterior uncertainty, and add a cross-unit prior so small cell types borrow from related ones.

### 2026-11-01 Anchored censored-length read-end model (`AnchoredTruncationModel`)

The independent end-profile model $q_5(d_5 \mid L)\, q_3(d_3 \mid L)$ uses one profile shape for every transcript length, truncated at $L$. Its fitted profiles put 85–99% of their mass in the last bin (10–30 kb) on WTC11, SG-NEx and Kinnex 10x. Part of this is representation: $p$ is the untruncated bin mass, and if 5% of reads on 12 kb transcripts fall in the 20 kb-wide last bin the fixed point gives $p_{\text{last}} \approx 0.34$. The other part is misfit: real truncation comes from a molecule length distribution, so full-length fractions fall with $L$, which independent profiles cannot express.

New model, a mixture over anchors $k \in$ {3', 5'} (optionally "internal") with weights $\pi_k$. For a 3'-anchored read, $d_3 \sim q_a$ (an EndProfile over $d_3 \le L$), the molecule length $R \sim g$ (binned density over read length), $m = L - d_3$, and $P(d_5, d_3 \mid t) = q_a(d_3 \mid L) [S(m - \delta)\, e(d_5) 1\{d_5 < \delta\} + g(m - d_5) 1\{d_5 \ge \delta\}]$, with $S$ the survival function of $g$, $e$ a distribution over $[0, \delta)$ and $\delta = 50$. The 5'-anchored component swaps the ends. The internal component places reads of length $r \sim g_i$ (truncated at $L$) uniformly, $g_i(r) / G_i(L) / (L - r + 1)$. M-step: responsibilities, $\pi$ from their totals, $q_a$ by the truncated-multinomial fixed point, $e$ by weighted histogram, $g$ by the self-consistency (Turnbull) estimator with full-length reads right-censored at $m - \delta$. Features per alignment are the $d_5$, $d_3$ and aligned-length bins.

Results:
- Simulation (nested isoform pairs 0.8–15 kb, 3'-anchored reads, lognormal molecule length with median 1.2 kb): isoform TV 0.442 without a read-end model, 0.125 with independent profiles, 0.062 with the anchored mixture, 0.049 with the anchor fixed at 3'. The fitted full-length fraction matches the simulated one at 1 and 3 kb.
- WTC11 SIRV-4 (ENCBS944CBA): higher log-likelihood than independent profiles for every platform (PB +3.1e5, CT +3.8e5, ONT +1.9e5). SIRV metrics are unchanged for PB and CT, and ONT gene TV goes 0.129 → 0.125. The SIRV-4 isoforms are ≤ 2.5 kb, where the two models agree. Learned $\pi$ (3', 5'): CapTrap 0.26/0.74 (cap-trapped), ONT 0.50/0.50, PB 0.39/0.61 (both ends mostly reached, so $\pi$ is weakly identified). Against empirical full-length fractions of unique reads on single-isoform genes, the anchored model fits CT and ONT at long lengths (4 kb: 0.027/0.058 vs 0.036/0.065 empirical; independent 0.17/0.18) but underestimates full-length rates for short transcripts on all platforms (700 nt: 0.64–0.72 vs 0.78–0.84) and for long PB transcripts (10 kb: 0.04 vs 0.21). The internal component adds 1–3e4 log-likelihood and changes no metric, so it stays off by default.
- SG-NEx (4 of 6 replicates so far): equal or slightly better than independent profiles on every mix. Largest change on sequins with direct cDNA, gene TV 0.084 → 0.072 (no read-end model 0.071: independent profiles had hurt). SIRV E2 SRfrag+allLR abundance log-Pearson 0.821 → 0.826.
- Kinnex 10x + Parse joint fit (same subsample as before): LR-only log-likelihood −9.194e8 → −9.041e8. Predicted full-length fraction 0.79 at 500 nt, 0.35–0.42 at 1 kb, 0.07–0.12 at 2 kb; median molecule length 0.9–1.0 kb. $\pi_{5'} \approx 0.7$ for both kits. Not fixed: the joint fit's log-likelihood still rises ~1.3e6 per outer iteration, SR $\log\kappa = -1.17$ (Parse primer fits give −8.6), and unspliced targets get ~0 TPM in the LR fit (joint mean 0.6%).

Parse SR coverage check: on single-spliced-isoform genes of 2–4 kb only 30% of poly(dT) molecules lie within 500 nt of the 3' end (hexamer 9%), and 76% of poly(dT) molecules on 4–8 kb transcripts are > 2 kb from it. Parse poly(dT) coverage is broad, so the SR poly(dT) profile's mass at large distances reflects the data.

### 2026-11-02 Unspliced scale in the Parse + Kinnex 10x joint fit; 10x read ends

SG-NEx with all six replicates: the anchored read-end model is equal to or better than independent end profiles on every mix and protocol (sequins direct cDNA gene TV 0.077 → 0.073; SIRV E2 SRfrag+allLR SD of log ratio 1.173 → 1.145, log-Pearson 0.820 → 0.825).

The joint fit had unspliced targets at ~0 TPM, a log-likelihood rising ~1.3e6 per outer iteration, SR $\log\kappa = -1.17$ and LR length curves rising 0.53 → 1.5 from 300 nt to 8 kb. Cause: poly(dT) base rates on unspliced targets were $L - r + 1$ (one internal priming per base), and the LR LengthBias kept its unspliced coefficient near 0 with ridge 1, so unspliced molar abundances were pushed down by about $1/\kappa$. The LR likelihood depends on unspliced abundance and scale only through their product, so alternating updates move slowly along that ridge. Fix: `primer_rates(..., kappa)` with base $\kappa_0 = e^{-8.6}$ (the Parse poly(dT)-vs-hexamer estimate) for SR and LR poly(dT), and ridge 1e-3 on the unspliced columns (`LengthBias(ridge_extra=)`), so the learned scales are corrections to $\kappa_0$.

Result (same subsample, 76 SR + 139 LR libraries, 21 units): joint log-likelihood −1.147e9 → −1.131e9; per-outer increments fall from 1.3e6 to 6e4 (the final run still reaches the 5,000-step cap). Unspliced TPM share per cell type 8–32% (median 22%; LR-only 6%, where the scale is not identifiable). Learned scales: SR poly(dT) $\log\kappa = -8.6 + 1.30 = -7.3$, LR poly(dT) $-8.6 - 0.9 = -9.5$ (both kits). The LR length curves are now flat (0.81–1.27 between 300 nt and 16 kb): the earlier rise compensated for the unspliced misfit.

10x Kinnex read ends on single-isoform genes (one chunk per kit): for 1–2 kb transcripts, 57% of 3'-kit reads (5' kit 31%) reach the annotated 5' end but stop ≥ 50 nt short of the annotated 3' end, against 16% (28%) reaching only the 3' end; full-length 13% (31%). Median aligned length 631 (719) nt. The cDNA reaches the template-switch end, while its poly(A) end is often upstream of GENCODE's 3' end (proximal poly(A) sites or internal priming), hence $\pi_{5'} \approx 0.7$ in the anchored model. Modelling 3' ends as poly(A)-site choice within an isoform is a possible extension.

### 2026-11-02 Stopping rule for weakly identified joint fits

The theta rule (no theta above 1e-8 changing by > 1%) let the joint Parse + Kinnex fit run to the 5,000-step cap while the log posterior had settled: theta drifts along nearly flat directions. `JointEM.run(ll_rel_tol=)` also stops when an iterate raises the log posterior by less than `ll_rel_tol` × |log posterior|; the joint script uses 1e-10 (< 0.1 nat per iterate at |ll| ≈ 1e9), a 20,000-step cap, and starts the bias-model fit from the joint_plain solution. Same data and models: wall time 64 → 35 min (16 cores), final fits LR 2,437 → 118 steps and joint 1,669–5,002 → 157 steps, all converged; final joint log-likelihood 49 nats below the 5,000-step run (of 1.1e9). Against that run, TPM TV per cell type has mean 0.0009 and max 0.006, log-Pearson over transcripts > 1 TPM 0.99.

### 2026-11-03 Held-out long-read likelihood (Parse SR + Kinnex 10x LR)

Design (`analyses/parse/heldout_lr.py`): a fixed random 10% of LR molecules of every LR library is held out (88.7M molecules, 139 libraries). Fits use nested training fractions of LR molecules (1, 5, 20, 90%) with all SR: LR alone (read-end model per kit) and joint (all bias models). Each held-out library is scored at the fit's abundances for its cell type and the fit's LR bias models for its kit, $\sum_e n_e \log \sum_t \mu_t c_{et} - N \log \sum_t \mu_t b_t$, with abundances smoothed by $\epsilon$ of a uniform distribution. Both fits score the same observations (ECs with read-end features) under proper densities.

Result (log-likelihood per held-out molecule, joint − LR, $\epsilon = 10^{-6}$ / $10^{-9}$): 1% −0.091 / −0.006, 5% −0.077 / −0.061, 20% −0.034 / −0.031, 90% −0.009 / −0.009. The joint fit leaves fewer held-out molecules on zero-abundance transcripts (1%: 1.1% vs 2.4%; 5%: 0.43% vs 0.66%) but lowers the likelihood overall. Per cell type, the gain is positive where LR is sparse and negative where it is abundant: at 1% NK +2.4, pDC +1.2, plasma cells +0.95, CRTAM+ γδ T +7.6 nats per molecule, but classical monocytes −0.14 and naive helper T −0.41; the large types dominate the total. Interpretation: one abundance vector per cell type shared by SR (Parse donors) and LR (10x donors) forces a compromise where LR alone is informative, so donor/platform deviations need modelling (design matrix with library-level effects), or SR should inform LR through a prior rather than a shared $\theta$. A within-gene score (reads given their gene, single-gene ECs: 82.3M of 88.7M held-out molecules) separates isoform choice from gene-level expression differences. Joint − LR per molecule, within-gene ($\epsilon = 10^{-6}$ / $10^{-9}$): 1% −0.041 / +0.002, 5% −0.024 / −0.016, 20% −0.0085 / −0.0071, 90% −0.0024 / −0.0022. So 55–75% of the overall loss is gene-level (expression differing between the Parse SR donors/platform and the 10x LR donors), and the remainder is within-gene. Per cell type (within-gene, 1%): NK +0.33, CD16− NK +0.39, age-associated B +0.27, pDC +0.23, MAIT +0.23, plasma +0.19; naive helper T −0.27, CD16+ NK −0.08, classical monocytes −0.05. Fits and LR bias models are saved per training fraction for rescoring.

Platform-specific gene totals (`joint_gene`; `JointEM(tie=, groups=)`, units cell type × platform with $\theta_{ut} = G_{u,g(t)} \psi_{k(u),t}$, unspliced targets as separate groups): joint_gene − LR per held-out molecule ($\epsilon = 10^{-6}$ / $10^{-9}$), all: 1% +0.004 / +0.039, 5% −0.006 / +0.001, 20% −0.001 / −0.000, 90% +0.000 / +0.000; within-gene: 1% +0.002 / +0.031, 5% −0.007 / −0.001, 20% −0.002 / −0.001, 90% −0.000 / −0.000. Decoupling gene totals removes most of the joint fit's loss, within genes as well as overall (in simulation, gene-level shifts alone did not bias within-gene fractions of a shared $\theta$; on real data they do, presumably through ECs shared between genes or between spliced and unspliced targets). Per cell type at 1%, joint_gene is positive for 18 of 21 types (within-gene: NK +0.28, CD16− NK +0.24, plasma +0.18, MAIT +0.16, pDC +0.15), with remaining losses in naive helper T (−0.09 within-gene at 1%, −0.05 at 5%) and CD16+ NK (−0.04 at 5%). But the large gains of the shared fit for sparse types (overall NK +2.4, CRTAM+ γδ T +7.6 at 1%) shrink to +0.3 / +0.05: those came from SR informing LR gene totals, which joint_gene discards. Net effect is close to zero at every depth. Next: partial pooling (platform deviations shrunk towards a shared cell-type profile), at gene level and/or transcript level.

Partial pooling (`JointEM(pool=, pool_tau=)`, units cell type × platform tied by cell type). Gene level: $\theta_{ut} = G_{ug}\psi_{kt}$ with shared within-gene fractions and $\log G_{ug} \sim N(\log H_{kg} + s_u, \tau^2)$. Transcript level: $\log\theta_{ut} \sim N(\eta_{kt} + c_u, \tau^2)$. MAP by MM: the profile ($H$, $s$ or $\eta$, $c$) is maximised at each M-step input (closed form, since units of a tie group share their active set), and each log abundance is set to the exact maximiser of $Z x - D e^x - (x - m)^2/(2\tau^2)$, $x = c - W(\tau^2 D e^c)$ with $c = m + \tau^2 Z$ and $W$ the Lambert W function (compiled kernel). Two bugs found on the way: the pooling settings clashed with the E-step thread pool attribute, and a profile state stored across M-steps made the objective non-monotone so that the stopping rule ended every pooled run at the minimum step count. M-step at 40 units: transcript level 9.5 → 0.9 s, gene level 2.05 → 0.55 s.

Held-out LR log-likelihood per molecule, fit − LR ($\epsilon = 10^{-6}$), at 1 / 5 / 20% LR training:

| fit | all | within gene |
|---|---|---|
| joint (shared) | −0.091 / −0.077 / −0.034 | −0.041 / −0.024 / −0.0085 |
| joint_gene | +0.004 / −0.006 / −0.001 | +0.002 / −0.007 / −0.002 |
| gene pooling, τ = 0.3 / 1 / 3 | +0.088 / +0.103 / +0.096 at 1%; +0.011 at 5%, +0.0016 at 20% (τ = 1) | +0.028 / +0.034 / +0.032 at 1%; −0.001 at 5% and 20% (τ = 1) |
| transcript pooling, τ = 0.3 / 1 / 3 | +0.124 / +0.143 / +0.137 at 1%; +0.025 at 5%, +0.0047 at 20% (τ = 1) | +0.068 / +0.077 / +0.075 at 1%; +0.014 at 5%, +0.0022 at 20% (τ = 1) |

Transcript-level pooling with τ = 1 is best at every depth and score, and the only model that also gains within genes when LR is plentiful; results vary little with τ. Per cell type (transcript pooling, τ = 1): positive overall for 19 of 21 types at every depth and within genes for 18, 18 and 19 of 21 at 1, 5 and 20%; at 1% within genes NK +0.59, MAIT +0.56, CD16− NK +0.56, effector helper T +0.51, regulatory T +0.49; the large types are now small positives (naive helper T +0.08, classical monocytes +0.01). Remaining losses are small: CD8a/a (−0.04 overall at 1%), cycling T (−0.02), and CRTAM+ γδ T within genes at 1% and 5% (−1.13, −0.32; ~5,000 held-out molecules). Short reads improve prediction of held-out long reads once platform differences are modelled as shrunken transcript-level deviations rather than a hard-shared abundance.

Default joint fit on all data (`joint_celltype.py`: joint = transcript-level pooling, τ = 1, warm-started from joint_shared): 671M EC positions, 3 h 15 min on 16 cores, peak 99 GB; the pooled fit took 7,420 s (8 outer iterations, final run 3,439 MM steps), all fits converged. SR poly(dT) unspliced scale correction 1.59 (shared) → 0.16 (pooled). Pooled units differ strongly between platforms in pre-mRNA: unspliced TPM share median 0.50 for SR units (Parse whole cells, hexamer priming) and 0.06 for LR units (10x full-length cDNA), consensus 0.22 (shared fit 0.15). Within-gene isoform fractions (spliced, genes > 10 TPM in both) differ between a cell type's SR and LR units by median gene TV 0.29 (0.12–0.41), which includes isoforms SR cannot separate; the consensus differs from the shared fit by median gene TV 0.11. CD8a/a and cycling T cells have only one platform, so their consensus equals that unit.

### 2026-11-10 Design prior across cell types and platforms; convergence

Model (`JointEM(pool="design")`): for units u = (cell type, platform), $\log\theta_{ut} = c_u + X_u B_t + \epsilon_{ut}$, $\epsilon \sim N(0, \tau^2)$, with $X_u$ (D) coding intercept (flat), LR platform (flat), lineage (T/NK, B, myeloid; sd 2) and cell type (sd $\sigma_{ct}$), $B_t$ (D) the effects of transcript t, $c_u$ free unit offsets. Every unit is active on every transcript seen in some library, so transcripts without reads in a unit are shrunk by its expected-read term towards the lineage and global profiles, and the profile is one closed-form ridge solve for all transcripts.

Held-out LR log-likelihood per molecule, fit − LR ($\epsilon = 10^{-6}$), 1 / 5 / 20% LR training, τ = 1:

| fit | all | within gene |
|---|---|---|
| transcript pooling | +0.143 / +0.025 / +0.0047 | +0.077 / +0.014 / +0.0022 |
| design, σ_ct = 0.5 | +0.284 / +0.076 / +0.022 | +0.210 / +0.063 / +0.019 |
| design, σ_ct = 1 | +0.282 / +0.076 / +0.022 | +0.208 / +0.062 / +0.018 |
| design, σ_ct = 2 | +0.277 / +0.074 / +0.021 | +0.204 / +0.060 / +0.018 |

The design prior roughly doubles to quadruples the gain and is positive for all 21 cell types at 1%, including the two without SR (CD8a/a +5.6, cycling T +1.16 overall) and CRTAM+ γδ T within genes (+1.03, was −1.13). σ_ct matters little (0.5 marginally best). Part of the gain is that the design model leaves almost no held-out molecules at zero probability (0.01% vs 0.26% for transcript pooling at 1%); with $\epsilon = 10^{-9}$ all gains grow (design +0.45 / +0.33 overall / within gene at 1%, transcript pooling +0.23 / +0.12). A rescoring restricted to molecules with positive probability under every fit (fits.pkl are saved) would separate the two effects.

Convergence. The design fits needed 7,800–10,700 MM steps in the final run (old code: one profile/update alternation per M-step, SQUAREM). Simulation (6 cell types × 2 platforms) located the cause in the M-step coupling: 1,980 MM steps with one alternation, 711 with ten, 111 with an exact per-transcript M-step (batched Newton on the 40-unit surrogate with B profiled out, $Q = (I - X\,\mathrm{proj})/\tau^2$), which however costs ~70 s per step at full size. Anderson acceleration (memory 5, in log θ, rejecting candidates that lower the log posterior) gave 119 steps with one alternation and 63 with three in simulation, and 103 vs 1,893 for transcript pooling; gene pooling and unpooled fits stayed faster with SQUAREM. On real data (smoke scale: 1% SR, 0.5% LR) the gain was much smaller: the pooled joint fit's MM steps fell from 3,482 to 2,220 (36%), and wall time rose (1,480 → 3,353 s EM, partly a slower node, partly Anderson's per-step overhead on 40 × T arrays). Real-data slowness is mostly EM-type (isoform ambiguity across 215 libraries) inside the outer bias loop, not prior coupling.

Rescore without smoothing (`analyses/parse/heldout_rescore.py`, `JointEM.ec_logprob`): every saved fit scored on the held-out ECs with positive probability under all fits of that training fraction (97.6%, 99.3%, 99.8%, 99.95% of held-out molecules at 1, 5, 20, 90%; within gene 98.3–99.96%). Fit − LR per molecule, all / within gene:

| fit | 1% | 5% | 20% |
|---|---|---|---|
| joint (shared) | −0.255 / −0.132 | −0.106 / −0.041 | −0.038 / −0.011 |
| joint_gene | −0.047 / −0.052 | −0.015 / −0.017 | −0.003 / −0.004 |
| gene pooling τ = 1 | −0.051 / −0.052 | −0.016 / −0.017 | −0.003 / −0.004 |
| transcript pooling τ = 0.3 | −0.036 / −0.022 | −0.010 / −0.006 | −0.002 / −0.002 |
| transcript pooling τ = 1 | −0.041 / −0.041 | −0.016 / −0.017 | −0.005 / −0.006 |
| design σ_ct = 0.5 / 1 / 2 | +0.010 / +0.011 | +0.004 / +0.004 | +0.002 / +0.002 |

So the pooling gains under $\epsilon$-smoothing came from the 0.05–2.4% of held-out molecules that LR alone leaves at zero probability (transcripts unseen in its training reads), which the smoothing penalises heavily; on the molecules every fit can explain, platform pooling loses to LR alone, and only the design prior gains, modestly (+0.010 per molecule at 1%, +0.002 at 20%). Interpretation: on the common molecules SR still pulls LR-relevant abundances away from what held-out LR prefers, unless the prior also shares information across cell types. The magnitude of the zero-probability effect is set by how LR-only fits treat unseen transcripts, so the fair control is an LR-only fit with the same design prior across cell types (no SR), which separates what SR adds from what cross-cell-type sharing adds.

LR-only design control (`LR_design_ct<sd>`: the same design prior on long reads alone, units (cell type, LR), no SR and no LR length bias). Unsmoothed rescore, fit − LR per molecule, all / within gene:

| fit | 1% | 5% | 20% |
|---|---|---|---|
| LR_design, σ_ct = 0.5 | +0.0108 / +0.0122 | +0.0048 / +0.0052 | +0.0023 / +0.0024 |
| joint_design, σ_ct = 0.5 | +0.0104 / +0.0112 | +0.0044 / +0.0043 | +0.0018 / +0.0015 |

With smoothing ($\epsilon = 10^{-6}$) the two are also equal (1%: LR_design +0.281 / +0.209, joint_design +0.284 / +0.210, all / within gene). Per cell type at 1% (within gene), adding SR to the design fit changes the held-out score by −0.007 to +0.005 per molecule and helps only 3 of 21 types (plasma cells +0.005, naive B +0.0007, memory B +0.0005). So every gain over LR alone seen in this evaluation comes from sharing information across cell types (and from giving unseen transcripts shrunk abundances); the Parse SR, from other donors, does not improve prediction of held-out 10x Kinnex LR at any depth. Caveats: held-out LR likelihood rewards matching the LR platform's own distribution (including its biases), so SR could still correct LR biases without this metric showing it; and SR and LR come from different donors. An evaluation with truth not defined by one platform (spike-ins, or same-cell SR and LR) is needed to test what SR adds.

### 2026-11-11 SG-NEx spike-ins: what SR adds, by model

All six SG-NEx replicates fitted together (`analyses/sgnex/quant_pooled.py`; Illumina fragments with FragmentModel, ONT direct cDNA and PCR-cDNA with AnchoredTruncationModel, per-library bias models), units (replicate, protocol) for the pooled fits. Median gene TV of isoform fractions against spike-in truth (lower is better):

| mix | LR | joint (shared) | gene (shared fractions, protocol gene totals) | gene pooling τ = 0.3–3 | transcript pooling | design | LR-only design |
|---|---|---|---|---|---|---|---|
| SIRV-4 | 0.230 | **0.143** | 0.229 | 0.229 | 0.212 | 0.220 | 0.207 |
| sequins | 0.092 | **0.064** | 0.091 | 0.088–0.091 | 0.079 | 0.079 | 0.090 |
| SIRV E2 | 0.226 | **0.131** | 0.225 | 0.225 | 0.212 | 0.233 | 0.214 |

Only the shared fit lets SR improve isoform fractions, by a lot (SIRV-4 0.230 → 0.143, SIRV E2 0.226 → 0.131). Sharing within-gene fractions while giving each protocol its own gene totals gives LR-level accuracy, so SR's isoform information here comes mostly through the gene totals: fragments ambiguous within a gene measure its length-weighted abundance $\sum_t \theta_t \ell_t$ ($\ell_t$ the effective length), which pins down the isoform mix only when SR and LR share gene totals. Transcript-unique SR fragments contribute little. For abundance across a mix the pattern reverses: the shared fit is worst on sequins (SD of log ratio 1.38) and SIRV E2 (1.15), while the LR units of the pooled and gene-level fits do best (direct cDNA 1.15 on sequins, 0.94–1.02 on SIRV E2).

Consequence for model choice. When SR and LR measure the same RNA (SG-NEx, bulk matched samples), shared gene totals are correct and the shared fit is the best model for isoform fractions. When they come from different donors (Parse SR + 10x Kinnex LR), gene totals genuinely differ: the shared fit then loses on held-out LR, the platform-decoupled models discard SR's main isoform channel, and SR adds almost nothing beyond cross-cell-type sharing (LR-only design control). Decision: the default joint model depends on the design, the shared fit for matched samples and the design prior (cross-cell-type sharing, platform deviations) for unmatched donors, where SR contributes mainly coverage of transcripts unseen in LR.

Convergence (cached smoke-scale problem, AMD nodes): design fit with fresh bias models and Anderson 3,347 MM steps / 5,016 s; with bias models warm-started from transcript pooling 2,889 steps / 2,559 s (one alternation) or 2,451 / 3,172 s (three); SQUAREM hit the 20,000-step cap but reached a log posterior ~7,000 nats (6e-5 relative) above Anderson's, so Anderson's stopping rule ends runs on a flat tail. Gene-level fits converge faster with SQUAREM (tied gene 1,573 s vs 3,981 s with Anderson; gene pooling 1,730 s).

### 2026-11-14 Short reads at gene level only (design_gene); convergence resolved

Design-fit convergence. Even 100,000 MM steps did not converge the design fit (log posterior still rising; 9,100 nats above Anderson's stopping point, 2,500 above SQUAREM at 20,000 steps). Against the 100,000-step solution, LR units were stable across all solutions (TPM TV ≤ 0.002, within-gene TV p90 ≤ 0.012), but SR units drifted (TV 0.04–0.11, log-Pearson 0.77–0.87, within-gene TV p90 0.10–0.36), as did the consensus (TV 0.04–0.08); 55% of the SR drift was unspliced targets and ~25% multi-isoform spliced transcripts. Anderson runs stopped on the theta-change rule, not the log-posterior rule. Cause: SR units had free transcript-level abundances, which short reads alone do not identify (exonic reads cannot separate spliced from unspliced targets or most isoforms of a gene), and the flat platform effect left these directions without curvature.

Model (`JointEM(pool="design_gene", base=, groups=)`): base units (cell type, LR) carry log abundances $x$ with the design prior (intercept + lineage + cell type); each SR unit is its cell type's LR unit rescaled per gene, $\theta_{SR,t} = R_{g(t)}\,\theta_{LR,t}$ (shared within-gene fractions, free SR gene and pre-mRNA totals). M-step: alternate closed-form $R_g = Z_{SR,g} / \sum_{t \in g} D_{SR,t} e^{x_t}$ and the Lambert-W update of each LR entry with $Z_{LR} + Z_{SR}$ and $D_{LR} + R\,D_{SR}$. With a flat design it reproduces the tied gene model (test).

Convergence (cached PBMC problem): Anderson ×3 3,669 MM steps / 4,773 s, SQUAREM ×3 6,045 / 3,935 s, Anderson ×10 4,222 / 9,592 s, all converged; against a 30,000-step reference, TPM TV ≤ 0.0026 and within-gene TV p90 ≤ 0.0025 for both LR and SR units. The non-identification is gone.

SG-NEx spike-ins (direct cDNA base; PCR-cDNA and SR rescaled per gene): isoform fractions like LR alone on SIRVs (SIRV-4 0.236, SIRV E2 0.224), sequins consensus 0.068 (LR 0.092, joint 0.064; the protocol units are 0.082, so the gain is cross-replicate sharing); abundance best or near best (SD of log ratio SIRV-4 1.447, sequins 1.136, SIRV E2 1.016; log-Pearson sequins 0.946).

Held-out PBMC LR (unsmoothed rescore, fit − LR per molecule, all / within gene): joint_dgene −0.049 / −0.052 at 1%, −0.011 / −0.013 at 5%, −0.0006 / −0.0011 at 20%, like joint_gene, while the LR-only design control gains +0.011 / +0.012 at 1%. Letting Parse SR (other donors) inform within-gene fractions through its transcript-specific fragments still lowers held-out 10x LR prediction.

Summary of the model comparison. Matched samples (SG-NEx): the shared fit is best for isoform fractions (SR's information enters through shared gene totals), design_gene best for abundance. Unmatched donors (PBMC): the best predictor of held-out LR uses no SR (LR-only design prior); every way of letting SR inform isoform fractions, shared, gene-level or transcript-level, lowers it.

Full-data refit with design_gene as the default joint fit (`joint_celltype.py`; all 123M SR and 888M LR molecules, 671M EC positions): 2 h 48 min on 16 cores, peak 141 GB. Library build 25 min; LR 16 min; LR_design 16.5 min; joint_plain 6.5 min; joint_shared 20 min; joint (design_gene, warm-started abundances and bias models, SQUAREM, 3 inner rounds) 81 min, 8 outer iterations, final run 336 MM steps; all converged. SR poly(dT) unspliced scale correction −0.01 (shared fit 1.59). Unspliced TPM share: SR units median 0.56, LR units 0.11, consensus 0.10. Within-gene isoform fractions of the consensus differ from LR_design by median gene TV 0.015 (0.003–0.041 across cell types) and from LR alone by 0.055 (0.03–0.37): cross-cell-type sharing changes isoform fractions much more than SR does.

### 2026-11-17 Mouse-brain atlas pilot: Smart-seq2 + bulk PacBio, scored against single-cell long reads

Data: Tabula Muris Senis Smart-seq2 brain cells pooled into 46 groups of region (cortex, hippocampus, striatum, cerebellum) × cell class (neuron, astrocyte, oligodendrocyte, OPC, microglia, endothelial, pericyte) × age (5,722 cells, 25% of fragments); ENCODE mouse bulk PacBio cortex and hippocampus (45 libraries); GENCODE vM37 basic with unspliced targets. Ground truth: Joglekar et al. 2024 P56 ScISOr-Seq2 isoform counts per region × cell class (two replicates M1, M2), mapped to vM37 (57% of UMIs).

Fits: SR_only (one unit per group, FragmentModel; used only for gene totals and as a warm start, never scored at isoform level), LR_bulk (one unit per tissue, read-end model), and joint (design_gene: 27 region × class base units with a design prior of intercept + region + lineage + class; each SR group is its base unit rescaled per gene, with one SR scale profile shared by all SR units up to a unit factor; each bulk LR library a mixture over its region's base units with composition estimated). Joint fit 642 MM steps, converged, 1 h 49 min (total job 2 h).

Composition estimates are implausible: cortex bulk 71% OPC, 17% neuron; hippocampus 55% astrocyte, 24% neuron. The dominant units are those with the fewest SR cells (cortex OPC 65, hippocampus astrocyte 44), so weakly constrained base units absorb the bulk profile.

Scoring (within-gene isoform fractions, genes with ≥ 20 truth UMIs on ≥ 2 transcripts, same genes for all estimates):

| estimate | median gene TV | specificity | DIU Δψ Pearson (median) | DIU sign agreement |
|---|---|---|---|---|
| LR_bulk | 0.104 | 0 | 0 | – |
| joint | 0.160 | 0.014 | 0.639 | 0.811 |
| joint consensus | 0.136 | 0.013 | 0.674 | 0.829 |
| truth M1 vs M2 | 0.037 | | | |
| truth, other classes pooled | 0.040 | | | |

At a typical gene the truth's cell-type differences are as small as replicate noise (0.040 vs 0.037), while every estimate is 0.10–0.18 away: the gene-TV score measures platform and protocol agreement (bulk PacBio vs 10x ScISOr-Seq2 vs Smart-seq2), which the cell-type-agnostic LR_bulk wins. Specificity is the mean, over other classes c', of TV(estimate of c', truth c) − TV(estimate of c, truth c). Differential isoform usage (DIU) restricts to genes where a class's truth differs from the mean of the region's other classes by gene TV ≥ 0.2 (≥ 100 UMIs in each) and correlates Δψ = ψ(class) − mean ψ(other classes) between estimate and truth. On these genes the joint consensus captures cell-type isoform differences (median r 0.67; LR_bulk has none by construction). The joint base units fail exactly where composition absorbed the bulk (cortex OPC r = −0.03, hippocampus astrocyte r = −0.45); the consensus profile avoids this.

### 2026-11-27 Read-end model vs oarfish: alignment-score weights close the gap

oarfish 0.13's truncation model (`--model-truncation`) has the same structure as the AnchoredTruncationModel (3'/5'-anchored components with a censored read-length law) plus full-length and uniform components and geometric-mixture end kernels; the larger difference is that it weights each alignment by exp((AS - best AS) / D) where JOLI kept only best-score ties. An earlier JOLI test of score weights averaged them over reads with the same transcript set (rich-EC weights) and lost the information; here the AS gap bin is an extra EC feature (`joli.paf.score_weights`), so reads in a class share their gaps. Ablation on the SG-NEx spike-ins (`analyses/sgnex/readend_variants.py`, 6 replicates, gene TV):

| fit | sequins | SIRV-4 | SIRV E2 |
|---|---|---|---|
| direct cDNA, ties (previous) | 0.073 | 0.172 | 0.183 |
| + uniform component | 0.072 | 0.169 | 0.184 |
| + score weights AS ≥ 0.95 best, D = 10 / 5 / 3 / 2 | 0.072 / 0.071 / 0.070 / 0.070 | 0.143 / 0.135 / 0.142 / 0.153 | 0.128 / 0.121 / 0.118 / 0.116 |
| + uniform + score weights, all secondaries (D = 10) | 0.071 | 0.145 | 0.129 |
| oarfish direct cDNA, truncation model | 0.070 | 0.141 | 0.118 |
| SR + both ONT, ties (previous joint) | 0.064 | 0.143 | 0.131 |
| SR + both ONT, score weights D = 3 / 5 | 0.063 / 0.063 | 0.143 / 0.144 | 0.114 / 0.115 |

Score weights are the missing ingredient: ONT direct cDNA alone now matches or beats oarfish's truncation model, and the joint fit improves on SIRV E2 (0.131 → 0.114, below oarfish's 0.118) and in abundance (SD of log ratio SIRV-4 1.60 → 1.56, SIRV E2 1.15 → 1.07); the uniform component and keeping all secondary alignments add nothing; PCR-cDNA barely changes (0.122 → 0.117 sequins). Default chosen: AS ≥ 0.95 × best, D = 5 (`SCORE_FRAC`, `SCORE_D`). On SIRV-4 direct cDNA alone (0.135) is better than the joint fit (0.143). The single-cell and atlas pipelines collapse molecules from best-score ties (kinnex_parse/molecules.py); carrying the AS gap into their molecule files is the next step to use the weights there.

### 2026-11-30 Human brain atlas: Allen human cortex SMART-seq v4 + ENCODE DLPFC PacBio, Hardwick 2022 single-nucleus truth

Short reads: Allen human multiple-cortical-area SMART-seq v4 nuclei (controlled access, approved; 49,417 labelled nuclei, three donors, six areas). One group per Allen subclass pooled over areas and donors (no area is DLPFC), up to 300 nuclei each: 7 glutamatergic and 5 GABAergic subclasses, oligodendrocyte, astrocyte, OPC, microglia, endothelial (with pericytes); 17 groups, 4,760 nuclei (`analyses/human_brain/make_groups.py`). Subclass groups are short-read units of their class and separate composition components (`fit.own_component`). Bulk long reads: 9 ENCODE DLPFC PacBio libraries (4 control, 5 Alzheimer's disease donors, 79 to 90+ years; 21M reads), composition per library.

Truth: no open whole-transcriptome single-nucleus long-read set of adult human neocortex exists. Hardwick et al. 2022 (SnISOr-Seq, mid-frontal cortex, two donors) has PacBio reads of exome-captured 10x 3' v3 cDNA (20M and 5M reads). GEO GSE178175 holds the same 10x short-read matrix under both donors; barcode overlap shows it is FCtx1's (97.9% of FCtx1 long-read cells, 0.4% of FCtx2's). Pipeline (`analyses/human_brain/hardwick_*`): BLAZE2 barcode whitelisting and assignment (7,713 and 6,442 nuclei; 52% and 40% of reads in cells, FCtx2 losing 47% of reads with adapters at both ends), minimap2 and molecule collapse (`kinnex_parse/molecules.py`; 8.2M molecules). CellTypist (Adult_Human_MTG) on long-read gene counts sends most nuclei to microglia, so FCtx1 classes come from CellTypist on its short reads, and FCtx2 classes from a logistic regression trained on FCtx1 long-read counts with those classes (5-fold accuracy 0.968 on FCtx1). Truth counts per donor × class are long-read-only fits (AnchoredTruncationModel, score weights) scaled to the group's molecules (`hardwick_truth.py`), written as replicates M1 (FCtx1) and M2 (FCtx2) for `mouse_brain/evaluate.py`. Molecules M1 / M2: glutamatergic 2.66M / 0.92M, GABAergic 1.14M / 0.21M, astrocyte 1.19M / 69k, oligodendrocyte 0.86M / 3k, OPC 0.47M / 11k, microglia 0.42M / 8k, endothelial 29k / 0.5k. FCtx2 is shallow, and its glia mostly fall below 100 UMIs, so replicate comparisons are limited to neurons and astrocytes. Caveat: exome capture distorts gene coverage; within-gene isoform fractions, which are scored, should be less affected.

Result (SR weight 0.3, per-library composition; `analyses/human_brain/fit.py`, 5.4 h, 330 GB). Mean DLPFC composition: glutamatergic 0.51, oligodendrocyte 0.24, astrocyte 0.11, endothelial 0.07, GABAergic 0.04, OPC 0.03, microglia 0.01. Absolute isoform fractions cannot be scored against this truth: the two truth donors differ by median gene TV 0.25 (glutamatergic) to 0.78 (oligodendrocyte), against 0.04 in mouse, and every estimate is at 0.47–0.53. Differential isoform usage (class vs mean of other classes) scored against FCtx1, with FCtx2's truth as a replicate ceiling:

| class | genes | Δψ r, joint consensus | Δψ r, truth FCtx2 | sign agreement, joint consensus | sign agreement, truth FCtx2 |
|---|---|---|---|---|---|
| glutamatergic | 392 | 0.282 | 0.298 | 0.679 | 0.610 |
| GABAergic | 413 | 0.191 | 0.135 | 0.603 | 0.523 |
| astrocyte | 417 | 0.236 | 0.178 | 0.676 | 0.535 |
| oligodendrocyte | 326 | 0.210 | 0.149 | 0.592 | 0.458 |
| OPC | 120 | 0.129 | 0.109 | 0.525 | 0.541 |
| microglia | 104 | 0.137 | 0.167 | 0.548 | 0.464 |

LR_bulk is near 0 by construction. The joint model's cell-type differences agree with FCtx1 about as well as the second donor's own single-nucleus long reads do (better for GABAergic, astrocyte, oligodendrocyte), so it is at the ceiling this truth allows, but the ceiling is low (r 0.11–0.30, against 0.67 consensus in mouse). Likely reasons for the noisy truth: postmortem tissue with longer post-mortem interval and lower RIN than the mouse (more degraded RNA, so more truncated molecules), 10x 3' cDNA reads (median 970 nt) that rarely span the features distinguishing isoforms of longer transcripts, the exome capture, FCtx2's depth, and donor differences. Endothelial has too few molecules to score.

FCtx2's PacBio reads lost to BLAZE (adapters at both ends, 47%) are not recoverable: 57% of FCtx2 reads carry read 1 + barcode + UMI + poly(T) at both ends, often with different barcodes or UMIs and no TSO between them, i.e. two 3' fragments joined at their 5' ends (chimeras). Hardwick ONT runs of the same cDNA added (`hardwick_run.sh ont_dump / ont_blaze`, map-ont): BLAZE assigns 68M FCtx1 and 52M FCtx2 reads to the PacBio-called nuclei (so the same labels), 68M molecules (UMIs deduplicated exactly, so ONT UMI errors leave some duplicates). The truth is now one long-read fit per donor × class over the PacBio and ONT libraries, each with its own read-end model (`truth_hardwick_pb_ont`). Molecules M1 / M2: glutamatergic 17.0M / 20.9M, GABAergic 7.4M / 5.0M, astrocyte 7.3M / 1.6M, oligodendrocyte 5.4M / 62k, OPC 2.9M / 0.25M, microglia 2.6M / 0.18M, endothelial 0.18M / 13k.

Depth does not make the donors agree: median gene TV between the donors' truths is still 0.20 (glutamatergic), 0.24 (GABAergic), 0.32 (astrocyte), larger than between one class and the pooled other classes of the same donors (0.13–0.19). A donor or sample effect on isoform fractions (RNA quality, post-mortem interval) exceeds the cell-type differences, so absolute fractions remain unscorable.

Differential isoform usage, joint consensus (same fit, SR weight 0.3) against each donor, with the other donor's truth as the ceiling (Δψ Pearson; genes in parentheses):

| class | scored on FCtx1: model | FCtx2 truth | scored on FCtx2: model | FCtx1 truth |
|---|---|---|---|---|
| glutamatergic | 0.222 (2306) | 0.312 | 0.282 (603) | 0.523 |
| GABAergic | 0.150 (2373) | 0.186 | 0.130 (605) | 0.337 |
| astrocyte | 0.131 (2405) | 0.175 | 0.215 (911) | 0.508 |
| oligodendrocyte | 0.123 (2214) | 0.054 | 0.097 (7) | 0.580 |
| OPC | 0.095 (1551) | 0.076 | 0.106 (78) | 0.413 |
| microglia | 0.086 (1454) | 0.122 | −0.058 (50) | 0.448 |

Sign agreement of the model 0.50–0.67 (LR_bulk 0.04, by construction near zero correlation). With the deeper truth, many more genes are scored (1,500–2,400 per class against 100–400 with PacBio alone) and the model's correlations fall to 0.09–0.22 on FCtx1. They are below the FCtx2 ceiling for neurons and astrocytes, and well below what the deep FCtx1 truth predicts of FCtx2 (0.34–0.58). Unlike mouse (consensus 0.67, at the truth's level), the human joint model recovers only part of the cell-type isoform differences that replicate across donors. Candidate reasons: the short reads come from other cortical areas and younger donors than the frontal-cortex truth and the aged (half Alzheimer's) DLPFC bulk; nuclear SMART-seq v4 reads; the truth's own model dependence (3'-biased reads).

SR weight grid (`analyses/human_brain/score_grid.py`, PacBio + ONT truth; consensus Δψ r, median over classes with ≥ 20 genes):

| SR weight | 0.03 | 0.1 | 0.3 | 1 | 3 |
|---|---|---|---|---|---|
| scored on FCtx1 | 0.132 | 0.130 | 0.131 | 0.135 | 0.134 |
| scored on FCtx2 | 0.140 | 0.130 | 0.130 | 0.129 | 0.136 |
| common-gene TV | 0.456 | 0.471 | 0.493 | 0.521 | 0.555 |

Ceilings: FCtx2 truth on FCtx1 0.175, FCtx1 truth on FCtx2 0.448. Differential usage does not depend on the SR weight over a 100-fold range (spread 0.005 on FCtx1, 0.011 on FCtx2; per class, glutamatergic falls slightly with weight, 0.229 → 0.200, OPC and microglia rise slightly), while absolute TV rises steadily with it, as in mouse. Choosing on FCtx1 picks 1, which is 0.011 below the best on FCtx2. The gap to the replicate ceiling is not a matter of SR weighting; the default stays 0.3.

Frontal areas only (`make_groups.py ... CgG,M1lm,M1ul`, the sampled areas nearest DLPFC; 16 groups, 3,878 nuclei, some smaller: L4 IT 33, PAX6 94, microglia 190, OPC 231; the all-area endothelial group reused, too few endothelial nuclei there), otherwise identical (SR weight 0.3, per-library composition). Consensus Δψ r, median over classes: FCtx1 0.131 → 0.151, FCtx2 0.130 → 0.147; on FCtx1 five of seven classes improve (GABAergic 0.150 → 0.165, astrocyte 0.131 → 0.151, glutamatergic 0.222 → 0.237, microglia and oligodendrocyte +0.006; OPC −0.006, endothelial −0.010); on FCtx2 GABAergic improves (0.130 → 0.147), glutamatergic falls (0.282 → 0.268) and OPC (78 genes) falls to 0.005. Sign agreement and TV unchanged (0.577, 0.491). Matching the short reads' area helps modestly with fewer nuclei, so part of the human gap is area mismatch; most of it remains (ceilings 0.175 and 0.448).

### 2026-11-28 Score weights in the single-cell and atlas pipelines; Allen SMART-seq v4 neurons for the mouse-brain atlas

Molecule collapse (`analyses/kinnex_parse/molecules.py`) now keeps alignments with AS ≥ 0.95 × best and stores each alignment's AS gap; `joli.rad.libraries_from_molecules` adds the gap bin as an EC feature and the weight exp(−gap/5), as on SG-NEx. Gains are relative to LR_design_ct0.5 on the same (score-weighted or tie-only) molecules, held-out gain per molecule at LR training fractions 0.05 / 0.25 / 0.9:

| IGVF cortex, joint_dgene_ct0.5 | all | within gene |
|---|---|---|
| best-score ties | 0.036 / 0.015 / 0.012 | 0.026 / 0.008 / 0.006 |
| score weights | 0.043 / 0.016 / 0.011 | 0.031 / 0.010 / 0.006 |
| SCOTCH PBMC, best-score ties | 0.110 / 0.036 / 0.020 | 0.102 / 0.026 / 0.008 |
| SCOTCH PBMC, score weights | 0.090 / 0.026 / 0.014 | 0.081 / 0.013 / 0.002 |

With score weights the short-read gain over long reads alone is unchanged on IGVF and smaller on SCOTCH (cause not checked), but positive at every depth in both. Mouse-brain atlas against the Joglekar truth (SR weight 0.3, deconvolved composition): consensus Δψ Pearson 0.668 → 0.646, sign agreement 0.805 → 0.800, common-gene TV 0.148 → 0.148 (joint units 0.596 → 0.611 Δψ). The weights do not help here: the bulk PacBio reads are accurate and few alignments fall below the best score.

Allen SMART-seq v4 neurons (Yao et al. 2021, whole cortex + hippocampus, one SRA run per cell). The SRA run records carry the submitted FASTQ names, which match the last column of the GEO cell metadata (GSE185862), mapping 67,186 of 73,888 runs to annotated cells (`analyses/mouse_brain/allen_srr_map.py`). The Tabula Muris Senis cortex and hippocampus neurons (50 and 16 cells, little Slc17a7) are replaced by Allen VISp (→ cortex, matching the visual-cortex truth) and HIP neurons, 300 glutamatergic and 300 GABAergic cells each (`allen_groups.py`). Both are short-read units of the region's neuron base unit, so the truth's neuron class is unchanged, and separate components in the composition deconvolution (`composition.py` treats `Allen_*` groups as components). Glia stay from Tabula Muris Senis.

Result (score-weighted long reads, SR weight 0.3; reference is the Tabula Muris Senis-neuron fit on the same long reads). Deconvolved neuron share of bulk molecules: cortex 0.917 → 0.886 (glutamatergic 0.800, GABAergic 0.086), hippocampus 0.677 → 0.904 (0.865, 0.039; the hippocampus microglia share drops from 0.157 to 0.032).

| | consensus Δψ r | sign agreement | common-gene TV | neuron Δψ r, cortex / hippocampus (joint; consensus) |
|---|---|---|---|---|
| Tabula Muris Senis neurons | 0.646 | 0.800 | 0.148 | 0.532 / 0.491; 0.655 / 0.623 |
| Allen neurons | 0.674 | 0.847 | 0.145 | 0.709 / 0.601; 0.725 / 0.669 |

Differential isoform usage of neurons improves most (cortex joint 0.53 → 0.71), and the other classes improve with it, through a better composition and a better neuron unit to contrast against. Neuron gene TV barely changes (cortex consensus 0.163 → 0.171, hippocampus joint 0.153 → 0.136), and in cortex stays above the bulk long reads alone (0.159), which are about 89% neuron. Hippocampus Allen groups come from only 3 (GABAergic) and 9 (glutamatergic) donors.

Allen groups are now the mouse-brain default. SR weight grid with them (all bulk, score-weighted long reads, composition fixed from the weight-0.3 deconvolution), joint consensus, median over region × class:

| SR weight | 0.01 | 0.03 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|
| Δψ r, M1 | 0.747 | 0.752 | 0.761 | 0.766 | **0.778** |
| Δψ r, M2 | 0.679 | 0.672 | 0.675 | **0.699** | 0.694 |
| Δψ r, pooled truth | 0.642 | 0.661 | 0.664 | 0.674 | **0.676** |
| sign agreement, pooled | 0.806 | 0.823 | 0.833 | 0.847 | **0.880** |
| common-gene TV | **0.134** | 0.140 | 0.143 | 0.145 | 0.145 |

As with the Tabula Muris Senis neurons, choosing on M1 picks weight 1, which is within 0.005 of the best on M2. Differential usage rises with the SR weight up to 0.3–1, while absolute TV favours low weights (0.134 at 0.01): SR carries the cell-type differences, while absolute fractions are probably closer to the truth when the long reads (same platform family as the truth) dominate. Weights 0.3 and 1 are equivalent on Δψ; weight 1 has higher sign agreement (0.88 vs 0.85). The default stays 0.3.

### 2026-11-26 Same-cell replication: SCOTCH human PBMC (Parse WT Mini v2 + ONT)

SCOTCH (Xu et al., Nat Commun 2026; SRA PRJNA1105904): Parse WT Mini v2 Illumina and ONT reads of the same sublibraries. Only Sample8 is usable: Sample7's Illumina reads carry no barcodes (no barcode read, none in the names). The public reads were demultiplexed by split-pipe (names carry wells, primer, barcodes and UMI); the ONT barcode end is trimmed, so ONT cells come from the names and reads are oriented by the TSO (`analyses/scotch_pbmc/ont_from_headers.py`; 78% of reads usable). Illumina: synthetic barcode reads (bc1 + bc2 + bc3 + UMI) from the names and salmon/alevin-fry with a custom geometry (`prepare.py`, `sr_align.sh`); 9,557 cells; CellTypist Immune_All_Low: 5 types with ≥ 100 cells (classical monocytes 3,180, naive B 1,008, Tcm/naive helper T 308, CD16+ NK 153, memory B 144). ONT: 5.28M molecules in cells, median 726 gene-unique molecules per cell. One ONT download failed its checksum and was replaced. Same held-out design and rescoring as IGVF.

Gain per held-out molecule over LR_design (common molecules 97–99%):

| fit | 5% all / within gene | 25% | 90% |
|---|---|---|---|
| joint_dgene | +0.110 / +0.102 | +0.036 / +0.026 | +0.020 / +0.008 |
| joint (shared profile) | +0.151 / +0.104 | +0.031 / +0.006 | +0.007 / −0.010 |
| joint_gene | −0.83 / −0.22 | −0.25 / −0.08 | −0.06 / −0.02 |

Over LR alone on molecules it can score (91–99%): joint_dgene +0.012 / +0.003 (5%), +0.015 / +0.003 (25%), +0.018 / +0.007 (90%) against LR_design −0.001 / +0.005, +0.005 / +0.008, +0.005 / +0.006; the shared fit loses (−0.026 to −0.002 overall, −0.031 to −0.013 within gene).

The design-prior joint fit (SR units = LR units rescaled per gene) beats the design-prior LR control at every LR depth in both same-cell data sets, overall and within gene, most when long reads are sparse; the shared-profile fit gains overall at low depth but is not consistent within gene. Default for same-cell data: joint_dgene.

### 2026-12-09 Atlas bootstrap: Δψ intervals and confident calls

Mouse brain atlas (Allen default, SR weight 0.3), whole fit (bias models included) redone on Bayesian-bootstrap replicates (`fit.py boot=<seed>`: every library's EC counts times Gamma(n_e, 1) / n_e, and with `boot_libs=1` one Gamma(1, 1) weight per library), 16 with read + library weights and 8 with read weights only; `boot_diu.py` builds 90% intervals of the consensus Δψ (point estimate plus the replicates' 5% and 95% deviations) on evaluate.py's DIU genes and scores them against the Joglekar truth (pooled; M1 and M2 alike):

| bootstrap | coverage of truth Δψ | median width | genes with interval excluding 0 | sign agreement, confident | sign agreement, others |
|---|---|---|---|---|---|
| reads | 0.085 | 0.013 | 95% | 0.864 | 0.510 |
| reads + libraries | 0.200 | 0.041 | 85% | 0.894 | 0.571 |

As on the spike-ins, sampling intervals are far narrower than the differences from the single-cell truth (coverage 9–20%), but they rank calls: genes whose interval excludes 0 get the direction of the cell-type change right 89% of the time against 57% for the rest, and library weights separate the two groups better than read weights alone. Figure 4b, paper results updated.

### 2026-12-08 Student-t library deviations as a scale mixture of normals

`hier_laplace(..., nu=3)`: delta_li | lam_li ~ N(0, tau^2 / lam_li), lam_li ~ Gamma(nu/2, rate nu/2) (marginally Student-t, scale tau); EM alternates E[lam_li | delta] = (nu + 1) / (nu + delta_li^2 / tau^2) and the Gaussian mode given lam (converging to the t posterior mode); Laplace covariance from the conditional Gaussian (positive definite); evidence = t density at the mode + Laplace volume. Same SG-NEx gene problems and summary as the calibration entry below.

Evidence (summed over genes, relative to each replicate's best): Gaussian deviations keep rising to the top of the tau grid (tau 1 → 3: +1,100 to +1,900); t deviations have an interior optimum at tau = 2 in all six replicates (tau 1: −44 to −123, tau 3: −8 to −117). Per gene the evidence optimum is bimodal (many genes at the smallest tau, where libraries agree; many at 0.5–1).

Coverage of the truth (90% intervals) and median width, SIRV E2 / SIRV-4 / sequins:

| setting | coverage | width |
|---|---|---|
| Gaussian, tau 0.5 | 0.51 / 0.59 / 0.78 | 0.026 / 0.084 / 0.261 |
| t, tau 0.2 | 0.46 / 0.52 / 0.60 | 0.021 / 0.058 / 0.132 |
| t, tau 0.5 | 0.65 / 0.73 / 0.78 | 0.032 / 0.092 / 0.251 |
| Gaussian, tau 1 | 0.76 / 0.81 / 0.91 | 0.049 / 0.145 / 0.441 |
| t, tau 1 | 0.81 / 0.84 / 0.89 | 0.052 / 0.152 / 0.409 |
| t, tau by evidence (2) | 0.84 / 0.87 / 0.98 | 0.092 / 0.201 / 0.590 |
| t, tau per gene by evidence, joint estimate | 0.87 / 0.64 / 0.77 | 0.095 / 0.085 / 0.275 |
| Gaussian, tau per gene by evidence, joint estimate | 0.87 / 0.77 / 0.79 | 0.134 / 0.173 / 0.286 |

Heavy tails do what they should: tau becomes estimable (a proper evidence optimum, unlike Gaussian deviations, which let a few near-zero isoforms push tau to the edge), and at small and moderate tau the t gives more coverage per unit width (disagreeing transcripts get wide intervals, the rest stay narrow). The evidence-chosen global tau gives 84–98% coverage for nominal 90%, conservative on sequins; per-gene tau halves the sequin width but under-covers (64–87%). With three libraries per sample tau is weakly identified (the evidence is flat within about 100 log units between tau 1 and 3); data sets with more libraries or units (the atlas) carry more information about it.

### 2026-12-08 Calibrating joint posteriors: tempered short reads vs a hierarchical logistic normal

Conditional gene problems (gene totals shared across libraries, see the correction below), SG-NEx spike-ins, 6 replicates, Laplace posteriors, Dirichlet(1) prior (`analyses/sgnex/posterior_calibrate.py`). Columns per mix SIRV E2 / SIRV-4 / sequins: 90% coverage of the true within-gene fraction; gene TV of the posterior mean; replicate z (median |mean_i − mean_j| / sqrt(sd_i^2 + sd_j^2) over replicate pairs, 0.67 if replicates differed by read sampling only); median interval width.

| setting | coverage | gene TV | replicate z | width |
|---|---|---|---|---|
| LR (direct cDNA) | 0.21 / 0.21 / 0.54 | 0.123 / 0.134 / 0.073 | 0.72 / 0.83 / 0.61 | 0.006 / 0.016 / 0.101 |
| joint (SR weight 1) | 0.01 / 0.04 / 0.31 | **0.114** / 0.146 / 0.061 | 2.34 / 3.14 / 0.82 | 0.001 / 0.003 / 0.035 |
| joint, SR weight 0.5 | 0.03 / 0.04 / 0.38 | **0.089** / 0.161 / **0.057** | 1.70 / 2.30 / 0.78 | 0.001 / 0.004 / 0.044 |
| joint, SR weight 0.2 | 0.05 / 0.04 / 0.42 | 0.120 / 0.181 / 0.063 | 1.02 / 2.11 / 0.68 | 0.002 / 0.005 / 0.049 |
| joint, SR weight 0.05 | 0.09 / 0.10 / 0.45 | 0.178 / 0.194 / 0.072 | 1.14 / 1.61 / 0.69 | 0.002 / 0.007 / 0.059 |
| hierarchical, tau 0.05 | 0.10 / 0.13 / 0.35 | 0.205 / 0.204 / 0.065 | 0.72 / 0.74 / 0.61 | 0.003 / 0.010 / 0.039 |
| hierarchical, tau 0.3 | 0.34 / 0.46 / 0.64 | 0.179 / 0.213 / 0.068 | 0.12 / 0.12 / 0.22 | 0.016 / 0.052 / 0.164 |
| hierarchical, tau 1 | 0.76 / 0.81 / 0.91 | 0.164 / 0.210 / 0.058 | 0.04 / 0.05 / 0.08 | 0.049 / 0.145 / 0.441 |
| joint estimate, hierarchical tau 1 interval | 0.79 / 0.86 / 0.90 | 0.114 / 0.146 / 0.061 | – | as above |
| hierarchical, tau by evidence (3, the top of the grid 0.05–3, every replicate) | 0.91 / 0.91 / 0.99 | 0.182 / 0.189 / 0.087 | 0.02 / 0.03 / 0.04 | 0.142 / 0.259 / 0.700 |

Tempering the short reads (a power posterior) brings the replicate z towards calibration (SIRV E2 2.3 → 1.0 at weight 0.2) but leaves coverage of the truth below 10% on SIRVs: the error that matters is bias shared by replicates. Moderate tempering (0.5) improves point accuracy on SIRV E2 and sequins (0.114 → 0.089, 0.061 → 0.057) but not SIRV-4. The hierarchical logistic normal (per-library within-gene logits eta + delta_l, delta_l ~ N(0, tau^2), libraries SR / direct cDNA / PCR cDNA) turns between-library disagreement into interval width: at tau = 1, 90% intervals cover the truth for 76–91% of transcripts. The Laplace evidence keeps rising with tau to the top of the grid (3: libraries nearly independent; 91–99% coverage but sequin intervals 0.70 wide), because Gaussian deviations on the log scale are driven by a few near-zero isoforms on which libraries differ by many log units. Its shared profile is a worse point estimate on SIRVs (it weights libraries alike), so the practical report is the joint estimate with the hierarchical interval (tau 1) shifted onto it (79–90% coverage). Student-t deviations (nu = 3, `log_post_hier(..., nu=)`) give sensible modes from a Gaussian warm start but indefinite Hessians at small tau (the t log density is concave only for |delta| < sqrt(nu) tau), so their Laplace intervals are invalid (calibration run discarded); a t as a scale mixture of normals (per-transcript, per-library variances by EM, Laplace given them) is the way to get heavy tails with a valid approximation. Replicate z is then far below 0.67: the intervals are wide relative to replicate noise, as they should be when platforms disagree. Within-sample disagreement between library types is the usable estimate of model error; replicate agreement is not, since replicates share the biases.

### 2026-12-09 Posterior uncertainty: Dirichlet vs logistic-normal, against MCMC, truth and replicates

`joli/posterior.py`: per gene, the one-gene ECs at the fitted bias weights give the within-gene likelihood ll(theta) = sum_l [sum_e n_le log(C_le . theta) − N_l log(b_l . theta)], theta = softmax(eta). Priors: Dirichlet(1) on theta, or logistic-normal (centred eta_t ~ N(0, 3^2), the log-normal form of JOLI's design prior). Posteriors: random-walk Metropolis on eta (reference), logistic-normal by Laplace (mode + numerical Hessian, full covariance within the gene) and by full-rank Gaussian VI (reparameterisation gradients), mean-field Dirichlet VB on read shares (salmon's VB; reference MCMC with the same Dirichlet prior on read shares), and a Bayesian bootstrap over reads (Gamma(n_e, 1) weights) refitted to the mode. `joli/uncertainty.py` has the same bootstrap for any whole JointEM fit (bias models fixed). On a synthetic gene with shared ECs, mean-field Dirichlet VB gives 30–40% too small SDs at 50–3,000 reads; Laplace matches MCMC from 300 reads (overstates the rarest isoform's SD at 50).

**Correction (2026-12-08):** the SR+LR numbers in this entry (vs MCMC, coverage, replicate z, width ratio 0.22) came from per-gene problems that factorise out a gene total per library, which is the shared-fractions / library-specific-gene-totals model (no better than LR alone, SIRV E2 gene TV 0.22), not JOLI's joint model; the per-gene problems are now conditional on the fit's other transcripts so the gene total is shared across libraries (`gene_problems(..., theta=)`, tested against a joint fit), and the SR+LR results were recomputed. The LR-alone results stand (one library: the factorisation is exact). Corrected SR+LR, median SD ratio to MCMC: Laplace 1.00 (both priors), full-rank VI 1.15, bootstrap 0.87; 90% coverage of the truth 1–4% (SIRVs) and 30% (sequins); joint / LR interval width 0.215. Calibration of the joint posterior: next entry above.

SG-NEx spike-ins, 6 replicates (`analyses/sgnex/posterior_compare.py`, `posterior_summary.py`): long reads alone (ONT direct cDNA, read-end model, score weights) and joint (SR fragments + both ONT protocols). Posterior SD relative to MCMC under the same prior (10% / 50% / 90% quantiles over transcripts):

| model | Laplace (LN) | full-rank VI (LN) | bootstrap | mean-field Dirichlet VB |
|---|---|---|---|---|
| LR | 0.97 / 1.01 / 1.15 | 0.90 / 1.11 / 1.47 | 0.74 / 0.98 / 1.07 | 0.78 / 0.98 / 1.03 |
| SR+LR | 0.97 / 1.00 / 1.04 | 0.92 / 1.15 / 3.96 | 0.87 / 0.99 / 1.08 | – |

The prior (Dirichlet vs logistic-normal) changes nothing at these depths. The Laplace logistic-normal is the accurate cheap approximation; mean-field Dirichlet VB and the bootstrap are too narrow for their worst decile (0.74–0.78), and stochastic full-rank VI is noisy (inflated up to 4×).

Calibration. Against the truth, 90% intervals cover the true fraction for 20% (SIRVs) and 47–52% (sequins) of transcripts with long reads alone, and 0–0.5% (SIRVs) and 31–33% (sequins) jointly; median |posterior mean − truth| / posterior SD is 5.4 (SIRVs) and 1.6 (sequins) for LR, 43 and 4.5 jointly. Short reads make intervals 4.5× narrower (median width ratio 0.22). Against replicates, the median |difference between replicates| / combined SD is 0.64–0.81 for LR, about the 0.67 of a calibrated posterior, but 1.2–3.1 jointly. So the long-read posterior is right about replicate-to-replicate variation and its error against the truth is systematic (shared bias); the joint posterior is overconfident even across replicates: the short reads add precision that does not replicate. The family of the posterior approximation is not the issue; misspecification is. Options: temper the SR likelihood (the SR weight as a power posterior, chosen so that replicate z-scores are calibrated), or a hierarchical logistic-normal with library-specific profiles around the shared one (log theta_lt = log theta_t + e_lt, e ~ N(0, tau^2), tau estimated from the disagreement between libraries of one sample), which widens the shared profile's posterior by the between-library variance.

### 2026-12-08 Same-cell replication on CAST/EiJ nuclei (strain-specific reference)

The IGVF B01_13H subpool also holds 4 CAST/EiJ mice, left out so far because the reference was GRCm39 (B6). IGVF's released CAST/EiJ genome (IGVFFI6417MFRR) and GENCODE M36 lifted onto it (IGVFFI0392EJRC) carry a B6 and a CAST copy; the CAST copy (`CAST_EiJ_*` contigs, prefix stripped from contigs, IDs and gene names, basic-tagged transcripts: 125,531 spliced and 76,150 unspliced targets) gives `ref/castM36` (`mouse_brain/build_ref.sh <dir> <out> CAST_EiJ.genome.fa CAST_EiJ.M36.basic.gtf`). The B6 pipeline was rerun unchanged on it (`D=igvf_13H_cast REF=castM36`, `sr_cells keep=CASTJ`, reads extracted once for both strains): 4,964 CAST nuclei (873–1,522 per mouse), 7.0M long-read molecules (median 1,198 gene-unique per nucleus), CellTypist labels led by L4/5 IT, astrocytes, L2/3 IT. Held-out gain per molecule over LR_design (5 / 25 / 90% long-read training):

| fit | all | within gene |
|---|---|---|
| joint_dgene_ct0.5, CAST | 0.040 / 0.011 / 0.007 | 0.030 / 0.007 / 0.004 |
| joint_dgene_ct0.5, B6 | 0.043 / 0.016 / 0.011 | 0.031 / 0.010 / 0.006 |
| joint (shared profiles), CAST | 0.118 / 0.034 / 0.008 | 0.041 / 0.005 / −0.002 |

The short-read gain replicates in a second strain of the same experiment, positive at every depth for joint_dgene (and over long reads alone, without the prior: 0.016 / 0.013 within gene at 25% / 90%). Three same-cell data sets now agree (B6 and CAST mouse cortex nuclei, human PBMC).

### 2026-12-08 Mouse regions without their bulk long reads; paper figures

Allen-neuron default fit (score weights, SR weight 0.3, deconvolved composition) against the Joglekar truth, joint consensus, median over classes (Δψ Pearson / sign agreement / common-gene TV):

| region | default fit | cortex bulk held out | hippocampus bulk held out |
|---|---|---|---|
| cortex | 0.715 / 0.940 / 0.159 | **0.710 / 0.910 / 0.181** | 0.706 / 0.922 / 0.152 |
| hippocampus | 0.722 / 0.881 / 0.127 | 0.733 / 0.915 / 0.125 | **0.719 / 0.932 / 0.144** |
| striatum (never bulk) | 0.659 / 0.844 / 0.142 | 0.714 / 0.893 / 0.155 | 0.706 / 0.883 / 0.144 |
| cerebellum (never bulk) | 0.554 / 0.795 / 0.162 | 0.591 / 0.825 / 0.163 | 0.595 / 0.821 / 0.163 |

A region's own bulk long reads improve its absolute isoform fractions (cortex TV 0.181 → 0.159, hippocampus 0.144 → 0.127) but not its differential usage, which comes from the short reads and the shared prior: regions without any bulk long reads are predicted almost as well as those with them. Holding out one region's bulk slightly raises Δψ in the regions that never had bulk (striatum 0.659 → 0.71, cerebellum 0.554 → 0.59), presumably because bulk long reads pull the shared intercept and class effects towards bulk-dominant profiles.

`evaluate.py` fix: an estimate identical across classes (LR_bulk) has Δψ estimate 0, but floating-point noise gave it spurious correlations (e.g. 0.46 for hippocampus astrocyte); correlations now need SD > 1e-9 and signs are taken after rounding to 9 decimals. Joint correlations are unchanged; sign agreement shifts by about 0.01 (default consensus 0.847 → 0.843, joint 0.805 → 0.816).

Paper figures: `analyses/figures/make_figures.py` writes `figures/fig1_spikeins` (SG-NEx and LRGASP spike-ins, JOLI vs published methods), `fig2_samecell` (held-out long-read gain over LR_design by training fraction), `fig3a_srweight`, `fig3b_human`, `fig3c_mouse` (PDF, PNG and the plotted values as TSV).

### 2026-12-07 Published baselines on LRGASP PacBio (WTC11, H1; SIRV Set 4)

LRGASP PacBio poly(A) and CapTrap runs of WTC11 and H1, three replicates each (12 runs, all with SIRV Set 4, equimolar), mapped to the SG-NEx spike-in reference; baseline scripts with `DATASET=lrgasp` (`analyses/baselines/common.sh`), JOLI long reads alone with the current read-end model (`sgnex/readend_variants.py ... PacBio,CapTrap`), scored by `sgnex/spikein_eval.py`. miniQuant without short reads (no matched poly(A) short reads with spike-ins), no MPAQT. Gene TV of SIRV isoform fractions; SD of log abundance over the 69 SIRV isoforms (0 = equimolar); long-SIRV / isoform mean abundance (1 = no length bias). Means over replicates, H1 / WTC11:

| fit | PacBio TV | PacBio SD | CapTrap TV | CapTrap SD |
|---|---|---|---|---|
| JOLI (best-score ties) | 0.287 / 0.319 | 1.63 / 1.56 | 0.228 / 0.208 | 1.82 / 1.42 |
| JOLI + score weights | 0.286 / 0.312 | 1.64 / 1.57 | 0.244 / 0.206 | 1.78 / 1.39 |
| oarfish + truncation | 0.286 / 0.312 | 1.64 / 1.56 | 0.245 / 0.204 | 1.78 / 1.38 |
| oarfish (coverage) | 0.357 / 0.385 | 2.26 / 2.12 | 0.255 / 0.220 | 2.13 / 1.81 |
| IsoQuant | 0.295 / 0.309 | 1.11 / 1.10 | 0.229 / 0.224 | 1.55 / 1.06 |
| lr-kallisto | 0.345 / 0.312 | 1.17 / 1.08 | 0.373 / 0.403 | 2.13 / 1.69 |
| NanoCount | 0.356 / 0.393 | 1.96 / 1.79 | 0.260 / 0.206 | 2.01 / 1.60 |
| miniQuant | 0.346 / 0.352 | 2.02 / 1.73 | 0.255 / 0.214 | 2.21 / 1.89 |

On isoform fractions JOLI, oarfish's truncation model and IsoQuant are equivalent and best on both platforms (JOLI and oarfish+trunc give nearly the same numbers, as their models nearly coincide). On abundance across SIRV genes IsoQuant (unique reads only) is best on both platforms and lr-kallisto on PacBio; JOLI and oarfish+trunc spread more (SD 1.6 against 1.1 on PacBio), so the gap is in gene-level totals rather than within-gene fractions. Score weights change nothing on PacBio (accurate reads, few alignments below the best score). Long SIRVs are under-estimated by every method (JOLI 0.46–0.66 of the isoform mean on PacBio, 0.02–0.06 on CapTrap; lr-kallisto 0.06 even on PacBio).

The abundance gap is not length correction. Between SIRV genes (log of gene total / number of isoforms) JOLI and IsoQuant spread alike (SD 0.49 / 0.46 on PacBio); the gap is within genes, and on a robust scale it vanishes (median |log ratio| 0.66 for JOLI, IsoQuant and lr-kallisto on PacBio; SD over isoforms ≥ 0.1 of truth 0.85 JOLI, 0.88 IsoQuant). It comes from two isoforms that JOLI and oarfish put at zero in all 12 runs, SIRV311 and SIRV618: single-exon 161 and 189 nt transcripts inside exons of longer siblings, with no read aligned to them at all (reads under 300 nt are about 0.1% of these size-selected libraries), so zero is the maximum-likelihood answer; IsoQuant leaves them small but nonzero, which the log metric rewards. SD of log abundance over the 67 detectable isoforms, H1 / WTC11: PacBio JOLI 1.18 / 1.08, IsoQuant 1.11 / 1.07, lr-kallisto 1.09 / 0.98, oarfish+trunc 1.19 / 1.09; CapTrap JOLI + score weights 1.39 / 0.78, IsoQuant 1.38 / 0.75, oarfish+trunc 1.38 / 0.78. JOLI is at the level of the best baselines in abundance as well, except lr-kallisto on PacBio by about 0.1. Spike-in abundance scores should leave out transcripts below the libraries' size selection.

### 2026-11-25 Published baselines on the SG-NEx spike-ins

`analyses/baselines/` (installs, alignment, per-tool runs, collect, summarize; results in `analyses/results/sgnex_baselines_summary.tsv`). Long-read tools on each ONT protocol per replicate (minimap2 map-ont BAMs where needed): oarfish 0.13.0 (default coverage model, and the new `--model-truncation`), lr-kallisto (kallisto 0.52 long mode, k = 63), NanoCount 1.1 (negative-strand alignments kept, needed for cDNA), IsoQuant 4.1 (annotation-only quantification on the genome); hybrid miniQuant 1.4.1 (Illumina + one ONT protocol). MPAQT 2.4.0 failed (its P-matrix read simulation yields almost no pseudoaligned reads; not pursued). Mean over 3 replicates of the median gene TV of within-gene fractions:

| fit | sequins | SIRV-4 | SIRV E2 |
|---|---|---|---|
| JOLI SR + both ONT, read-end model | **0.064** | 0.143 | 0.131 |
| JOLI direct cDNA, read-end model | 0.073 | 0.172 | 0.183 |
| oarfish direct cDNA | 0.067 | 0.237 | 0.137 |
| oarfish direct cDNA, truncation model | 0.070 | **0.141** | **0.118** |
| IsoQuant direct cDNA | 0.073 | 0.236 | 0.232 |
| lr-kallisto direct cDNA | 0.080 | 0.265 | 0.231 |
| NanoCount direct cDNA | 0.085 | 0.241 | 0.236 |
| miniQuant SR + PCR-cDNA | 0.068 | 0.164 | 0.191 |
| miniQuant SR + direct cDNA | 0.084 | 0.196 | 0.204 |
| salmon SR, bias correction | 0.122 | 0.253 | 0.293 |

The joint JOLI fit is best on sequins and second to oarfish's truncation model on both SIRV mixes; it beats the hybrid miniQuant everywhere. Among long-read-only fits, oarfish's learned truncation model (3'/5'/full-length mixture) beats JOLI's anchored read-end model on SIRVs (0.141 vs 0.172, 0.118 vs 0.183) and ties on sequins: the LR read-end model is where JOLI loses ground. Each SG-NEx Illumina FASTQ starts with ~26M 8-bp index-like reads before ~78M real pairs (hence salmon's ~41% mapping rate); all SR fits use only the real pairs.

### 2026-11-25 Same-cell Parse SR + ONT LR (IGVF mouse cortex): short reads help held-out long reads

Data: IGVF B01_13H left cortex subpool (Loving, Sullivan, Reese et al.; open access): Parse Evercode WT v2 Illumina and ONT R10 reads of the same nuclei, 8 mice (4 B6J, 4 CAST/EiJ) multiplexed by round-1 well. Short reads: salmon/alevin-fry `--splitseqV2` with knee cell calling to GENCODE vM37 spliced + unspliced targets (`analyses/igvf_cortex/sr_align.sh`); cells = round-1 well × round-2 × round-3 indices, so a well's oligo-dT and random-hexamer barcodes form one cell; B6J nuclei with ≥ 500 SR UMIs kept (5,687; the reference is GRCm39); CellTypist Mouse_Isocortex_Hippocampus labels (13 types with ≥ 100 cells, L4/5 IT 1,721 to L2/3 IT PPP 113). Long reads: Parse WT v2 barcodes called in ONT reads with tealeaf's long-read caller given the WT v2 linkers (22 and 30 nt; whitelists and linkers in Illumina read-2 orientation), 38–42% of reads called (most others carry no linker at either end); minimap2 map-ont; one read per molecule: 7.56M molecules in these cells, median 1,070 gene-unique molecules per cell (`ont_barcodes.py`, `run.sh`). Evaluation with the PBMC held-out pipeline (`heldout_lr.py`, `heldout_rescore.py`): 10% of each cell type's ONT molecules held out, training on 5%, 25% or 90% of the rest.

Unsmoothed gain per held-out molecule over LR_design (the same design prior without short reads; common molecules 98–99% of the held-out set):

| fit | 5% all / within gene | 25% | 90% |
|---|---|---|---|
| joint (one profile per cell type, all bias models) | +0.101 / +0.033 | +0.032 / +0.005 | +0.014 / +0.002 |
| joint_dgene (design prior on LR units, SR rescaled per gene) | +0.037 / +0.026 | +0.015 / +0.008 | +0.012 / +0.006 |
| joint_gene (platform gene totals, shared fractions, no prior) | −2.32 / −0.51 | −0.68 / −0.23 | −0.18 / −0.07 |

Against LR alone on molecules it can score (86–98% of the held-out set), at 90% training joint_dgene gains +0.013 overall and +0.009 within gene, against +0.003 / +0.004 for LR_design; at 5% all fits lose there, but that comparison drops the 14% of molecules on transcripts the training long reads never saw, where short-read coverage matters most. With short and long reads from the same cells, short reads improve held-out long-read prediction beyond cross-cell-type sharing at every long-read depth, most when long reads are sparse; in the Parse/Kinnex PBMC data (different donors) they never did. joint_gene has no prior and leaves near-zero probability on transcripts unseen in training.

### 2026-11-25 SR weight chosen on one single-cell truth replicate, scored on the other

`evaluate.py` now also scores DIU against each Joglekar replicate mouse (M1, M2; evaluation_diu_replicates.tsv). Joint consensus, median Δψ r over region × class (hippocampus-held-out runs: hippocampus units only):

| setup | SR weight 0.01 | 0.03 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|
| all bulk, M1 | 0.753 | 0.755 | 0.746 | 0.756 | 0.783 |
| all bulk, M2 | 0.651 | 0.661 | 0.663 | 0.657 | 0.666 |
| hippocampus held out, M1 | 0.685 | 0.689 | 0.695 | 0.696 | 0.699 |
| hippocampus held out, M2 | 0.875 | 0.891 | 0.899 | 0.906 | 0.898 |

Choosing on M1 picks weight 1 in both setups; on M2 it is best (all bulk) or within 0.008 of the best (hippocampus held out). Differences among weights 0.03–1 are small (≤ 0.015 on M2) next to the replicate difference; 0.01 is consistently worst. A held-out single-cell long-read replicate is a usable weight criterion (held-out bulk long reads were not); it favours full weight, but weights 0.1–1 are equivalent within noise, so the default stays 0.3.

### 2026-11-24 Tabula Sapiens: held-out heart donors, tissue vs per-library composition

`fit.py holdout_donor=<donor>`: all heart PacBio libraries of one donor left out of LR_bulk and the joint fit (SR weight 0.3), then scored under the joint heart mixture and under the heart bulk profile of the other donors. `composition_by=library`: each bulk library's composition by gene-level deconvolution of its own single-gene-EC long-read counts against the Smart-seq2 class profiles (held-out libraries included, so their gene-level counts enter their weights). Per-library compositions follow chamber anatomy: atria fibroblast 0.19–0.23, endothelial 0.11–0.15; ventricles and septum fibroblast 0.04–0.17, endothelial 0.13–0.27; cardiomyocytes 0.45–0.60.

| held-out donor | per-library composition all / within gene | tissue composition all / within gene |
|---|---|---|
| ENCDO856ZOJ (LV, LA, RA, RV) | +0.0118 / −0.0013 | −0.0034 / −0.0015 |
| ENCDO520EJG (RA + 4 ventricular) | +0.0112 / −0.0013 | −0.0004 / −0.0010 |

Gain per held-out molecule over the heart bulk profile. Per-library composition improves prediction overall (partly through the held-out libraries' own gene counts in their weights), while a single heart composition matches the baseline; within gene every joint variant is about 0.001 below the pooled heart profile. Chamber differences in cell mixture are predicted at gene level but give no within-gene (isoform) gain, as in PBMC: bulk long reads here show little cell-type isoform signal beyond the pooled tissue profile.

### 2026-11-23 Atlas default SR weight 0.3: reference refits

`fit.py` default `SR_WEIGHT = 0.3`. Mouse brain, all data, default prior, composition from gene-level SR profiles (cortex 92% neuron, hippocampus 68%): converged in 2,247 steps (5 h). Against Joglekar: consensus gene TV 0.148, specificity 0.006, DIU Δψ r 0.668, sign agreement 0.808; base units 0.155 / 0.014 / 0.596 / 0.788 (full SR weight: consensus 0.665 / 0.823, units 0.631 / 0.811). The consensus profile is the estimate to report at this weight. Tabula Sapiens muscle + heart (2% of SR fragments, deconvolved composition) converged in 5,622 steps (5 h); evaluation pending (no single-cell isoform truth for these tissues).

### 2026-11-22 Leave-one-region-out: hippocampus bulk long reads held out

`fit.py holdout_region=Hippocampus`: the hippocampus ENCODE libraries are left out of LR_bulk and the joint fit; hippocampus base units are informed by their Smart-seq2 groups, the class and lineage effects shared with cortex, and the prior. All hippocampus bulk molecules are scored under the hippocampus mixture (deconvolved composition, read-end model fitted on cortex) and under the cortex bulk profile (baseline). Default prior, SR weight grid; truth scores for the hippocampus consensus units:

| SR weight | held-out bulk LR all / within gene (vs cortex profile) | Joglekar hippocampus DIU Δψ r | sign agreement | gene TV |
|---|---|---|---|---|
| 1 | −1.72 / −0.267 | 0.674 | 0.874 | 0.151 |
| 0.3 | −1.85 / −0.247 | 0.716 | 0.874 | 0.154 |
| 0.1 | −1.92 / −0.224 | 0.713 | 0.868 | 0.156 |
| 0.03 | −2.32 / −0.199 | 0.710 | 0.868 | 0.156 |
| 0.01 | −2.59 / −0.180 | 0.706 | 0.848 | 0.149 |

The two held-out scores pull opposite ways (all, dominated by gene level, prefers weight 1; within gene prefers 0.01), while the truth's cell-type differences are best and flat for weights 0.03–0.3. Without hippocampus bulk the hippocampus units' DIU is higher than with it (0.71 vs 0.665), consistent with bulk mixture fitting pulling units. For predicting a nearby region's bulk molecules, the cortex bulk profile beats every joint fit by far (−1.7 nats per molecule), but it has no cell-type resolution. Neither held-out bulk score selects the weight the truth prefers; across the brain runs the truth points to a weight of about 0.1–0.3 under the default prior.

### 2026-11-21 Choosing the SR weight by held-out bulk long reads does not work

`fit.py lr_test=0.1` holds out 10% of each ENCODE bulk library's molecules (binomial thinning of EC counts, fixed seed, `joli.paf.split_library`) and scores them under the joint mixture and LR_bulk; `select_srw.py` compares runs on common ECs. Default prior, composition from gene-level SR profiles (estimated on all long reads), SR weight grid:

| SR weight | held-out bulk LR all / within gene (vs LR_bulk) | Joglekar DIU Δψ r, consensus | sign agreement | gene TV |
|---|---|---|---|---|
| 1 | −0.0306 / −0.0131 | 0.664 | 0.824 | 0.146 |
| 0.3 | −0.0098 / −0.0049 | 0.664 | 0.808 | 0.149 |
| 0.1 | −0.0028 / −0.0017 | 0.642 | 0.804 | 0.146 |
| 0.03 | −0.0006 / −0.0004 | 0.630 | 0.796 | 0.144 |
| 0.01 | −0.0001 / −0.0001 | 0.611 | 0.781 | 0.133 |

Held-out molecules of a library seen in training only test the mixture's bulk profile, so the criterion falls monotonically to the smallest weight, where the joint fit reproduces LR_bulk, while the truth's cell-type differences decline (gently under the default prior; steeply with strong class shrinkage). A criterion sensitive to the cell-type split: leave-one-region-out bulk prediction (fit without one region's bulk long reads, predict them from that region's Smart-seq2 groups, the shared class and lineage effects and its composition), which is also the atlas use case for regions without bulk long reads.

### 2026-11-20 Mouse brain: class shrinkage and SR tempering against the Joglekar truth

The PBMC settings (strong class shrinkage, tempered SR likelihood) on the mouse-brain fit, composition from gene-level SR profiles fixed as read shares; fit.py options tau, lsd, srw (class sd positional; region sd 2 throughout). Medians over region × class against Joglekar P56 (common genes; DIU genes as before):

| run | gene TV | specificity | DIU Δψ r (consensus) | DIU sign agreement |
|---|---|---|---|---|
| LR_bulk | 0.105 | 0 | 0 | – |
| τ 1, lineage sd 2, class sd 1, SR × 1 | 0.160 | 0.011 | 0.631 (0.665) | 0.811 (0.823) |
| τ 0.1, lineage/class sd 0.03, SR × 1 | 0.155 | 0.011 | 0.633 (0.619) | 0.792 |
| τ 0.1, lineage/class sd 0.1, SR × 0.1 | 0.136 | 0.012 | 0.566 (0.582) | 0.768 |
| τ 0.1, lineage/class sd 0.03, SR × 0.02 | 0.125 | 0.003 | 0.489 (0.498) | 0.733 |

At full SR weight the Smart-seq2 groups set the cell-type differences even under a strong prior; tempering lets the prior pull the classes together, improving absolute agreement with the long-read platform (TV towards LR_bulk's 0.105) but losing the cell-type isoform differences the truth confirms. In PBMC (Kinnex with almost no cell-type isoform signal) the same SR pull only hurt; here it carries the signal. The SR weight therefore has to be chosen from data, e.g. by held-out long-read likelihood (held-out bulk libraries, or held-out cell-type molecules where labels exist), not fixed.

### 2026-11-19 PBMC: Smart-seq2 + label-free bulk Kinnex predicting cell-type Kinnex

The atlas setting on PBMC, where long reads carry cell labels (`analyses/pbmc_ss2/predict_kinnex.py`). 10x Kinnex molecules: 10% held out (fixed per-molecule split, as heldout_lr.py), 25% of the rest for training; training molecules of all labelled cells pooled per kit × source library into 7 label-free bulk libraries. Smart-seq2 groups (other donors) and Kinnex types merged into 6 classes (CD4 T, CD8/cytotoxic T with MAIT, NK, B, classical and non-classical monocytes). Fits: LR_bulk (one profile per bulk library), joint (design_gene: class base units with intercept + lineage + class prior, unit noise τ = 1, class sd 0.5; Smart-seq2 groups rescaled per gene; bulk libraries as read-share mixtures with composition from gene-level deconvolution), LR_celltype (labelled training long reads, the ceiling). Scores: log-likelihood per held-out molecule (cell type × kit × library) on ECs every fit can score, gain over LR_bulk.

| | LR_celltype | joint | joint_noSR | joint_truecomp |
|---|---|---|---|---|
| all | +0.075 | −0.732 | −1.759 | −0.703 |
| within gene | +0.0006 | −0.215 | −0.271 | −0.251 |

joint_noSR is the same bulk mixture without Smart-seq2 reads; joint_truecomp uses the training molecules' label shares as composition (diagnostic). Deconvolved vs true composition: CD8 T 0.39 / 0.16, classical monocytes 0.35 / 0.39, CD4 T 0.12 / 0.17, B 0.07 / 0.06, non-classical monocytes 0.04 / 0.14, NK 0.04 / 0.04 (5% of molecules are in other types). Composition error does not explain the loss (true composition gives the same scores), and Smart-seq2 reads help relative to the bulk mixture alone, mostly at gene level. The loss comes from splitting bulk into class profiles: in these Kinnex data even the labelled ceiling gains only 0.0006 nats per molecule within gene, so the bulk profile is near-optimal there, and label-free class profiles (weakly identified, unit noise τ = 1) add variance. Overall scores also favour LR_bulk because its libraries share donors with the held-out molecules, while class gene totals come from other donors' Smart-seq2. Stronger shrinkage does not help (joint, gain over LR_bulk all / within gene): τ 1 −0.732 / −0.215, τ 0.3 −0.696 / −0.200, τ 0.1 −0.635 / −0.194, τ 0.03 −0.651 / −0.194. With τ = 0.03 the classes share essentially one profile, which is still 0.19 nats per molecule worse within gene than LR_bulk, so the loss is in the shared within-gene fractions, not class-level variance. Hypothesis: Smart-seq2 reads (other donors, ~60× the training long reads) set the within-gene fractions through design_gene's tie and pull them away from Kinnex; checked by the label-free mixture without Smart-seq2 at τ = 0.03.

That check (−1.52 / −0.21) showed the loss was not from Smart-seq2: τ only ties each unit to its design mean, which keeps free lineage (sd 2) and class (sd 0.5) effects, so class profiles still differed strongly (CD4 T vs NK within-gene TV 0.40); and no fit puts noticeable mass on isoforms LR_bulk never sees (≤ 0.04%). Shrinking classes together through the lineage and class sds, adding a pooled bulk baseline (LR_pooled, one profile for all bulk libraries), and tempering the Smart-seq2 likelihood (counts × w):

| fit | all | within gene |
|---|---|---|
| LR_celltype (labelled, ceiling) | +0.075 | +0.0006 |
| LR_pooled | −0.024 | −0.0013 |
| joint, τ 0.1, class/lineage sd 0.1 | −0.335 (consensus −0.188) | −0.117 (−0.082) |
| joint, τ 0.1, class/lineage sd 0.03 | −0.239 (−0.376) | −0.104 (−0.100) |
| no Smart-seq2, τ 0.1, class/lineage sd 0.03 | −0.526 (−0.128) | −0.027 (−0.010) |
| joint, sd 0.03, Smart-seq2 × 0.1 | −0.077 (−0.061) | −0.018 (−0.008) |
| joint, sd 0.03, Smart-seq2 × 0.02 | −0.159 (−0.096) | −0.010 (−0.004) |
| joint, sd 0.03, Smart-seq2 × 0.005 | −0.281 (−0.108) | −0.014 (−0.006) |

Gains over LR_bulk (one profile per bulk library) per held-out molecule. Library specificity is worth little (LR_pooled −0.0013 within gene), so the comparison that matters is against LR_pooled. Findings: (1) label-free class profiles need strong shrinkage (class and lineage sd ≤ 0.1), not just small unit noise; (2) at full weight, Smart-seq2 (other donors, ~60× the training long reads) pulls within-gene fractions away from Kinnex (−0.104 vs −0.027 without it); tempering to w = 0.02–0.1 removes most of that while keeping some gene-level information; (3) no variant beats LR_pooled: the best overall is −0.061 (w = 0.1, consensus) against −0.024, the best within gene −0.004 (w = 0.02, consensus) against −0.001. The labelled ceiling is only +0.002 nats per molecule above pooled within gene, so these Kinnex data carry little cell-type isoform signal to recover, and the larger gene-level cell-type signal (+0.10 over pooled) does not transfer from other donors' Smart-seq2 through the deconvolved mixture. For the atlas fits this argues for strong class shrinkage and a tempered short-read likelihood as defaults; whether SS2 + bulk LR adds cell-type isoform information needs data where cell types differ more in isoform usage (e.g. brain) or matched donors.

### 2026-11-18 No short-read-only isoform fits in the atlas pipeline

The atlas fits (`analyses/mouse_brain/fit.py`, used for mouse brain and Tabula Sapiens) no longer fit short reads alone at isoform level. Gene-level SR profiles for the composition deconvolution come from reads in ECs whose targets are all spliced isoforms of one gene (`joli.deconv.single_gene_counts`), divided by the gene's effective length (median spliced isoform length minus mean fragment length); SR units start from their base unit's long-read profile. Mouse brain with these references: cortex 92% neuron (77% glutamatergic, 14% GABAergic), 4% astrocyte, 2% oligodendrocyte; hippocampus 68% neuron, 16% microglia, 10% oligodendrocyte (against 73% and 61% neuron with the earlier references). The mouse-brain fits above used the earlier composition; the evaluation no longer scores any short-read-only estimate.

### 2026-11-18 PBMC Smart-seq2 (Ding et al. 2020) processed for joint fits with Kinnex

Smart-seq2 PBMCs of Ding et al. 2020 (GSE132044; HCA per-cell HISAT2 BAMs, two donors), labelled with CellTypist Immune_All_Low with majority voting from the GEO counts (the labels of the Kinnex and Parse units): 16 cell type × donor groups, 577 cells, 48–497M fragment alignments per group (`analyses/pbmc_ss2/make_groups.py`, libraries via the mouse-brain scripts). A first comparison scored short-read-only isoform fits (Smart-seq2 and Parse) against the Kinnex profiles; it is withdrawn, since short reads alone do not identify isoform abundances and are never fitted or scored at isoform level. What short reads add is tested only through joint fits against the long-read-only control (held-out long reads).

### 2026-11-18 SR fragment G/C model; short-read bias is not the platform gap

`FragmentModel(gc=GCTable)` (`joli/gc.py`): fragment weight × g(k), k one of 12 G/C bins of the fragment (outer bins < 25% and > 75%); b_t = Σ_j p_j Σ_s g(GC(t, s, m_j)) from per-transcript shares of start positions per G/C bin, computed at 8 fragment lengths (100–700 bp, each fld bin uses the nearest) from ≤ 128 evenly spaced starts, sequences stored as packed G/C bits. The M-step alternates the fld fixed point (with G/C-weighted start counts) and the analogous fixed point for g. Recovers a simulated G/C curve to 5%. Also fixed in the shared fixed point: a fragment-length bin longer than every transcript has an all-zero column and could take all the mass (hidden so far because real references contain long transcripts); such bins now get 0.

SG-NEx spike-ins (mean over replicates, gene TV median of within-gene fractions):

| fit | sequins | SIRV-4 | SIRV E2 |
|---|---|---|---|
| direct cDNA, read-end model | 0.073 | 0.172 | 0.183 |
| SRfrag + both ONT, read-end model | 0.064 | 0.143 | 0.131 |
| SRfrag + G/C + both ONT, read-end model | 0.062 | 0.144 | 0.137 |

The fitted G/C curve is strong and reproducible (relative rate 0.06 at < 25% G/C, 1.2 at 50–55%, 0.08–0.15 at > 75%, alike in H9 and HEYA8), but the joint fit's isoform fractions do not change (sequins 0.064 → 0.062, SIRV-4 0.143 → 0.144, SIRV E2 0.131 → 0.137). The G/C model stays optional (off by default). (Short-read-only fits run alongside are not reported: short reads alone are not fitted at isoform level.)

### 2026-11-18 Mouse-brain pilot: deconvolved composition, read-share mixtures, monotone design_gene fits

Composition by gene-level deconvolution (`joli/deconv.py`: multinomial mixture weights fitted by EM on gene counts, the joint model's mixture likelihood aggregated to genes; `analyses/mouse_brain/composition.py`). Bulk profile: LR_bulk molar fractions summed per gene (spliced targets). References: SR_only region × class profiles (mean over ages); for cortex also Allen MOp SMART-seq glutamatergic and GABAergic neurons (exon reads per class divided by median spliced transcript length), because the one Tabula Muris Senis cortex neuron group (50 cells) expresses little Slc17a7 (12 TPM against 443 in bulk cortex) and with TMS references alone cortex came out ~50% OPC. Result: cortex 73% neuron (66% glutamatergic, 7% GABAergic), 9% astrocyte, 8% OPC, 8% oligodendrocyte; hippocampus 61% neuron, 12% OPC, 11% oligodendrocyte, 11% microglia.

Convergence. With the composition fixed (molecule shares), the joint fit hit 20,000 MM steps without converging and the reported log-likelihood fell between outer iterations. Instrumenting each run showed bias M-steps always raise the posterior and the 1e-10 restart floor costs ~2e5, but ~30% of MM iterates lowered it (up to 1.5e6 per step). Cause: the design_gene M-step maximises the surrogate over unnormalised base-unit rows and then normalises; for one-hot libraries this is harmless (scale invariance), but with fixed molecule shares rescaling a unit changes its share of the mixture. A sum-to-one constrained solve per base row (Lagrange multiplier) failed: for 11 of 14 mixture rows the unconstrained solution summed to ~0.89 and the multiplier lies beyond −min D, where the per-entry maximiser stops existing. That is a model problem: with molecule shares fixed, a unit whose profile attracts fewer reads than its share can only comply by moving mass to rarely sampled transcripts. Fix: read-share mixtures (`JointEM(mixture="reads")`), P(read) = Σ_k w_k θ_k·c / θ_k·b with w_k the share of the library's reads from unit k; each unit is normalised by its own rate, the likelihood is invariant to each unit's scale, and plain normalisation keeps MM monotone. E-step: μ_l = Σ_k (w_k/β_lk) θ_k with β_lk = θ_k·b_l, D_k = N_lk b_l / β_lk with N_lk the expected reads from unit k. SQUAREM also falls back to the plain MM step when an accepted extrapolation lowers the objective. Molecule shares remain the default and are needed for composition estimation.

Fixed composition with read shares: no decreasing iterate after the first step (whose start, SR_only and LR_bulk profiles, is off the design_gene manifold), final run converged in 1,638 steps, 2 h 28 min in all (16 cores, 62 GB). Against Joglekar (same scores as above):

| estimate | median gene TV | specificity | DIU Δψ Pearson (median) | DIU sign agreement |
|---|---|---|---|---|
| LR_bulk | 0.104 | 0 | 0 | – |
| joint (composition from EM) | 0.160 | 0.014 | 0.639 | 0.811 |
| joint (deconvolved, read shares) | 0.157 | 0.012 | 0.631 | 0.806 |
| joint consensus (EM) | 0.136 | 0.013 | 0.674 | 0.829 |
| joint consensus (deconvolved) | 0.142 | 0.008 | 0.657 | 0.819 |

The base units that absorbed the bulk profile under EM composition recover (DIU r cortex OPC −0.03 → 0.53, hippocampus astrocyte −0.45 → 0.19), so no joint unit fails any more; medians change little, and the consensus profile, which had already avoided the failures, is slightly worse.

### 2026-11-02 Scaling the joint fit to all molecules

Profile of the 5% fit (20–50M EC positions, L = 215 libraries, K = 21 one-hot units, T ≈ 250k): EM dominates (bias M-steps and weight updates < 3%), and per MM step the dense (L, T) work (π θ products and fresh 430 MB temporaries) cost more than the Rust kernels. Changes and measurements (16 threads, real Kinnex + Parse libraries unless noted):
- One-hot π path: library rows of G and the rate matrix grouped by unit, B by per-unit matrix-vector products, Z and D by slice sums; `_estep` 504 → 360 ms on the synthetic 20M-position benchmark.
- ECs ordered by smallest transcript index in `_FlatLibrary` (isoforms of a gene have adjacent indices, so consecutive ECs touch nearby entries of μ and g): kernel 12.9 → 5.0 ns per position on one thread; all 70 libraries (50M positions) 115 → 79 ms; MM step 224 → 165 ms.
- Library dispatch: libraries above 2/threads of all positions are split over all threads (EC blocks with per-thread accumulators), the rest run in a pool largest first: 66 ms against 102 ms with every library on one thread. Kernel scaling is 5.8× at 8 threads and flat to 16.
- Memory: `FlatECs` stores per-EC transcripts, features (int8) and weights flat, and `_FlatLibrary` gathers from them without per-EC Python objects. The joint script builds libraries one RAD dump or one long-read source library at a time; the old loader held all ~2.4B long-read alignments in one table.
- EC construction: no sort when a read's alignments are contiguous (the set hash is order-independent), and a 64-bit factorize with a 128-bit consistency check in place of a 3-column groupby: per 48M alignments 24 → ~9 s. One full 10x library (K3e, 53M molecules) collapses to 8.2M ECs in 74 s including file reads.

Extrapolated full data: ~500M positions (~22 GB in JointEM), ~1 s per MM step.

Full-data run (all 123M SR and 888M LR molecules in labelled cells, 76 SR + 139 LR libraries, 21 units): 671M EC positions, 1 h 29 min on 16 cores, peak 70 GB. Library build 25 min (SR 3 min per RAD dump; LR 50–280 s per source library, 7–23M ECs each); LR fit 27 min, joint_plain 6 min, joint 31 min, all converged. Within the bias fits, M-steps and weight updates (numpy over all positions, ~10 s and ~5 s per outer iteration per fit) now take longer than EM (~770 s vs 1,070 s in the joint fit). Estimates: SR poly(dT) $\log\kappa = -8.6 + 1.59$, LR $-8.6 - 0.66$ (3') / $-0.62$ (5'); unspliced TPM share per cell type 6–27% (mean 15%); read-end components as in the 5% fit ($\pi_{5'}$ 0.71 / 0.67; full-length fraction 0.35–0.42 at 1 kb). Against the 5% fit, TPM TV per cell type is 0.02–0.51 (mean 0.13 for LR, 0.17 joint), smallest for the largest types: the subsample was depth-limited for most cell types.

Bias M-steps per unique key: every bias model depends on a position only through its (transcript, features) key, and keys are far fewer than positions (145M alignments of three 10x chunks: 10M keys). `fit_bias(aggregate=True)` builds per-library key tables (int32 row per position) and per-model tables over the union of their libraries' keys; model weights and M-steps run per key in numpy, and two compiled kernels do the per-position passes (`joli_scatter_counts` sums expected reads into key rows without a per-position z, `joli_gather_weights` sets c = base c × w[row]). `LengthBias.mstep` is vectorised over libraries. Same likelihoods and parameters as the per-position path (tested on both backends). On 50M real positions, M-steps + weight updates per outer iteration 11.6 → 4.0 s. Full-data rerun: joint fit M-steps + weights 1,072 → 391 s and LR fit 986 → 303 s, identical log-likelihoods, peak 67 GB. That run landed on an older node (28-core Intel) where the unchanged parts took ~1.7× longer (EM 767 → 1,283 s, library build 1,487 → 2,830 s), so the like-for-like gain in the bias updates is ~4–5×.

Mouse-brain design_gene fit (2026-11-16; K = 73 units, 27 base, 46 SR units in one scale group, 45 of 91 libraries mixtures, T = 145k compact transcripts, 109k gene groups): ~12 s per MM step, of which E-step 0.6 s and the design_gene M-step ~10.5 s. Almost all of the M-step was the alternation for the shared scale group (per-unit Python dot products), slowed by BLAS thread oversubscription (the node exposes 32 cores to OpenBLAS in a 16-core job): 3.6 s per call against 0.05 s with OPENBLAS_NUM_THREADS set. Vectorised (all scaled units in one 2D bincount, gene sums of Z once per M-step, group alternation by matrix-vector products): M-step 10.5 → 1.9 s, unchanged output (1e-14). The remainder is memory-bound gathers and bincounts over (scaled units × T). A mixed E-step path (one-hot rows by unit slices, mixture rows dense) matched the dense path but was slower here (1.3 vs 0.6 s), so the one-hot path stays limited to fully one-hot π.

### 2026-10-28 Rust E-step kernels

`rust/joli_kernels` (C ABI, ctypes, no dependencies) implements the E-step over one library's flat EC layout; `JointEM(backend="auto")` uses it when built, numpy otherwise, and tests check agreement to 1e-10. On a dedicated node one E-step takes 6.8 ms against numpy's 13.1 ms (1.2M positions) and 13.7 against 23.0 ms (2.4M); the simulated SR+LR fit drops from 8.2 to 6.0 s. Splitting one library over threads loses at these sizes (a two-pass gather doubles memory traffic, and thread start-up and cold caches cost more than a 7–14 ms call), so libraries run concurrently in a thread pool (ctypes releases the GIL) and the two-pass kernel is used only from 5M positions per thread.

Profiling the MM step (cProfile, rust backend, one thread): with one unit (simulated SR+LR) a step took 34 ms, of which 18 ms in the kernel; with 16 libraries in 16 units (K = 16, T = 218k) 445 ms, of which 178 ms in the kernel and the rest dense K × T numpy work: per-library T-length temporaries for $\mu$, Z and D, masked `np.where` passes in the update, and SQUAREM vector algebra. Changes: (1) accumulate over libraries with two matrix products on stacked arrays, $Z = \theta \odot (\pi^\top G)$ and $D = (\pi \odot N/B)^\top B_{\mathrm{mat}}$, with the kernel writing $g_l$ into rows of a preallocated $G$ ($L \times T$); (2) keep $\theta$ on transcripts that occur in some library's ECs (73% of targets for the simulated SR library, 39% for a small Parse pseudobulk), with libraries keeping global indices and rates for the bias models and `run()` taking and returning full-length arrays; (3) drop the masks (inactive entries have zero numerator) and update in place. Result: 34 → 16 ms per step (one unit) and 445 → 292 ms (16 units), Python share 55% → 34% in the 16-unit case, with identical fits (simulated SR+LR, same 508 steps and log-likelihood, $\theta$ within 3e-12). Running libraries concurrently (16 libraries, dedicated node) takes the E-step from 94 to 66 ms; the kernel is memory-latency bound.

## Requirements added 2026-10-27

- Primer and coverage bias awareness. Parse (oligo-dT and random-hexamer RT in the same cell), Smart-seq2 (3' bias in degraded samples) and LR (5' truncation, length-dependent capture) all violate $c_{let}=1$, $b_{lt}=$ effective length. The bias model enters through $b_{lt}$ (expected reads per molecule, integrating a positional density over transcript coordinates) and $c_{let}$ (the share of that density falling in positions that produce EC $e$). This needs read positions, which kallisto's TCC output drops. Options are tealeaf's aligner (it already computes primer-specific read opportunities for Parse), salmon/alevin-fry selective alignment, or minimap2 for LR. Bias parameters (a few per library and primer, e.g. a positional density on relative coordinates) can be fitted by an outer M-step.
- Atlas efficiency. Thousands of libraries × ~200k transcripts. The E-step is a sparse gather/scatter over (EC, transcript) positions and parallelises over libraries. Plan is a Rust kernel with a C ABI called through ctypes (the pattern of `tealeaf/rust/native_align`), with numpy kept as the reference implementation, plus SQUAREM.
- Cell-type composition for the atlas. Bulk tissue LR libraries are mixtures over cell types ($\pi_{lk}$ above). $\pi_{lk}$ should be estimated, not fixed: initialise from single-cell references (deconvolution on gene-level counts) and update within the EM. The M-step for $\pi_l$ has the same MM form, with a Dirichlet prior centred on the reference-based estimate. Composition is in molecule units, so it has to account for cell-type differences in mRNA content.

## Next steps (brainstorm, 2026-10-27)

Goal: joint SR+LR isoform quantification across many samples, such as single-cell metacells or fine cell states, where SR and LR libraries need not be paired one-to-one.

1. Reproduce and re-evaluate. Run the JK SS/MS pipeline end to end in a fresh env. Make the generating truth the default in `run_gt_comparison.py`. Add a per-gene isoform-fraction (DTU-style) metric, since multi-sample sharing should mostly help within-gene proportions.
2. Joint SR+LR likelihood. Keep one molar abundance $\theta_s$ per biological unit. Platform $p \in \{\mathrm{SR},\mathrm{LR}\}$ observes EC $e$ with probability $\propto \sum_t \theta_{st}\, b_{pt}\, c^{p}_{et}$, where $c^p_{et}$ is the platform's EC compatibility/likelihood and $b_{pt}$ is a platform sampling weight (effective length for SR, a learned length/truncation bias for LR). The E-steps stay per platform and the M-step pools expected molecule counts. MPAQT and miniQuant do this for bulk single samples. Our contribution is the multi-sample part.
3. Proper empirical Bayes for the prior. Replace plug-in Dirichlet ML with VI/CAVI ($q(\theta_s)$ Dirichlet, $\alpha$ updated from $E_q[\log\theta_s]$ by Minka fixed point or Adam on the ELBO). This should remove the single-tx flags and the $\alpha$ explosions, and it gives posterior uncertainty.
4. Structured prior (gene expression × within-gene fractions). Not pursued for now (decision 2026-10-27): stay with pure transcript-level quantification.
5. Flexible matching. Introduce latent units $k$ (cell states, metacells) with $\theta_k$. Each library $l$ (SR or LR, a cell, metacell or pseudobulk) is a mixture $\sum_k \pi_{lk}\theta_k$ with $\pi_{lk}$ known (same cells, shared barcodes), soft (cell-type composition) or estimated. Two ways to share across units:
   - Tree prior, $\theta_k \sim \mathrm{Dir}(\kappa\, \theta_{\mathrm{parent}(k)})$, so fine states with only SR borrow LR information from coarser ancestors.
   - Design matrix, $\theta_l = \mathrm{softmax}(\eta_l)$ with $\eta_l = B^\top x_l + \epsilon_l$, where $x_l \in \mathbb{R}^D$ codes the covariates of library $l$ (donor, tissue, cell type, condition, platform), $B \in \mathbb{R}^{D\times T}$ is shrunk (ridge or random effects), and $\epsilon_l \in \mathbb{R}^T$ is library-level noise. A tree is the special case where $x_l$ indicates the ancestors of $l$. This also allows crossed factors, e.g. SR from donors A,B and LR from donor C sharing a cell-type effect.
6. Single-cell specifics. Account for UMIs. 10x SR (3' or 5') is used only for barcodes, cell labels and expression, never for isoforms. Isoform-informative SR comes from full-length plate methods (Smart-seq2/3) or Parse/Split-seq (random-hexamer RT). Use lr-kallisto/bustools barcode handling. Batch the EM on GPU (torch sparse) across thousands of libraries.
7. Simulation. Extend `Simulations/` to generate cell states with planted DTU, and SR/LR designs with mismatched resolution (e.g. SR per fine state, LR per coarse type).
8. Baselines. lr-kallisto, oarfish, IsoQuant, Bambu/Bambu-Clump, MPAQT, miniQuant, Isosceles (single-cell pseudobulk).
9. Housekeeping. Move to a uv-managed venv, turn `JOLI_Kallisto/core` into an importable package (replacing the `sys.path` inserts), and retire `AT_code` once JK covers VI. The target is a new paper, not a revision of the 2025 JOLI preprint.

## Data survey (2026-10-27)

Matching types: exact (same library cDNA or same cells), same biosample, same donor, or only same cell type/tissue (different donors).

### On the cluster

| Dataset | SR | LR | Matching | Notes |
|---|---|---|---|---|
| LRGASP-style WTC11/H1 (student's ENCODE 2026 download, ~52 GB) | Illumina, 9 experiments | PacBio/ONT cDNA, dRNA, 6 experiments | same cell line, replicates | bulk, best for method development; also the older WTC-11 PacBio+Illumina and H1 Illumina/ONT/PacBio alignments |
| ENCODE4 PacBio human (Megan, `encode_pacbio`) | not downloaded | 138 libraries, 95 experiments, 51 tissue, 61 cell line, 22 in vitro differentiated | ENCODE often has SR on the same biosample (to check via the ENCODE API) | DLPFC ×9, heart chambers, lung, colon, adrenal, ovary, HL-60 ×8 |
| ENCODE4 PacBio mouse (Megan, `2025_mouse_longread`) | to check | yes | to check | mouse tissues |
| ENCODE4 K562/HepG2 LR (Julia, `ENCODE4_LRS_LRP2_demo_data`) | – | yes, aligned | – | with mass spec |
| PacBio Kinnex PBMC (`sc/pacbio_kinnex_pbmc`, 1.4 TB) | 10x barcodes only | 7 × 10x 3'/5' (Revio, Vega) + 1 × Parse WT | same cells LR↔barcodes; donors differ from the Parse SR sets | the Parse Kinnex library has the same chemistry as Parse SR |
| Parse PBMC whole cells (tealeaf: GSE327907, GSE334840, GSE320507, GSE285843, GSE246624, GSE295527) | Parse WT, isoform-informative | – | cell type only (to Kinnex) | 2–46 donors per series, stimulation and long-COVID designs |
| Parse brain nuclei (tealeaf: GSE233208 human, GSE189033 mouse) | Parse WT | – | – | nuclei, so intronic/precursor dominated |
| Tabula Muris (`data/archive/tabula_muris/smart_seq`, ~7.4k files) | Smart-seq2 FACS | – | tissue/cell type to mouse LR | Tabula Muris Senis has metadata only on disk; reads on AWS |
| Tabula Sapiens | Smart-seq2 (`TabulaSapiens_ss2only.h5ad`, Leaflet/SpliZ outputs; raw BAMs on AWS) | – | tissue/cell type to ENCODE4 human tissue LR | the lab's IsoformGazer uses TS v2 SS2 |
| Allen human cortex (BRAIN/NeMO, controlled, DAC-approved for DAK and Karin) | SMART-seq v4 nuclei, ~50k nuclei, 6 cortical regions (MTG, M1C, CgGr, V1C, S1C, A1C), raw FASTQ (6.7 TB) + 208 MTG neurosurgical (38 GB) | – | cell type/region to ENCODE4 DLPFC PacBio (×9) | ~90% neurons (NeuN sorted), with Allen taxonomy labels; GRU, MTG limited to HMB |
| Allen mouse MOp (Karin, processed) | SMART-seq v4 cells and nuclei, gene counts only on disk | – | cell type to mouse brain LR | raw reads are open on NeMO; the larger Allen mouse cortex+hippocampus SMART-seq set is also open |
| GTEx ONT (`ont_gtex`) | GTEx Illumina (dbGaP) | junction BEDs only on disk | same sample | full data: Glinos et al. 2022, 88 samples, 15 tissues |

### Public, not yet downloaded

- SG-NEx (Chen et al. 2025 Nat Methods, AWS open data): 7+ cell lines, Illumina + ONT dRNA/cDNA/PCR-cDNA + PacBio, replicates, spike-ins. Best bulk multi-platform benchmark with known spike-in truth.
- LR-Split-seq (Rebboah et al. 2021 Genome Biol): Split-seq SR and LR on the same cells (C2C12). The Mortazavi lab IGVF mouse founder-strain data may extend this to tissues (to check).
- 10x + LR same-cell sets (ScISOr-Seq/SnISOr-Seq brain, scNanoGPS, SiCeLoRe, FLT-seq, MAS-seq): useful only as LR-per-cell with barcodes.

NIMH_LRS (PacBio HiFi, ~99 samples) is controlled access and not used.

## Paper plan (2026-10-27)

A new paper in three parts.

1. Method development on bulk SR+LR. WTC11/H1 replicates (LRGASP/ENCODE) and SG-NEx (spike-ins, several platforms), plus simulations with known truth. Establishes the joint SR+LR likelihood and the multi-sample empirical Bayes prior against lr-kallisto, oarfish, IsoQuant, MPAQT and miniQuant.
2. Single cell/nucleus with Parse SR and LR. Parse PBMC SR (many donors and conditions) with Kinnex PBMC LR (different donors, cells barcoded so LR is per cell). Matching by cell type through the design matrix or tree. The Parse Kinnex library is a same-chemistry anchor. Held-out LR cells or donors give a real-data check of SR-only predictions.
3. Atlas demo: the best available cell-type-resolved map of human and mouse isoform usage. Isoform-informative SR from Tabula Sapiens SS2, Allen human cortex SMART-seq v4 and Parse brain nuclei (human); Tabula Muris/Senis SS2 and Allen mouse SMART-seq (mouse). LR from ENCODE4 PacBio tissues (human and mouse, bulk) and single-cell LR where available. Bulk LR libraries enter as mixtures over cell types with composition $\pi_{lk}$ estimated from single-cell references, and a tissue × cell-type design matrix (or tree) shares information across tissues, regions and studies.

Brain is the tissue where all pieces overlap for human: Allen SMART-seq v4 (cell types × 6 regions), Parse brain nuclei (GSE233208), and ENCODE4 DLPFC PacBio ×9.

## Example-gene figures (Supplementary Figs. S1–S4)

`analyses/figures/tracks.py` (reusable track panels) and `analyses/figures/gene_figures.py` (one vignette per data set). Each figure: isoform structures with exons to scale and introns shortened (`Compress`), long reads coloured by best-AS isoform (grey when tied), short-read coverage with sashimi-style junction arcs (counts labelled only for junctions that differ between the shown isoforms, `alt_junctions`), and within-gene fractions. Atlas and same-cell vignettes read from a cache written by `gene_figures.py extract <name>` (batch job; scans PAFs, SR fragment tables, the Parse RAD dump).

- **S1 SIRV7** (SG-NEx HEYA8, SIRV E2): 2,709 direct cDNA reads (24% tied). Long reads alone overweight SIRV706 (0.41 vs 0.30) and underweight SIRV705/701; SR+LR moves all three towards truth (gene TV 0.145 → 0.088, 3-replicate mean).
- **S2 Stxbp1** (IGVF B6J same-cell; 5% LR training vs 90% reference): isoforms differ by a 126-nt exon near the 3' end. TV to reference, JOLI vs LR-alone: L2/3 IT 0.07 vs 0.21, astrocytes 0.18 vs 0.41, oligodendrocytes 0.18 vs 0.19 (no gain). Chosen by: ≥30 TPM in all three types, pairwise DIU TV > 0.3, JOLI TV ≤ 0.25 everywhere, mean gain > 0.1. Septin8 (gain driven by LR-alone collapse, 3' UTR differences) and Dmxl2 (same) rejected.
- **S3 Bin1** (mouse atlas, cortex): neurons use Bin1-201 (includes exons skipped in glia). Bin1-201 fraction: bulk LR 0.58 everywhere; JOLI 0.81 neurons, ≤0.06 glia; Joglekar reference 0.74, ≤0.06. TV JOLI 0.06–0.21 vs bulk 0.30–0.68.
- **S4 PFN2** (human atlas): PFN2-201 vs -203 differ in the last-exon acceptor. PFN2-203 reference 0.25 neurons, 0.51/0.58 oligo/astro; JOLI 0.08–0.10 vs 0.32/0.87: direction right, size not. SR junction counts show the shift directly. NF1 tried first: DLPFC PacBio reads cover mostly its 3' end and JOLI put weight on a truncated isoform.
- Truth tables (Joglekar, Hardwick) contain a pooled `|all` column next to per-sample columns; the reference mean must exclude it.
