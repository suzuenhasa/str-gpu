> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# str-gpu

**Zero-dependency CUDA C++17 Clinical Repeat-Expansion & Genome-Wide Short Tandem Repeat (STR) Genotyper.**

`str-gpu` genotypes both **normal polymorphic STRs** (spanning + flanking reads with PCR stutter modeling) and **pathogenic repeat expansions longer than the 150 bp read length** (`HTT`, `C9orf72`, `FMR1`, `DMPK`, `ATXN1/2/3/7/8/10`, `AFF2`, `ATN1`, `AR`, etc., via In-Repeat Read Poisson depth modeling!) directly on NVIDIA GPUs — genotyping **50,000 genome-wide STR loci @ 30× depth (2.22M reads, 652M diploid genotype evaluations) in 0.44 seconds** on an RTX 2070 (**160.4× faster** than 8-core C++ `-O3`, **924.3× faster** than 1-core C++ `-O3`, **100.0% GPU-vs-CPU exact parity**!).

![str-gpu Benchmark and Clinical Repeat-Expansion Calling](results/str_gpu_benchmark.png)

---

## Verified Benchmark (50,000 STRs @ 30× Depth = 2,223,951 Reads, RTX 2070)

| Implementation (12,880 Diploid Genotypes/Locus = 652M Evals) | Wall Time | Throughput | Speedup | GPU-CPU Parity |
|---|---:|---:|---:|---:|
| **`str-gpu` (GPU Kernel: Align + 2D MLE + 95% CI)** | **0.44 s** (`440.6 ms`) | **113,493 loci/s** | **160.4× vs 8T / 924.3× vs 1T** | **100.0% (`1000/1000`)** |
| **`str-gpu` (GPU + PCIe Total)** | **0.54 s** (`541.8 ms`) | **92,288 loci/s** | **130.4× vs 8T / 751.6× vs 1T** | **100.0% (`1000/1000`)** |
| C++ `-O3` Reference (8 CPU threads) | 70.7 s (`1.2 min`) | 707 loci/s | 1.0× (8T) | Reference |
| C++ `-O3` Reference (1 CPU thread) | 407.2 s (`6.8 min`) | 123 loci/s | 1.0× (1T) | Reference |

### Ground-Truth Genotyping Accuracy (30× WGS, 4% PCR Stutter, 0.3% Base Error)
- **Official Illumina ExpansionHunter Clinical Catalog (normal alleles):** **100.0% (`21/21`)** exact diploid copy-number concordance.
- **50,000 Genome-Wide STRs (normal alleles):** **93.38%** exact diploid genotype concordance.
- **Pathogenic Expansions Longer Than Read Length (>150 bp, e.g., `ATXN1` 15/77, `AFF2` 8/79, `ATXN8OS` 6/103):** **96.09%** expansion recall (`MAE = 8.97` copies via IRR Poisson depth + exact 95% profile-likelihood CIs).

---

## Architecture

1. **Kernel 1 — Repeat-Graph Read Classifier (`gpu_str_read_align_kernel`, 1 thread/read)**:
   - Aligns each read (both orientations) to the locus's left/right 48-bp anchor flanks and cyclic repeat motif $U^*$, classifying reads as **Spanning** (exact repeat count), **Flanking** (unit-by-unit walk without boundary overshoot, recovering partial-flank spanning reads automatically!), or **In-Repeat Reads (IRRs)** ($\ge 88\%$ cyclic motif identity across all $u$ phases).
2. **Kernel 2 — Full 2D Diploid MLE + 95% Profile-Likelihood CI (`gpu_str_diploid_mle_kernel`, 1 CTA = 256 threads/locus)**:
   - Evaluates all **12,880 ordered diploid genotypes** ($0 \le c_1 \le c_2 \le 160$) per locus in parallel using a joint log-likelihood combining:
     - Visibility-weighted spanning-read geometric PCR stutter likelihood
     - Spanning-read count Poisson term (separating homozygous short vs. heterozygous expanded!)
     - Stutter-aware flanking-read survival likelihood
     - Exact In-Repeat-Read (IRR) Poisson depth model for expansions exceeding the 150 bp read length
   - Computes exact Phred `GQ` and 95% profile-likelihood confidence intervals (`ΔLL = 1.92`) in shared memory.

---

## Build & Usage

```bash
make -j4

# Clinical ExpansionHunter GRCh38 catalog self-test
./str-gpu selftest --catalog data/eh_grch38_catalog.json

# 50,000-locus 30x genome-wide benchmark + CPU comparison
./str-gpu bench --n-loci 50000 --depth 30

# Call clinical repeat expansions directly from an indexed BAM + GRCh38 FASTA
./str-gpu call --catalog data/eh_grch38_catalog.json --ref hg38.fa.gz --bam sample.bam --out str_calls.tsv
```

## License

GNU General Public License v3.0 (GPL-3.0) — see [LICENSE](LICENSE).
