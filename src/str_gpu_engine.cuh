#pragma once

#include "str_io.hpp"
#include <cstdint>
#include <vector>

namespace strg {

struct StrGenotypeCall {
    int32_t c1 = 0;             // shorter allele MLE copy number
    int32_t c2 = 0;             // longer allele MLE copy number
    int32_t c1_lo = 0, c1_hi = 0; // 95% profile-likelihood CI for c1
    int32_t c2_lo = 0, c2_hi = 0; // 95% profile-likelihood CI for c2
    float gq = 0.0f;            // Phred-scaled genotype quality
    float max_ll = 0.0f;        // maximum diploid log-likelihood
    uint16_t n_span = 0;        // spanning reads anchored on both flanks
    uint16_t n_flank = 0;       // flanking reads anchored on 1 flank
    uint16_t n_irr = 0;         // In-Repeat Reads (100% repeat motif -> resolves >150 bp expansions!)
    uint16_t n_total = 0;
};

struct StrBenchStats {
    size_t n_loci = 0;
    size_t n_reads = 0;
    uint64_t total_diploid_evals = 0;
    double ms_h2d = 0.0;
    double ms_gpu_align = 0.0;
    double ms_gpu_mle = 0.0;
    double ms_d2h = 0.0;
    double ms_total = 0.0;
};

StrBenchStats gpu_genotype_strs(const std::vector<StrLocus>& loci,
                                const StrReadPack& reads,
                                std::vector<StrGenotypeCall>& calls_out);

StrBenchStats cpu_genotype_strs(const std::vector<StrLocus>& loci,
                                const StrReadPack& reads,
                                std::vector<StrGenotypeCall>& calls_out,
                                int n_threads = 1);

} // namespace strg
