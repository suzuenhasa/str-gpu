#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strg {

static constexpr int FLANK_LEN     = 48;  // 48 bp left & right anchor flanks
static constexpr int MAX_MOTIF_BP  = 12;  // repeat motif length 1..12 bp (covers HTT, C9orf72, FMR1, ATXN10, CSTB!)
static constexpr int MAX_READ_LEN  = 160; // Illumina 100-151 bp reads
static constexpr int MAX_ALLELE_CN = 160; // Evaluates diploid genotypes c1, c2 in [0..160] (12,880 pairs/locus!)

struct StrLocus {
    std::string id;         // e.g. "HTT", "C9ORF72", "FMR1", "DMPK", "ATXN1"
    std::string chrom;      // e.g. "4", "9", "X"
    uint32_t start0 = 0;    // 0-based start
    uint32_t end0 = 0;      // 0-based end
    std::string motif_str;  // e.g. "CAG", "GGCCCC", "CGG"
    uint8_t motif_len = 0;
    uint8_t motif[MAX_MOTIF_BP];
    uint8_t left_flank[FLANK_LEN];
    uint8_t right_flank[FLANK_LEN];
    float local_depth = 30.0f; // expected read depth for IRR Poisson model
    int32_t ref_copies = 0;
};

struct StrReadPack {
    // Per-locus read ranges: locus l owns reads [locus_read_off[l] .. locus_read_off[l+1])
    std::vector<uint32_t> locus_read_off;
    std::vector<uint32_t> read_locus_id; // [n_reads]
    std::vector<uint16_t> read_len;      // [n_reads]
    std::vector<uint8_t>  read_seq;      // [n_reads * MAX_READ_LEN] 0=A,1=C,2=G,3=T,4=N
};

// Parse Illumina ExpansionHunter variant_catalog.json + attach flanks from GRCh38 FASTA (or synthetic if ref empty)
std::vector<StrLocus> load_eh_catalog_json(const std::string& json_path, const std::string& ref_fasta = "");

// Extract real overlapping reads from an indexed BAM file via samtools view
StrReadPack extract_bam_reads_for_loci(const std::string& bam_path, std::vector<StrLocus>& loci);

// Realistic 30x WGS STR + pathogenic expansion simulator (spanning + flanking + In-Repeat Reads + PCR stutter!)
struct TruthGenotype {
    int c1 = 0;
    int c2 = 0;
};
StrReadPack simulate_str_cohort(std::vector<StrLocus>& loci,
                                std::vector<TruthGenotype>& truth_out,
                                int n_loci,
                                double depth = 30.0,
                                int read_len = 150,
                                double stutter_rate = 0.04,
                                double err_rate = 0.003,
                                uint64_t seed = 42);

} // namespace strg
