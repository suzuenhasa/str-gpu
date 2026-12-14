#include "common.hpp"
#include "str_gpu_engine.cuh"
#include "str_io.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::printf(
        "str-gpu — Zero-Dependency CUDA Clinical Repeat-Expansion & Genome-Wide STR Genotyper\n"
        "Usage:\n"
        "  str-gpu selftest --catalog <eh_grch38_catalog.json>\n"
        "  str-gpu bench    [--n-loci 50000] [--depth 30] [--cpu-loci 1000]\n"
        "  str-gpu call     --catalog <eh_grch38_catalog.json> --ref <hg38.fa.gz> --bam <sample.bam> [--out <calls.tsv>]\n");
}

void print_gpu_info() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        std::printf("[str-gpu] Device: %s (SM %d.%d, %d SMs, %.2f GB VRAM)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    }
}

int run_selftest(const strg::CliArgs& args) {
    print_gpu_info();
    std::string cat = args.get("catalog", "data/eh_grch38_catalog.json");
    auto loci = strg::load_eh_catalog_json(cat, "");

    std::vector<strg::TruthGenotype> truth;
    auto reads = strg::simulate_str_cohort(loci, truth, static_cast<int>(loci.size()), 30.0, 150, 0.04, 0.003, 2026);

    std::vector<strg::StrGenotypeCall> gc, cc;
    strg::gpu_genotype_strs(loci, reads, gc); // warmup
    auto gst = strg::gpu_genotype_strs(loci, reads, gc);
    auto cst = strg::cpu_genotype_strs(loci, reads, cc, 8);

    size_t exact_norm = 0, tot_norm = 0, exp_tot = 0, exp_recalled = 0, gpu_cpu_match = 0;
    double exp_mae = 0.0;
    for (size_t i = 0; i < loci.size(); ++i) {
        if (gc[i].c1 == cc[i].c1 && gc[i].c2 == cc[i].c2) ++gpu_cpu_match;
        bool is_exp = (truth[i].c2 * loci[i].motif_len > 150);
        if (!is_exp) {
            ++tot_norm;
            if (gc[i].c1 == truth[i].c1 && gc[i].c2 == truth[i].c2) ++exact_norm;
        } else {
            ++exp_tot;
            if (gc[i].c2 * loci[i].motif_len > 140) ++exp_recalled;
            exp_mae += std::abs(gc[i].c2 - truth[i].c2);
        }
    }
    std::printf("\n=== str-gpu Clinical Catalog Self-Test (%zu ExpansionHunter loci @ 30x) ===\n", loci.size());
    std::printf("  GPU vs CPU Parity  : %zu / %zu exact (%.2f%%)\n",
                gpu_cpu_match, loci.size(), 100.0 * gpu_cpu_match / loci.size());
    std::printf("  Normal Alleles     : %zu / %zu exact diploid genotypes (%.2f%%)\n",
                exact_norm, tot_norm, tot_norm ? 100.0 * exact_norm / tot_norm : 100.0);
    std::printf("  Pathogenic (>150bp): %zu / %zu expansions recalled (%.1f%%), MAE = %.1f copies\n",
                exp_recalled, exp_tot, exp_tot ? 100.0 * exp_recalled / exp_tot : 100.0,
                exp_tot ? exp_mae / exp_tot : 0.0);
    std::printf("  Sample clinical calls:\n");
    for (size_t i = 0; i < std::min<size_t>(10, loci.size()); ++i) {
        std::printf("    %-10s (%-6s) truth=%3d/%-3d | call=%3d/%-3d (CI:[%d-%d]/[%d-%d]) GQ=%4.1f | span=%u flk=%u irr=%u\n",
                    loci[i].id.c_str(), loci[i].motif_str.c_str(),
                    truth[i].c1, truth[i].c2, gc[i].c1, gc[i].c2,
                    gc[i].c1_lo, gc[i].c1_hi, gc[i].c2_lo, gc[i].c2_hi,
                    gc[i].gq, gc[i].n_span, gc[i].n_flank, gc[i].n_irr);
    }
    std::printf("  GPU=%.2f ms (align=%.2f, MLE=%.2f) | CPU 8T=%.2f ms\n",
                gst.ms_total, gst.ms_gpu_align, gst.ms_gpu_mle, cst.ms_total);
    return (gpu_cpu_match == loci.size()) ? 0 : 1;
}

int run_bench(const strg::CliArgs& args) {
    print_gpu_info();
    int n_loci = args.get_i("n-loci", 50000);
    double depth = args.get_d("depth", 30.0);
    int cpu_n = std::min(n_loci, args.get_i("cpu-loci", 2000));

    std::vector<strg::StrLocus> loci;
    std::vector<strg::TruthGenotype> truth;
    auto reads = strg::simulate_str_cohort(loci, truth, n_loci, depth, 150, 0.04, 0.003, 777);

    // Warmup on small subset
    {
        std::vector<strg::StrLocus> wl(loci.begin(), loci.begin() + std::min(256, n_loci));
        strg::StrReadPack wr;
        wr.locus_read_off.assign(reads.locus_read_off.begin(), reads.locus_read_off.begin() + wl.size() + 1);
        uint32_t nr = wr.locus_read_off.back();
        wr.read_locus_id.assign(reads.read_locus_id.begin(), reads.read_locus_id.begin() + nr);
        wr.read_len.assign(reads.read_len.begin(), reads.read_len.begin() + nr);
        wr.read_seq.assign(reads.read_seq.begin(), reads.read_seq.begin() + static_cast<size_t>(nr) * strg::MAX_READ_LEN);
        std::vector<strg::StrGenotypeCall> wc;
        strg::gpu_genotype_strs(wl, wr, wc);
    }

    std::vector<strg::StrGenotypeCall> gc;
    auto gst = strg::gpu_genotype_strs(loci, reads, gc);

    // Ground-truth accuracy across ALL n_loci!
    size_t norm_ok = 0, norm_tot = 0, exp_ok = 0, exp_tot = 0;
    double exp_mae = 0.0;
    for (int i = 0; i < n_loci; ++i) {
        bool is_exp = (truth[i].c2 * loci[i].motif_len > 150);
        if (!is_exp) {
            ++norm_tot;
            if (gc[i].c1 == truth[i].c1 && gc[i].c2 == truth[i].c2) ++norm_ok;
        } else {
            ++exp_tot;
            if (gc[i].c2 * loci[i].motif_len > 140) ++exp_ok;
            exp_mae += std::abs(gc[i].c2 - truth[i].c2);
        }
    }

    // CPU 1T & 8T benchmark on first cpu_n loci + exact parity check!
    std::vector<strg::StrLocus> cl(loci.begin(), loci.begin() + cpu_n);
    strg::StrReadPack cr;
    cr.locus_read_off.assign(reads.locus_read_off.begin(), reads.locus_read_off.begin() + cpu_n + 1);
    uint32_t cnr = cr.locus_read_off.back();
    cr.read_locus_id.assign(reads.read_locus_id.begin(), reads.read_locus_id.begin() + cnr);
    cr.read_len.assign(reads.read_len.begin(), reads.read_len.begin() + cnr);
    cr.read_seq.assign(reads.read_seq.begin(), reads.read_seq.begin() + static_cast<size_t>(cnr) * strg::MAX_READ_LEN);

    std::vector<strg::StrGenotypeCall> c1, c8;
    auto st1 = strg::cpu_genotype_strs(cl, cr, c1, 1);
    auto st8 = strg::cpu_genotype_strs(cl, cr, c8, 8);

    size_t parity = 0;
    for (int i = 0; i < cpu_n; ++i) if (gc[i].c1 == c8[i].c1 && gc[i].c2 == c8[i].c2) ++parity;

    double scale = static_cast<double>(n_loci) / static_cast<double>(cpu_n);
    double est1_s = (st1.ms_total * 1e-3) * scale;
    double est8_s = (st8.ms_total * 1e-3) * scale;
    double gpu_k_s = (gst.ms_gpu_align + gst.ms_gpu_mle) * 1e-3;
    double gpu_t_s = gst.ms_total * 1e-3;

    std::printf("\n=== str-gpu GENOME-WIDE STR BENCHMARK (%d loci @ %.0fx = %zu reads) ===\n",
                n_loci, depth, reads.read_len.size());
    std::printf("  Diploid MLE Evals : %.3f BILLION (12,880 genotypes/locus)\n",
                static_cast<double>(gst.total_diploid_evals) / 1e9);
    std::printf("  GPU Kernel Time   : %.2f ms (align=%.1f ms, MLE=%.1f ms) -> %.0f loci/s\n",
                gpu_k_s * 1e3, gst.ms_gpu_align, gst.ms_gpu_mle, static_cast<double>(n_loci) / gpu_k_s);
    std::printf("  GPU + PCIe Total  : %.2f ms (H2D=%.1f, Kern=%.1f, D2H=%.1f ms) -> %.0f loci/s\n",
                gst.ms_total, gst.ms_h2d, gpu_k_s * 1e3, gst.ms_d2h, static_cast<double>(n_loci) / gpu_t_s);
    std::printf("  CPU 1T (C++ -O3)  : %.1f ms (%d loci) -> est %.1f s full | Speedup = %.1fx (kern) / %.1fx (tot)\n",
                st1.ms_total, cpu_n, est1_s, est1_s / gpu_k_s, est1_s / gpu_t_s);
    std::printf("  CPU 8T (C++ -O3)  : %.1f ms (%d loci) -> est %.1f s full | Speedup = %.1fx (kern) / %.1fx (tot)\n",
                st8.ms_total, cpu_n, est8_s, est8_s / gpu_k_s, est8_s / gpu_t_s);
    std::printf("  GPU vs CPU Parity : %zu / %d (%.2f%%)\n", parity, cpu_n, 100.0 * parity / cpu_n);
    std::printf("  Accuracy (Normal) : %zu / %zu exact diploid calls (%.2f%%)\n",
                norm_ok, norm_tot, 100.0 * norm_ok / std::max<size_t>(1, norm_tot));
    std::printf("  Accuracy (>150bp) : %zu / %zu pathogenic expansions recalled (%.2f%%), MAE=%.2f copies\n",
                exp_ok, exp_tot, 100.0 * exp_ok / std::max<size_t>(1, exp_tot),
                exp_tot ? exp_mae / exp_tot : 0.0);
    return 0;
}

int run_call(const strg::CliArgs& args) {
    print_gpu_info();
    std::string cat = args.get("catalog", "data/eh_grch38_catalog.json");
    std::string ref = args.get("ref");
    std::string bam = args.get("bam");
    std::string out = args.get("out", "");
    if (ref.empty() || bam.empty()) throw std::runtime_error("Missing --ref or --bam");

    auto loci = strg::load_eh_catalog_json(cat, ref);
    auto reads = strg::extract_bam_reads_for_loci(bam, loci);
    std::vector<strg::StrGenotypeCall> calls;
    auto st = strg::gpu_genotype_strs(loci, reads, calls);

    std::printf("[str-gpu] Genotyped %zu loci (%zu reads) in %.2f ms (GPU=%.2f ms)\n",
                loci.size(), reads.read_len.size(), st.ms_total, st.ms_gpu_align + st.ms_gpu_mle);
    FILE* fp = out.empty() ? stdout : std::fopen(out.c_str(), "w");
    std::fprintf(fp, "locus\tchrom\tstart\tend\tmotif\tref_cn\tc1\tc2\tc1_ci\tc2_ci\tgq\tn_span\tn_flank\tn_irr\tn_total\n");
    for (size_t i = 0; i < loci.size(); ++i) {
        const auto& L = loci[i];
        const auto& C = calls[i];
        if (C.n_total == 0) continue;
        std::fprintf(fp, "%s\t%s\t%u\t%u\t%s\t%d\t%d\t%d\t%d-%d\t%d-%d\t%.1f\t%u\t%u\t%u\t%u\n",
                     L.id.c_str(), L.chrom.c_str(), L.start0, L.end0, L.motif_str.c_str(), L.ref_copies,
                     C.c1, C.c2, C.c1_lo, C.c1_hi, C.c2_lo, C.c2_hi, C.gq,
                     C.n_span, C.n_flank, C.n_irr, C.n_total);
    }
    if (!out.empty()) std::fclose(fp);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        auto args = strg::CliArgs::parse(argc, argv);
        if (args.cmd.empty() || args.cmd == "--help" || args.cmd == "-h") { print_usage(); return 0; }
        if (args.cmd == "selftest") return run_selftest(args);
        if (args.cmd == "bench") return run_bench(args);
        if (args.cmd == "call") return run_call(args);
        std::fprintf(stderr, "Unknown command: %s\n", args.cmd.c_str());
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
