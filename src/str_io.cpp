#include "str_io.hpp"
#include "common.hpp"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace strg {

namespace {

static std::string norm_chrom(const std::string& s) {
    std::string r = s;
    if (r.size() > 3 && (r.compare(0, 3, "chr") == 0 || r.compare(0, 3, "CHR") == 0)) r = r.substr(3);
    if (r == "M") r = "MT";
    return r;
}

static std::string extract_json_str(const std::string& obj, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    auto p = obj.find(pat);
    if (p == std::string::npos) return "";
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    auto q1 = obj.find('"', p + 1);
    if (q1 == std::string::npos) return "";
    auto q2 = obj.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return obj.substr(q1 + 1, q2 - q1 - 1);
}

static uint8_t comp_base(uint8_t b) { return (b < 4u) ? static_cast<uint8_t>(3u - b) : 4u; }

} // namespace

std::vector<StrLocus> load_eh_catalog_json(const std::string& json_path, const std::string& ref_fasta) {
    Timer t;
    std::ifstream ifs(json_path);
    if (!ifs) throw std::runtime_error("Cannot open ExpansionHunter catalog: " + json_path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string txt = ss.str();

    std::vector<StrLocus> loci;
    size_t pos = 0;
    while (true) {
        auto ob = txt.find('{', pos);
        if (ob == std::string::npos) break;
        // Handle simple nested braces cleanly
        int depth = 0;
        size_t oe = ob;
        for (; oe < txt.size(); ++oe) {
            if (txt[oe] == '{') ++depth;
            else if (txt[oe] == '}') { if (--depth == 0) break; }
        }
        if (oe >= txt.size()) break;
        std::string obj = txt.substr(ob, oe - ob + 1);
        pos = oe + 1;

        std::string lid = extract_json_str(obj, "LocusId");
        std::string lstruct = extract_json_str(obj, "LocusStructure");
        std::string region = extract_json_str(obj, "ReferenceRegion");
        if (lid.empty() || lstruct.empty() || region.empty()) continue;

        // Parse primary repeat motif inside first "(...)*"
        auto lp = lstruct.find('(');
        auto rp = lstruct.find(')', lp == std::string::npos ? 0 : lp + 1);
        if (lp == std::string::npos || rp == std::string::npos) continue;
        std::string mstr = lstruct.substr(lp + 1, rp - lp - 1);
        if (mstr.empty() || mstr.size() > MAX_MOTIF_BP) continue;

        auto colon = region.find(':');
        auto dash = region.find('-', colon == std::string::npos ? 0 : colon + 1);
        if (colon == std::string::npos || dash == std::string::npos) continue;

        StrLocus loc{};
        loc.id = lid;
        loc.chrom = norm_chrom(region.substr(0, colon));
        loc.start0 = static_cast<uint32_t>(std::stoul(region.substr(colon + 1, dash - colon - 1)));
        loc.end0   = static_cast<uint32_t>(std::stoul(region.substr(dash + 1)));
        loc.motif_str = mstr;
        loc.motif_len = static_cast<uint8_t>(mstr.size());
        bool ok_m = true;
        for (size_t i = 0; i < mstr.size(); ++i) {
            uint8_t b = base_to_2bit(mstr[i]);
            if (b >= 4u) { ok_m = false; break; }
            loc.motif[i] = b;
        }
        if (!ok_m) continue;
        loc.ref_copies = static_cast<int32_t>((loc.end0 > loc.start0) ? ((loc.end0 - loc.start0) / loc.motif_len) : 0);
        std::memset(loc.left_flank, 4, sizeof(loc.left_flank));
        std::memset(loc.right_flank, 4, sizeof(loc.right_flank));
        loci.push_back(std::move(loc));
    }

    // Attach true GRCh38 flanking sequences if reference FASTA is provided
    if (!ref_fasta.empty() && !loci.empty()) {
        std::unordered_map<std::string, std::vector<size_t>> by_chr;
        for (size_t i = 0; i < loci.size(); ++i) by_chr[loci[i].chrom].push_back(i);

        gzFile gz = gzopen(ref_fasta.c_str(), "rb");
        if (!gz) throw std::runtime_error("Cannot open reference FASTA: " + ref_fasta);
        gzbuffer(gz, 1 << 22);

        std::vector<char> buf(1 << 16);
        std::string cur_chr;
        std::vector<uint8_t> seq;
        bool active = false;

        auto flush_chr = [&]() {
            if (!active || seq.empty()) return;
            auto it = by_chr.find(cur_chr);
            if (it == by_chr.end()) return;
            for (size_t li : it->second) {
                auto& L = loci[li];
                for (int k = 0; k < FLANK_LEN; ++k) {
                    int64_t p = static_cast<int64_t>(L.start0) - FLANK_LEN + k;
                    L.left_flank[k] = (p >= 0 && p < static_cast<int64_t>(seq.size())) ? seq[static_cast<size_t>(p)] : 4u;
                }
                for (int k = 0; k < FLANK_LEN; ++k) {
                    int64_t p = static_cast<int64_t>(L.end0) + k;
                    L.right_flank[k] = (p >= 0 && p < static_cast<int64_t>(seq.size())) ? seq[static_cast<size_t>(p)] : 4u;
                }
            }
        };

        while (gzgets(gz, buf.data(), static_cast<int>(buf.size())) != nullptr) {
            if (buf[0] == '>') {
                flush_chr();
                char* p = buf.data() + 1;
                while (*p == ' ' || *p == '\t') ++p;
                char* e = p;
                while (*e && *e != ' ' && *e != '\t' && *e != '\r' && *e != '\n') ++e;
                cur_chr = norm_chrom(std::string(p, static_cast<size_t>(e - p)));
                active = (by_chr.find(cur_chr) != by_chr.end());
                seq.clear();
                if (active) seq.reserve(256u << 20);
            } else if (active) {
                for (const char* p = buf.data(); *p && *p != '\n' && *p != '\r'; ++p) {
                    seq.push_back(base_to_2bit(*p));
                }
            }
        }
        flush_chr();
        gzclose(gz);
    }

    std::printf("[str-io] Loaded %zu ExpansionHunter clinical STR loci in %.1f ms\n", loci.size(), t.ms());
    return loci;
}

StrReadPack extract_bam_reads_for_loci(const std::string& bam_path, std::vector<StrLocus>& loci) {
    Timer t;
    StrReadPack pack;
    pack.locus_read_off.resize(loci.size() + 1, 0u);

    // Detect if BAM uses "chr" prefix
    std::string prefix = "";
    {
        std::string cmd = "samtools view -H '" + bam_path + "' | grep -m1 '^@SQ' 2>/dev/null";
        FILE* fp = popen(cmd.c_str(), "r");
        if (fp) {
            char line[512];
            if (std::fgets(line, sizeof(line), fp) && std::strstr(line, "SN:chr")) prefix = "chr";
            pclose(fp);
        }
    }

    std::vector<char> line(1 << 16);
    for (size_t li = 0; li < loci.size(); ++li) {
        pack.locus_read_off[li] = static_cast<uint32_t>(pack.read_len.size());
        const auto& L = loci[li];
        uint32_t qbeg = (L.start0 > 500u) ? (L.start0 - 500u) : 1u;
        uint32_t qend = L.end0 + 500u;
        std::string reg = prefix + L.chrom + ":" + std::to_string(qbeg) + "-" + std::to_string(qend);
        std::string cmd = "samtools view -F 3844 '" + bam_path + "' '" + reg + "' 2>/dev/null";
        FILE* fp = popen(cmd.c_str(), "r");
        if (!fp) continue;
        size_t n_added = 0;
        while (std::fgets(line.data(), static_cast<int>(line.size()), fp)) {
            // SAM col 10 (0-based 9) is SEQ
            char* p = line.data();
            for (int col = 0; col < 9 && p; ++col) {
                p = std::strchr(p, '\t');
                if (p) ++p;
            }
            if (!p) continue;
            char* e = std::strchr(p, '\t');
            size_t slen = e ? static_cast<size_t>(e - p) : std::strlen(p);
            if (slen < 40 || slen > MAX_READ_LEN) continue;
            pack.read_locus_id.push_back(static_cast<uint32_t>(li));
            pack.read_len.push_back(static_cast<uint16_t>(slen));
            size_t off = pack.read_seq.size();
            pack.read_seq.resize(off + MAX_READ_LEN, 4u);
            for (size_t k = 0; k < slen; ++k) pack.read_seq[off + k] = base_to_2bit(p[k]);
            ++n_added;
            if (n_added >= 512) break; // cap ultra-deep repeat pileups cleanly
        }
        pclose(fp);
        loci[li].local_depth = std::max(10.0f, static_cast<float>(n_added) * 150.0f / static_cast<float>(qend - qbeg));
    }
    pack.locus_read_off[loci.size()] = static_cast<uint32_t>(pack.read_len.size());
    std::printf("[str-io] Extracted %zu BAM reads across %zu STR loci in %.1f ms\n",
                pack.read_len.size(), loci.size(), t.ms());
    return pack;
}

StrReadPack simulate_str_cohort(std::vector<StrLocus>& loci,
                                std::vector<TruthGenotype>& truth_out,
                                int n_loci,
                                double depth,
                                int read_len,
                                double stutter_rate,
                                double err_rate,
                                uint64_t seed) {
    Timer t;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // If loci already populated (e.g., clinical catalog), keep them; else synthesize n_loci diverse STRs!
    static const char* MOTIFS[10] = {"CAG", "CGG", "CTG", "GAA", "GGCCCC", "ATTCT", "TG", "AT", "AGAT", "AAAG"};
    if (loci.empty()) {
        loci.resize(static_cast<size_t>(n_loci));
        for (int i = 0; i < n_loci; ++i) {
            auto& L = loci[static_cast<size_t>(i)];
            L.id = "STR_" + std::to_string(i);
            L.chrom = std::to_string((i % 22) + 1);
            L.start0 = static_cast<uint32_t>(100000 + i * 1000);
            L.motif_str = MOTIFS[i % 10];
            L.motif_len = static_cast<uint8_t>(L.motif_str.size());
            for (size_t k = 0; k < L.motif_str.size(); ++k) L.motif[k] = base_to_2bit(L.motif_str[k]);
            L.end0 = L.start0 + 15u * L.motif_len;
            L.ref_copies = 15;
            L.local_depth = static_cast<float>(depth);
            for (int k = 0; k < FLANK_LEN; ++k) {
                L.left_flank[k] = static_cast<uint8_t>(rng() & 3u);
                L.right_flank[k] = static_cast<uint8_t>(rng() & 3u);
            }
        }
    } else {
        for (auto& L : loci) {
            L.local_depth = static_cast<float>(depth);
            // If flanks weren't loaded from FASTA, generate deterministic unique flanks
            if (L.left_flank[0] >= 4u) {
                for (int k = 0; k < FLANK_LEN; ++k) {
                    L.left_flank[k] = static_cast<uint8_t>(rng() & 3u);
                    L.right_flank[k] = static_cast<uint8_t>(rng() & 3u);
                }
            }
        }
    }

    const size_t NL = loci.size();
    truth_out.resize(NL);
    StrReadPack pack;
    pack.locus_read_off.resize(NL + 1, 0u);
    pack.read_locus_id.reserve(NL * static_cast<size_t>(depth * 2.2));
    pack.read_len.reserve(NL * static_cast<size_t>(depth * 2.2));
    pack.read_seq.reserve(NL * static_cast<size_t>(depth * 2.2) * MAX_READ_LEN);

    const int PAD = 180; // flanking template padding for uniform read sampling
    std::vector<uint8_t> hap_seq;
    hap_seq.reserve(2048);

    for (size_t li = 0; li < NL; ++li) {
        pack.locus_read_off[li] = static_cast<uint32_t>(pack.read_len.size());
        const auto& L = loci[li];
        int u = L.motif_len;

        // Mix of homozygous normal, heterozygous normal, AND 10% pathogenic long expansions (>150 bp!)
        int c1 = 6 + static_cast<int>(rng() % 18);
        int c2 = c1;
        double rtype = u01(rng);
        if (rtype < 0.55) {
            c2 = c1 + 2 + static_cast<int>(rng() % 14);
        } else if (rtype < 0.68 && u >= 3) {
            // Pathogenic repeat expansion longer than 150 bp read length (60..115 copies -> tests IRR model!)
            int min_exp = std::max(55, (read_len + 45) / u);
            int max_exp = std::min(MAX_ALLELE_CN - 10, min_exp + 45);
            c2 = min_exp + static_cast<int>(rng() % static_cast<uint64_t>(std::max(1, max_exp - min_exp + 1)));
        }
        if (c1 > c2) std::swap(c1, c2);
        truth_out[li] = {c1, c2};

        // Simulate reads uniformly from both haplotypes across [PAD - FLANK_LEN .. repeat .. +FLANK_LEN]
        int c_pair[2] = {c1, c2};
        for (int h = 0; h < 2; ++h) {
            int true_c = c_pair[h];
            // Expected reads overlapping the repeat tract on this haplotype (0.5 * depth per haplotype)
            int tract_bp = true_c * u;
            double lam = (0.5 * depth) * static_cast<double>(tract_bp + read_len) / static_cast<double>(read_len);
            std::poisson_distribution<int> pois(lam);
            int nr = pois(rng);

            for (int ri = 0; ri < nr; ++ri) {
                // PCR stutter on observed molecule copy count
                int obs_c = true_c;
                if (u01(rng) < stutter_rate) {
                    int step = 1;
                    while (u01(rng) < 0.35 && step < 4) ++step;
                    obs_c += (u01(rng) < 0.5) ? step : -step;
                    if (obs_c < 0) obs_c = 0;
                }
                int obs_bp = obs_c * u;
                int tot_len = PAD + obs_bp + PAD;
                hap_seq.resize(static_cast<size_t>(tot_len));
                // Fill outer padding + exact left/right flanks + repeat tract
                for (int k = 0; k < PAD - FLANK_LEN; ++k) hap_seq[k] = static_cast<uint8_t>((li + k) & 3u);
                std::memcpy(hap_seq.data() + (PAD - FLANK_LEN), L.left_flank, FLANK_LEN);
                for (int k = 0; k < obs_bp; ++k) hap_seq[PAD + k] = L.motif[k % u];
                std::memcpy(hap_seq.data() + PAD + obs_bp, L.right_flank, FLANK_LEN);
                for (int k = PAD + obs_bp + FLANK_LEN; k < tot_len; ++k) hap_seq[k] = static_cast<uint8_t>((li + k) & 3u);

                // Sample read start uniformly overlapping [PAD - read_len + 16 .. PAD + obs_bp - 16]
                int s_lo = std::max(0, PAD - read_len + 16);
                int s_hi = std::min(tot_len - read_len, PAD + obs_bp - 16);
                if (s_hi < s_lo) s_hi = s_lo;
                int rstart = s_lo + static_cast<int>(rng() % static_cast<uint64_t>(s_hi - s_lo + 1));
                bool is_rc = (rng() & 1u) != 0u;

                pack.read_locus_id.push_back(static_cast<uint32_t>(li));
                pack.read_len.push_back(static_cast<uint16_t>(read_len));
                size_t off = pack.read_seq.size();
                pack.read_seq.resize(off + MAX_READ_LEN, 4u);
                for (int k = 0; k < read_len; ++k) {
                    uint8_t b = is_rc ? comp_base(hap_seq[rstart + read_len - 1 - k]) : hap_seq[rstart + k];
                    if (err_rate > 0.0 && u01(rng) < err_rate) {
                        b = static_cast<uint8_t>((b + 1u + (rng() % 3u)) & 3u);
                    }
                    pack.read_seq[off + k] = b;
                }
            }
        }
    }
    pack.locus_read_off[NL] = static_cast<uint32_t>(pack.read_len.size());
    std::printf("[str-io] Simulated %zu STR loci (%zu reads @ %.0fx depth, stutter=%.1f%%, err=%.2f%%) in %.1f ms\n",
                NL, pack.read_len.size(), depth, stutter_rate * 100.0, err_rate * 100.0, t.ms());
    return pack;
}

} // namespace strg
