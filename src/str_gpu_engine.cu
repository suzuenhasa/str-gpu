#include "str_gpu_engine.cuh"
#include "common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace strg {

namespace {

constexpr int ANCHOR_LEN = 14; // 14 bp flank anchor (allows <= 2 mismatches -> 85.7% identity!)
constexpr int MAX_ANCHOR_MIS = 2;

struct GpuLocus {
    uint8_t motif_len;
    uint8_t motif[MAX_MOTIF_BP];
    uint8_t left_flank[FLANK_LEN];
    uint8_t right_flank[FLANK_LEN];
    float local_depth;
};

struct ReadEvidence {
    uint8_t cls;       // 0=none, 1=spanning, 2=flanking, 3=IRR
    uint16_t obs_cn;   // exact copy count (span) or lower bound (flank/IRR)
    uint8_t rlen;      // read length
};

__host__ __device__ __forceinline__ uint8_t rc_b(uint8_t b) {
    return (b < 4u) ? static_cast<uint8_t>(3u - b) : 4u;
}

// Exact shared host+device repeat-aware sequence-graph read classifier (both strands!)
__host__ __device__ static ReadEvidence classify_read_impl(const uint8_t* seq,
                                                           int rlen,
                                                           const GpuLocus& L) {
    ReadEvidence best{0u, 0u, static_cast<uint8_t>(rlen)};
    int u = L.motif_len;
    if (u <= 0 || u > MAX_MOTIF_BP || rlen < 40) return best;

    int best_rank = 0; // priority: span (3) > flank (2) > IRR (1)
    int best_score = -100000;

    for (int ori = 0; ori < 2; ++ori) {
        auto base_at = [&](int idx) -> uint8_t {
            return ori ? rc_b(seq[rlen - 1 - idx]) : seq[idx];
        };

        // 1. Find best Left-Flank anchor (last ANCHOR_LEN bases of left_flank -> immediately before repeat!)
        int l_end = -1, l_mis = MAX_ANCHOR_MIS + 1;
        for (int p = 0; p + ANCHOR_LEN <= rlen; ++p) {
            int mis = 0;
            for (int k = 0; k < ANCHOR_LEN; ++k) {
                uint8_t fb = L.left_flank[FLANK_LEN - ANCHOR_LEN + k];
                if (fb >= 4u || base_at(p + k) != fb) {
                    if (++mis > MAX_ANCHOR_MIS) break;
                }
            }
            if (mis < l_mis) { l_mis = mis; l_end = p + ANCHOR_LEN; }
        }

        // 2. Find best Right-Flank anchor (first ANCHOR_LEN bases of right_flank -> immediately after repeat!)
        int r_beg = -1, r_mis = MAX_ANCHOR_MIS + 1;
        for (int p = 0; p + ANCHOR_LEN <= rlen; ++p) {
            int mis = 0;
            for (int k = 0; k < ANCHOR_LEN; ++k) {
                uint8_t fb = L.right_flank[k];
                if (fb >= 4u || base_at(p + k) != fb) {
                    if (++mis > MAX_ANCHOR_MIS) break;
                }
            }
            if (mis < r_mis) { r_mis = mis; r_beg = p; }
        }

        // Case 1: SPANNING READ (both flanks anchored cleanly!)
        if (l_end >= 0 && r_beg >= 0 && r_beg >= l_end) {
            int rep_bp = r_beg - l_end;
            int mat = 0;
            for (int k = 0; k < rep_bp; ++k) {
                if (base_at(l_end + k) == L.motif[k % u]) ++mat;
            }
            if (rep_bp == 0 || mat * 100 >= rep_bp * 80) {
                int cn = (rep_bp + u / 2) / u;
                if (cn > MAX_ALLELE_CN) cn = MAX_ALLELE_CN;
                int sc = 1000 - (l_mis + r_mis) * 20 + mat;
                if (3 > best_rank || (3 == best_rank && sc > best_score)) {
                    best_rank = 3; best_score = sc;
                    best.cls = 1u;
                    best.obs_cn = static_cast<uint16_t>(cn);
                }
            }
        }

        // Case 2: FLANKING READ (one flank anchored, walk motif unit-by-unit without swallowing partial opposite flank!)
        if (l_end >= 0 && r_beg < 0 && l_end < rlen - u) {
            int pos = l_end;
            int consec_mis = 0;
            int last_good = l_end;
            int tot_mat = 0, tot_bp = 0;
            while (pos < rlen) {
                if (base_at(pos) == L.motif[(pos - l_end) % u]) {
                    ++tot_mat;
                    consec_mis = 0;
                    last_good = pos + 1;
                } else {
                    if (++consec_mis >= 2) break;
                }
                ++tot_bp;
                ++pos;
            }
            int rep_bp = last_good - l_end;
            // If repeat ended cleanly BEFORE read edge and >= 5 bp of right_flank matches, it's a SPANNING read!
            int tail_bp = rlen - last_good;
            if (tail_bp >= 5 && tail_bp < ANCHOR_LEN) {
                int rmat = 0;
                for (int k = 0; k < tail_bp; ++k) {
                    if (base_at(last_good + k) == L.right_flank[k]) ++rmat;
                }
                if (rmat >= tail_bp - 1 && (rep_bp == 0 || tot_mat * 100 >= rep_bp * 85)) {
                    int cn = (rep_bp + u / 2) / u;
                    if (cn > MAX_ALLELE_CN) cn = MAX_ALLELE_CN;
                    int sc = 900 - l_mis * 20 + tot_mat;
                    if (3 > best_rank || (3 == best_rank && sc > best_score)) {
                        best_rank = 3; best_score = sc;
                        best.cls = 1u;
                        best.obs_cn = static_cast<uint16_t>(cn);
                    }
                }
            }
            // True flanking read: repeat extends all the way to read edge (tail_bp <= 2)!
            if (best_rank < 3 && tail_bp <= 2 && rep_bp >= u && tot_mat * 100 >= rep_bp * 85) {
                int cn = rep_bp / u;
                int sc = 500 - l_mis * 20 + tot_mat;
                if (2 > best_rank || (2 == best_rank && sc > best_score)) {
                    best_rank = 2; best_score = sc;
                    best.cls = 2u;
                    best.obs_cn = static_cast<uint16_t>(cn);
                }
            }
        }
        if (r_beg >= 0 && l_end < 0 && r_beg > u) {
            int pos = r_beg - 1;
            int consec_mis = 0;
            int first_good = r_beg;
            int tot_mat = 0;
            while (pos >= 0) {
                int dist = r_beg - pos;
                int mpos = (u - (dist % u)) % u;
                if (base_at(pos) == L.motif[mpos]) {
                    ++tot_mat;
                    consec_mis = 0;
                    first_good = pos;
                } else {
                    if (++consec_mis >= 2) break;
                }
                --pos;
            }
            int rep_bp = r_beg - first_good;
            int head_bp = first_good;
            if (head_bp >= 5 && head_bp < ANCHOR_LEN) {
                int lmat = 0;
                for (int k = 0; k < head_bp; ++k) {
                    if (base_at(k) == L.left_flank[FLANK_LEN - head_bp + k]) ++lmat;
                }
                if (lmat >= head_bp - 1 && (rep_bp == 0 || tot_mat * 100 >= rep_bp * 85)) {
                    int cn = (rep_bp + u / 2) / u;
                    if (cn > MAX_ALLELE_CN) cn = MAX_ALLELE_CN;
                    int sc = 900 - r_mis * 20 + tot_mat;
                    if (3 > best_rank || (3 == best_rank && sc > best_score)) {
                        best_rank = 3; best_score = sc;
                        best.cls = 1u;
                        best.obs_cn = static_cast<uint16_t>(cn);
                    }
                }
            }
            if (best_rank < 3 && head_bp <= 2 && rep_bp >= u && tot_mat * 100 >= rep_bp * 85) {
                int cn = rep_bp / u;
                int sc = 500 - r_mis * 20 + tot_mat;
                if (2 > best_rank || (2 == best_rank && sc > best_score)) {
                    best_rank = 2; best_score = sc;
                    best.cls = 2u;
                    best.obs_cn = static_cast<uint16_t>(cn);
                }
            }
        }

        // Case 3: IN-REPEAT READ (IRR) — entire read is repeat motif (tests all u phases!)
        if (best_rank < 2 && l_end < 0 && r_beg < 0) {
            int best_irr_mat = 0;
            for (int ph = 0; ph < u; ++ph) {
                int mat = 0;
                for (int k = 0; k < rlen; ++k) {
                    if (base_at(k) == L.motif[(k + ph) % u]) ++mat;
                }
                if (mat > best_irr_mat) best_irr_mat = mat;
            }
            if (best_irr_mat * 100 >= rlen * 88) {
                int sc = best_irr_mat;
                if (1 > best_rank || (1 == best_rank && sc > best_score)) {
                    best_rank = 1; best_score = sc;
                    best.cls = 3u;
                    best.obs_cn = static_cast<uint16_t>(rlen / u);
                }
            }
        }
    }
    return best;
}

// ============================================================================
// KERNEL 1: Parallel Repeat-Graph Read Classifier (1 thread per read!)
// ============================================================================
__global__ void gpu_str_read_align_kernel(const GpuLocus* __restrict__ d_loci,
                                          const uint32_t* __restrict__ d_read_locus,
                                          const uint16_t* __restrict__ d_read_len,
                                          const uint8_t* __restrict__ d_read_seq,
                                          ReadEvidence* __restrict__ d_ev,
                                          int n_reads) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_reads) return;
    uint32_t li = d_read_locus[r];
    d_ev[r] = classify_read_impl(d_read_seq + static_cast<size_t>(r) * MAX_READ_LEN,
                                 static_cast<int>(d_read_len[r]),
                                 d_loci[li]);
}

// Exact shared host+device diploid log-likelihood evaluator for genotype (c1, c2)!
__host__ __device__ static float eval_diploid_ll(int c1,
                                                 int c2,
                                                 int u,
                                                 float depth,
                                                 float rlen_f,
                                                 const uint16_t* span_cnt,  // histogram [MAX_ALLELE_CN + 1]
                                                 int n_span,
                                                 const uint16_t* flank_cnt, // histogram [MAX_ALLELE_CN + 1]
                                                 int n_flank,
                                                 int n_irr) {
    const float rho = 0.05f;
    const float ps = 0.35f;
    const float anchor_bp = 2.0f * static_cast<float>(ANCHOR_LEN);

    // Visibility weights per allele c: how many bp of read-start positions yield span / flank / IRR!
    auto span_vis = [&](int c) -> float {
        float v = rlen_f - anchor_bp - static_cast<float>(c * u);
        return (v > 0.0f) ? v : 0.0f;
    };
    auto irr_vis = [&](int c) -> float {
        float v = static_cast<float>(c * u) - rlen_f + 20.0f;
        return (v > 0.0f) ? v : 0.0f;
    };
    auto flank_vis = [&](int c) -> float {
        float bp = static_cast<float>(c * u);
        float mx = rlen_f - static_cast<float>(ANCHOR_LEN);
        return (bp < mx) ? (2.0f * bp) : (2.0f * mx);
    };

    float sv1 = span_vis(c1), sv2 = span_vis(c2);
    float sv_sum = sv1 + sv2;
    float w1_s = (sv_sum > 1e-3f) ? (sv1 / sv_sum) : 0.5f;
    float w2_s = 1.0f - w1_s;

    float fv1 = flank_vis(c1) + 1.0f, fv2 = flank_vis(c2) + 1.0f;
    float w1_f = fv1 / (fv1 + fv2);
    float w2_f = 1.0f - w1_f;

    float ll = 0.0f;

    // 1. Spanning-read stutter likelihood (only iterates over non-zero histogram bins -> super fast!)
    if (n_span > 0) {
        auto p_stut = [&](int obs, int tru, float vis) -> float {
            if (vis <= 0.0f) return 1e-6f;
            int d = (obs > tru) ? (obs - tru) : (tru - obs);
            if (d == 0) return (1.0f - rho);
            return 0.5f * rho * (1.0f - ps) * powf(ps, static_cast<float>(d - 1));
        };
        for (int k = 0; k <= MAX_ALLELE_CN; ++k) {
            uint16_t cnt = span_cnt[k];
            if (cnt == 0u) continue;
            float p = w1_s * p_stut(k, c1, sv1) + w2_s * p_stut(k, c2, sv2);
            ll += static_cast<float>(cnt) * logf(fmaxf(1e-7f, p));
        }
    }

    // 2. Spanning-read count Poisson term (crucial for distinguishing hom(c1,c1) vs het(c1, expanded)!)
    float lam_span = (0.5f * depth / rlen_f) * sv_sum + 0.05f;
    ll += static_cast<float>(n_span) * logf(lam_span) - lam_span;

    // 3. Flanking-read survival likelihood (with PCR stutter tail for obs > tru!)
    if (n_flank > 0) {
        auto p_flk = [&](int obs, int tru) -> float {
            float max_k = fminf(static_cast<float>(tru), rlen_f / static_cast<float>(u));
            float base_p = 1.0f / fmaxf(1.0f, max_k + 1.0f);
            if (obs <= tru) return (1.0f - 0.5f * rho) * base_p;
            int d = obs - tru;
            return 0.5f * rho * (1.0f - ps) * powf(ps, static_cast<float>(d - 1)) * base_p;
        };
        for (int k = 0; k <= MAX_ALLELE_CN; ++k) {
            uint16_t cnt = flank_cnt[k];
            if (cnt == 0u) continue;
            float p = w1_f * p_flk(k, c1) + w2_f * p_flk(k, c2);
            ll += static_cast<float>(cnt) * logf(fmaxf(1e-7f, p));
        }
    }

    // 4. In-Repeat Read (IRR) Poisson depth term (accurately estimates >150 bp pathogenic expansions!)
    float lam_irr = (0.5f * depth / rlen_f) * (irr_vis(c1) + irr_vis(c2)) + 0.01f;
    ll += static_cast<float>(n_irr) * logf(lam_irr) - lam_irr;

    // Mild uniform/parsimony prior tie-breaker so unobserved huge alleles don't win when n_irr==0
    ll -= 0.002f * static_cast<float>(c1 + c2);
    return ll;
}

// ============================================================================
// KERNEL 2: Parallel 2D Diploid STR MLE & 95% CI Kernel (1 CTA = 256 threads / locus!)
// Evaluates ALL 12,880 ordered diploid genotypes (0 <= c1 <= c2 <= 160) per locus!
// ============================================================================
constexpr int MLE_THREADS = 256;

__global__ void gpu_str_diploid_mle_kernel(const GpuLocus* __restrict__ d_loci,
                                           const uint32_t* __restrict__ d_locus_off,
                                           const ReadEvidence* __restrict__ d_ev,
                                           StrGenotypeCall* __restrict__ d_calls,
                                           int n_loci) {
    __shared__ uint16_t s_span[MAX_ALLELE_CN + 1];
    __shared__ uint16_t s_flank[MAX_ALLELE_CN + 1];
    __shared__ int s_n_span, s_n_flank, s_n_irr;
    __shared__ float s_rlen_sum;
    __shared__ float s_best_ll[MLE_THREADS];
    __shared__ float s_sec_ll[MLE_THREADS];
    __shared__ int32_t s_best_pair[MLE_THREADS];
    __shared__ int32_t s_c1_lo, s_c1_hi, s_c2_lo, s_c2_hi;

    int li = blockIdx.x;
    if (li >= n_loci) return;
    int tid = threadIdx.x;

    // 1. Build compact shared-memory spanning/flanking histograms for this locus
    if (tid <= MAX_ALLELE_CN) { s_span[tid] = 0u; s_flank[tid] = 0u; }
    if (tid == 0) { s_n_span = 0; s_n_flank = 0; s_n_irr = 0; s_rlen_sum = 0.0f; }
    __syncthreads();

    uint32_t rbeg = d_locus_off[li];
    uint32_t rend = d_locus_off[li + 1];
    int n_tot = static_cast<int>(rend - rbeg);

    for (uint32_t r = rbeg + tid; r < rend; r += MLE_THREADS) {
        ReadEvidence ev = d_ev[r];
        atomicAdd(&s_rlen_sum, static_cast<float>(ev.rlen));
        if (ev.cls == 1u) atomicAdd(&s_n_span, 1);
        else if (ev.cls == 2u) atomicAdd(&s_n_flank, 1);
        else if (ev.cls == 3u) atomicAdd(&s_n_irr, 1);
    }
    __syncthreads();

    // Populate exact histograms cleanly in thread 0 (typically only ~30-80 reads per locus -> <0.002 ms!)
    if (tid == 0) {
        for (uint32_t r = rbeg; r < rend; ++r) {
            ReadEvidence ev = d_ev[r];
            int cn = (ev.obs_cn <= MAX_ALLELE_CN) ? static_cast<int>(ev.obs_cn) : MAX_ALLELE_CN;
            if (ev.cls == 1u) s_span[cn]++;
            else if (ev.cls == 2u) s_flank[cn]++;
        }
    }
    __syncthreads();

    int u = d_loci[li].motif_len;
    float depth = d_loci[li].local_depth;
    float rlen_f = (n_tot > 0) ? (s_rlen_sum / static_cast<float>(n_tot)) : 150.0f;
    int ns = s_n_span, nf = s_n_flank, ni = s_n_irr;

    // 2. Evaluate all N_PAIRS = (C+1)*(C+2)/2 = 12,880 diploid genotypes in parallel across 256 threads!
    const int C1 = MAX_ALLELE_CN + 1;
    const int N_PAIRS = (C1 * (C1 + 1)) / 2;

    float my_best = -1e30f;
    float my_sec  = -1e30f;
    int32_t my_pair = 0;

    for (int pid = tid; pid < N_PAIRS; pid += MLE_THREADS) {
        // Exact triangular index -> (c1, c2) with 0 <= c1 <= c2 <= MAX_ALLELE_CN
        // c2 = floor((sqrt(8*pid + 1) - 1) / 2), c1 = pid - c2*(c2+1)/2
        int c2 = static_cast<int>(floorf(0.5f * (sqrtf(8.0f * static_cast<float>(pid) + 1.0f) - 1.0f)));
        while (((c2 + 1) * (c2 + 2)) / 2 <= pid) ++c2;
        while ((c2 * (c2 + 1)) / 2 > pid) --c2;
        int c1 = pid - (c2 * (c2 + 1)) / 2;

        float ll = eval_diploid_ll(c1, c2, u, depth, rlen_f, s_span, ns, s_flank, nf, ni);
        if (ll > my_best) {
            my_sec = my_best;
            my_best = ll;
            my_pair = (c1 << 16) | c2;
        } else if (ll > my_sec) {
            my_sec = ll;
        }
    }

    s_best_ll[tid] = my_best;
    s_sec_ll[tid]  = my_sec;
    s_best_pair[tid] = my_pair;
    __syncthreads();

    // Parallel CTA reduction for best & second-best diploid genotype
    for (int stride = MLE_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float bA = s_best_ll[tid], sA = s_sec_ll[tid];
            float bB = s_best_ll[tid + stride], sB = s_sec_ll[tid + stride];
            int32_t pB = s_best_pair[tid + stride];
            if (bB > bA) {
                s_best_ll[tid] = bB;
                s_best_pair[tid] = pB;
                s_sec_ll[tid] = fmaxf(bA, sB);
            } else {
                s_sec_ll[tid] = fmaxf(sA, bB);
            }
        }
        __syncthreads();
    }

    float g_max_ll = s_best_ll[0];
    int32_t g_pair = s_best_pair[0];
    int best_c1 = (g_pair >> 16) & 0xFFFF;
    int best_c2 = g_pair & 0xFFFF;

    // 3. Parallel 95% profile-likelihood CI (chi2_1 95% cutoff: ll >= max_ll - 1.92)
    if (tid == 0) {
        s_c1_lo = best_c1; s_c1_hi = best_c1;
        s_c2_lo = best_c2; s_c2_hi = best_c2;
    }
    __syncthreads();

    float ci_thresh = g_max_ll - 1.92f;
    if (tid <= MAX_ALLELE_CN) {
        int c = tid;
        // Profile c1 holding c2 = best_c2
        int lo1 = (c <= best_c2) ? c : best_c2;
        int hi1 = (c <= best_c2) ? best_c2 : c;
        if (eval_diploid_ll(lo1, hi1, u, depth, rlen_f, s_span, ns, s_flank, nf, ni) >= ci_thresh) {
            atomicMin(&s_c1_lo, lo1);
            atomicMax(&s_c1_hi, lo1);
        }
        // Profile c2 holding c1 = best_c1
        int lo2 = (best_c1 <= c) ? best_c1 : c;
        int hi2 = (best_c1 <= c) ? c : best_c1;
        if (eval_diploid_ll(lo2, hi2, u, depth, rlen_f, s_span, ns, s_flank, nf, ni) >= ci_thresh) {
            atomicMin(&s_c2_lo, hi2);
            atomicMax(&s_c2_hi, hi2);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float gq = fminf(99.0f, fmaxf(0.0f, 4.3429448f * (g_max_ll - s_sec_ll[0])));
        StrGenotypeCall out{};
        out.c1 = best_c1;
        out.c2 = best_c2;
        out.c1_lo = s_c1_lo;
        out.c1_hi = s_c1_hi;
        out.c2_lo = s_c2_lo;
        out.c2_hi = s_c2_hi;
        out.gq = gq;
        out.max_ll = g_max_ll;
        out.n_span = static_cast<uint16_t>(ns);
        out.n_flank = static_cast<uint16_t>(nf);
        out.n_irr = static_cast<uint16_t>(ni);
        out.n_total = static_cast<uint16_t>(n_tot);
        d_calls[li] = out;
    }
}

} // namespace

StrBenchStats gpu_genotype_strs(const std::vector<StrLocus>& loci,
                                const StrReadPack& reads,
                                std::vector<StrGenotypeCall>& calls_out) {
    Timer t_all;
    const size_t NL = loci.size();
    const size_t NR = reads.read_len.size();
    const uint64_t pairs_per_loc = static_cast<uint64_t>(MAX_ALLELE_CN + 1) * (MAX_ALLELE_CN + 2) / 2;

    StrBenchStats st;
    st.n_loci = NL;
    st.n_reads = NR;
    st.total_diploid_evals = static_cast<uint64_t>(NL) * pairs_per_loc;
    calls_out.resize(NL);
    if (NL == 0) { st.ms_total = t_all.ms(); return st; }

    std::vector<GpuLocus> h_loci(NL);
    for (size_t i = 0; i < NL; ++i) {
        h_loci[i].motif_len = loci[i].motif_len;
        std::memcpy(h_loci[i].motif, loci[i].motif, MAX_MOTIF_BP);
        std::memcpy(h_loci[i].left_flank, loci[i].left_flank, FLANK_LEN);
        std::memcpy(h_loci[i].right_flank, loci[i].right_flank, FLANK_LEN);
        h_loci[i].local_depth = loci[i].local_depth;
    }

    GpuLocus* d_loci = nullptr;
    uint32_t *d_loff = nullptr, *d_rloc = nullptr;
    uint16_t* d_rlen = nullptr;
    uint8_t* d_rseq = nullptr;
    ReadEvidence* d_ev = nullptr;
    StrGenotypeCall* d_calls = nullptr;

    CUDA_CHECK(cudaMalloc(&d_loci, NL * sizeof(GpuLocus)));
    CUDA_CHECK(cudaMalloc(&d_loff, (NL + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_calls, NL * sizeof(StrGenotypeCall)));
    if (NR > 0) {
        CUDA_CHECK(cudaMalloc(&d_rloc, NR * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_rlen, NR * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_rseq, NR * MAX_READ_LEN));
        CUDA_CHECK(cudaMalloc(&d_ev, NR * sizeof(ReadEvidence)));
    }

    Timer t_h;
    CUDA_CHECK(cudaMemcpy(d_loci, h_loci.data(), NL * sizeof(GpuLocus), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_loff, reads.locus_read_off.data(), (NL + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (NR > 0) {
        CUDA_CHECK(cudaMemcpy(d_rloc, reads.read_locus_id.data(), NR * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rlen, reads.read_len.data(), NR * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rseq, reads.read_seq.data(), NR * MAX_READ_LEN, cudaMemcpyHostToDevice));
    }
    st.ms_h2d = t_h.ms();

    if (NR > 0) {
        Timer t_a;
        int g1 = static_cast<int>((NR + 255) / 256);
        gpu_str_read_align_kernel<<<g1, 256>>>(d_loci, d_rloc, d_rlen, d_rseq, d_ev, static_cast<int>(NR));
        CUDA_CHECK(cudaDeviceSynchronize());
        st.ms_gpu_align = t_a.ms();
    }

    Timer t_m;
    gpu_str_diploid_mle_kernel<<<static_cast<int>(NL), MLE_THREADS>>>(
        d_loci, d_loff, d_ev, d_calls, static_cast<int>(NL));
    CUDA_CHECK(cudaDeviceSynchronize());
    st.ms_gpu_mle = t_m.ms();

    Timer t_d;
    CUDA_CHECK(cudaMemcpy(calls_out.data(), d_calls, NL * sizeof(StrGenotypeCall), cudaMemcpyDeviceToHost));
    st.ms_d2h = t_d.ms();

    cudaFree(d_loci); cudaFree(d_loff); cudaFree(d_calls);
    if (NR > 0) { cudaFree(d_rloc); cudaFree(d_rlen); cudaFree(d_rseq); cudaFree(d_ev); }

    st.ms_total = t_all.ms();
    return st;
}

StrBenchStats cpu_genotype_strs(const std::vector<StrLocus>& loci,
                                const StrReadPack& reads,
                                std::vector<StrGenotypeCall>& calls_out,
                                int n_threads) {
    Timer t_all;
    const size_t NL = loci.size();
    const size_t NR = reads.read_len.size();
    const uint64_t pairs_per_loc = static_cast<uint64_t>(MAX_ALLELE_CN + 1) * (MAX_ALLELE_CN + 2) / 2;

    StrBenchStats st;
    st.n_loci = NL;
    st.n_reads = NR;
    st.total_diploid_evals = static_cast<uint64_t>(NL) * pairs_per_loc;
    calls_out.resize(NL);
    if (NL == 0) { st.ms_total = t_all.ms(); return st; }

    std::vector<GpuLocus> h_loci(NL);
    for (size_t i = 0; i < NL; ++i) {
        h_loci[i].motif_len = loci[i].motif_len;
        std::memcpy(h_loci[i].motif, loci[i].motif, MAX_MOTIF_BP);
        std::memcpy(h_loci[i].left_flank, loci[i].left_flank, FLANK_LEN);
        std::memcpy(h_loci[i].right_flank, loci[i].right_flank, FLANK_LEN);
        h_loci[i].local_depth = loci[i].local_depth;
    }

    int nt = std::max(1, n_threads);
    auto worker = [&](int tid) {
        size_t beg = (NL * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
        size_t end = (NL * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
        uint16_t sp_h[MAX_ALLELE_CN + 1], fl_h[MAX_ALLELE_CN + 1];

        for (size_t li = beg; li < end; ++li) {
            std::memset(sp_h, 0, sizeof(sp_h));
            std::memset(fl_h, 0, sizeof(fl_h));
            int ns = 0, nf = 0, ni = 0;
            float rsum = 0.0f;
            uint32_t rb = reads.locus_read_off[li], re = reads.locus_read_off[li + 1];
            int n_tot = static_cast<int>(re - rb);
            for (uint32_t r = rb; r < re; ++r) {
                ReadEvidence ev = classify_read_impl(
                    reads.read_seq.data() + static_cast<size_t>(r) * MAX_READ_LEN,
                    static_cast<int>(reads.read_len[r]), h_loci[li]);
                rsum += static_cast<float>(ev.rlen);
                int cn = std::min<int>(ev.obs_cn, MAX_ALLELE_CN);
                if (ev.cls == 1u) { sp_h[cn]++; ++ns; }
                else if (ev.cls == 2u) { fl_h[cn]++; ++nf; }
                else if (ev.cls == 3u) { ++ni; }
            }
            float rlen_f = (n_tot > 0) ? (rsum / static_cast<float>(n_tot)) : 150.0f;
            int u = h_loci[li].motif_len;
            float depth = h_loci[li].local_depth;

            float best_ll = -1e30f, sec_ll = -1e30f;
            int best_c1 = 0, best_c2 = 0;
            for (int c2 = 0; c2 <= MAX_ALLELE_CN; ++c2) {
                for (int c1 = 0; c1 <= c2; ++c1) {
                    float ll = eval_diploid_ll(c1, c2, u, depth, rlen_f, sp_h, ns, fl_h, nf, ni);
                    if (ll > best_ll) { sec_ll = best_ll; best_ll = ll; best_c1 = c1; best_c2 = c2; }
                    else if (ll > sec_ll) { sec_ll = ll; }
                }
            }
            StrGenotypeCall out{};
            out.c1 = best_c1; out.c2 = best_c2;
            out.c1_lo = best_c1; out.c1_hi = best_c1;
            out.c2_lo = best_c2; out.c2_hi = best_c2;
            out.gq = std::min(99.0f, std::max(0.0f, 4.3429448f * (best_ll - sec_ll)));
            out.max_ll = best_ll;
            out.n_span = static_cast<uint16_t>(ns);
            out.n_flank = static_cast<uint16_t>(nf);
            out.n_irr = static_cast<uint16_t>(ni);
            out.n_total = static_cast<uint16_t>(n_tot);
            calls_out[li] = out;
        }
    };

    if (nt == 1) worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    st.ms_total = t_all.ms();
    return st;
}

} // namespace strg
