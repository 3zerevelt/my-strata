// src/kernels/resident_plan_parity.cpp - the verify window's device-built expert plan (#783 PR-e: the parallel
// grouping and the prefix scan that replaced thread 0's serial pass) against a host replay of its contract:
// distinct experts in routing order, each with its entries ascending, `ptr[g]` = the expert's slot, counts / start /
// dst / tok / start2 in the host pool's layout.
//
// n = 1..80 entries (a window of up to kVerifyMaxT tokens x 10 experts), ids drawn from pools of 3..512 experts so
// duplicates run from "every entry the same expert" to "all distinct", with and without a slot table (`slot_off`).
// Both modes are run: with a `skip` word (ring when the plan was built, 0 when an expert was not resident - and
// then the plan is untouched) and without one (the all-resident graph: a non-resident expert gives an empty plan and
// sets *plan_err).
// Every word of the plan the host pool would read is compared with memcmp. GPU, synthetic, no model.
#include "strata/core/device_hits_plan.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
}  // namespace

int main() {
    const int K = 10, NE = 512;
    const long long capx = (long long) k::kVerifyMaxT * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    std::mt19937 rng(783);
    const long long blob = 1337;
    uint8_t* const cache_base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced

    int32_t *d_ids, *d_res, *d_plan;
    unsigned long long* d_off;
    uint32_t* d_skip;
    ck(cudaMalloc(&d_ids, 256 * 4), "ids");
    ck(cudaMalloc(&d_res, NE * 4), "res");
    ck(cudaMalloc(&d_off, 1024 * 8), "off");
    ck(cudaMalloc(&d_plan, plan_words * 4), "plan");
    ck(cudaMalloc(&d_skip, 4), "skip");
    uint32_t* d_err = nullptr;
    ck(cudaMalloc(&d_err, 4), "err");

    std::vector<int32_t> res(NE);
    for (int e = 0; e < NE; ++e) res[e] = (e * 37 + 11) % 1000;      // distinct slots, not the identity
    std::vector<unsigned long long> off(1024);
    for (int s = 0; s < 1024; ++s) off[s] = (unsigned long long) s * 4096 + (s % 7) * 64;
    ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "res");
    ck(cudaMemcpy(d_off, off.data(), 1024 * 8, cudaMemcpyHostToDevice), "off");

    int cases = 0, bad = 0;
    for (int n = 1; n <= 80; ++n) {
        for (int variant = 0; variant < 4; ++variant) {
            const int pool = variant == 0 ? 3 : (variant == 1 ? 12 : (variant == 2 ? 40 : 512));
#ifdef STRATA_Q4_OPT
            // resident_plan_warp_kernel's T==1 (n == k) fast path assumes a single token's top-k experts are strictly distinct.
            if (n == K && pool < K) continue;
#endif
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) ((rng() % pool) * (512 / pool));
#ifdef STRATA_Q4_OPT
            if (n == K) {
                for (int i = 0; i < n; ++i) {
                    while (std::find(ids.begin(), ids.begin() + i, ids[i]) != ids.begin() + i)
                        ids[i] = (int32_t) ((rng() % pool) * (512 / pool));
                }
            }
#endif
            const bool use_off = (n + variant) % 2 == 1;
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");

            // host replay
            std::vector<int32_t> counts = {0, n, 0}, start, dst(n), tok(n);
            std::vector<unsigned long long> ptr;
            std::vector<int> first_seen;     // group -> expert
            for (int i = 0; i < n; ++i) {
                int g = -1;
                for (size_t q = 0; q < first_seen.size(); ++q)
                    if (first_seen[q] == ids[i]) g = (int) q;
                if (g < 0) { first_seen.push_back(ids[i]); g = (int) first_seen.size() - 1; }
            }
            const int groups = (int) first_seen.size();
            counts[0] = groups;
            start.assign(groups + 1, 0);
            int pos = 0;
            for (int g = 0; g < groups; ++g) {
                start[g] = pos;
                ptr.push_back((unsigned long long) (uintptr_t) cache_base +
                              (use_off ? off[res[first_seen[g]]] : (unsigned long long) res[first_seen[g]] * (unsigned long long) blob));
                for (int i = 0; i < n; ++i)
                    if (ids[i] == first_seen[g]) { dst[pos] = i; tok[pos] = i / K; ++pos; }
            }
            start[groups] = n;

            for (int mode = 0; mode < 2; ++mode) {   // 0: general kernel with a skip word, 1: all resident
                ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
                ck(cudaMemset(d_skip, 0, 4), "skip0");
                ck(cudaMemset(d_err, 0, 4), "err0");
                k::resident_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx,
                                 mode == 0 ? d_skip : nullptr, 7u, nullptr, d_err);
                ck(cudaDeviceSynchronize(), "sync");
                std::vector<int32_t> plan(plan_words);
                ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "plan");
                uint32_t skip = 0;
                ck(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost), "skipr");
                bool ok = mode == 1 || skip == 7u;
                ok = ok && std::memcmp(plan.data(), counts.data(), 3 * 4) == 0;
                ok = ok && std::memcmp(plan.data() + 4, start.data(), (size_t) (groups + 1) * 4) == 0;
                const int32_t* pdst = plan.data() + 4 + capx + 1;
                ok = ok && std::memcmp(pdst, dst.data(), (size_t) n * 4) == 0;
                ok = ok && std::memcmp(pdst + capx, tok.data(), (size_t) n * 4) == 0;
                ok = ok && std::memcmp(plan.data() + ptr_off, ptr.data(), (size_t) groups * 8) == 0;
                ok = ok && plan[(size_t) (ptr_off + 4 * capx)] == n;
                ++cases;
                if (!ok) {
                    std::printf("    *** n=%d pool=%d %s %s: the plan differs from the host replay ***\n", n, pool,
                                use_off ? "slot_off" : "blob", mode ? "all_resident" : "general");
                    ++bad;
                }
            }
        }
    }

    // a routed expert that is not resident: the general kernel leaves the plan alone and zeroes *skip
    {
        std::vector<int32_t> res2 = res;
        res2[5] = -1;
        ck(cudaMemcpy(d_res, res2.data(), NE * 4, cudaMemcpyHostToDevice), "res2");
        const int32_t ids[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        ck(cudaMemcpy(d_ids, ids, sizeof ids, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
        const uint32_t seven = 7;
        ck(cudaMemcpy(d_skip, &seven, 4, cudaMemcpyHostToDevice), "skip7");
        k::resident_plan(d_ids, 10, K, d_res, NE, cache_base, nullptr, blob, d_plan, capx, d_skip, 7u, nullptr, d_err);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<int32_t> plan(plan_words);
        ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "plan");
        uint32_t skip = 99;
        ck(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost), "skipr");
        bool untouched = true;
        for (int32_t w : plan) untouched = untouched && (uint32_t) w == 0xABABABABu;
        ++cases;
        if (skip != 0 || !untouched) {
            std::printf("    *** a non-resident expert: skip=%u untouched=%d (want 0 / 1) ***\n", skip, (int) untouched);
            ++bad;
        }
    }

    // partial-VRAM resident_hits_plan against strata::core::build_device_hits_plan across 0%, 35%, 75%, 100% residency
    for (int pct : {0, 35, 75, 100}) {
        std::vector<int32_t> res_part(NE, -1);
        for (int e = 0; e < NE; ++e) {
            if (pct == 100 || (pct > 0 && (int) (rng() % 100) < pct)) res_part[e] = res[e];
        }
        ck(cudaMemcpy(d_res, res_part.data(), NE * 4, cudaMemcpyHostToDevice), "res_part");
        for (int n : {1, 10, 37, 80}) {
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) (rng() % 32) * 5;
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids_part");
            for (int use_off = 0; use_off < 2; ++use_off) {
                std::vector<int32_t> ref_plan(plan_words, 0);
                strata::core::build_device_hits_plan(ids.data(), n, K, res_part.data(), NE, (uintptr_t) cache_base,
                                                     use_off ? off.data() : nullptr, blob, ref_plan.data(), capx);
                ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill_hits");
                k::resident_hits_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx, nullptr);
                ck(cudaDeviceSynchronize(), "sync_hits");
                std::vector<int32_t> got(plan_words);
                ck(cudaMemcpy(got.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "got_hits");
                const int groups = ref_plan[0];
                const int entries = ref_plan[1];
                const int32_t* gdst = got.data() + 4 + capx + 1;
                const int32_t* rdst = ref_plan.data() + 4 + capx + 1;
                bool ok = std::memcmp(got.data(), ref_plan.data(), 3 * 4) == 0 &&
                          std::memcmp(got.data() + 4, ref_plan.data() + 4, (size_t) (groups + 1) * 4) == 0 &&
                          std::memcmp(gdst, rdst, (size_t) entries * 4) == 0 &&
                          std::memcmp(gdst + capx, rdst + capx, (size_t) entries * 4) == 0 &&
                          std::memcmp(got.data() + ptr_off, ref_plan.data() + ptr_off, (size_t) groups * 8) == 0 &&
                          got[(size_t) (ptr_off + 4 * capx)] == entries;
                ++cases;
                if (!ok) {
                    std::printf("    *** resident_hits_plan pct=%d n=%d use_off=%d differs ***\n", pct, n, use_off);
                    ++bad;
                }
            }
        }
    }

    // PR 7310: resident_plan(allow_partial = true) (the autonomous window's primary plan) and peer_plan (the second card's own plan) against
    // the host replay of "group only the resident routed experts, first occurrence first" (strata::core::build_device_hits_plan), across
    // 0%, 35%, 75%, 100% residency.  allow_partial still rings `skip` (the window never waits for a host plan); peer_plan writes the
    // compact arrays the peer's grouped kernel reads: dst = 0..entries-1, tok = entry / k, out_row = the entry's row in the host rows.
    {
        int32_t *d_pstart, *d_pcount, *d_pdst, *d_ptok, *d_prow;
        unsigned long long* d_pptr;
        ck(cudaMalloc(&d_pptr, (capx + 1) * 8), "pptr");
        ck(cudaMalloc(&d_pstart, (capx + 2) * 4), "pstart");
        ck(cudaMalloc(&d_pcount, 4 * 4), "pcount");
        ck(cudaMalloc(&d_pdst, (capx + 1) * 4), "pdst");
        ck(cudaMalloc(&d_ptok, (capx + 1) * 4), "ptok");
        ck(cudaMalloc(&d_prow, (capx + 1) * 4), "prow");
        for (int pct : {0, 35, 75, 100}) {
            std::vector<int32_t> res_part(NE, -1);
            for (int e = 0; e < NE; ++e)
                if (pct == 100 || (pct > 0 && (int) (rng() % 100) < pct)) res_part[e] = res[e];
            ck(cudaMemcpy(d_res, res_part.data(), NE * 4, cudaMemcpyHostToDevice), "res_ap");
            for (int n : {1, 10, 37, 80, (int) capx}) {
                if (n > capx) continue;
                std::vector<int32_t> ids(n);
                for (int i = 0; i < n; ++i) ids[i] = (int32_t) (rng() % (pct == 100 ? 512 : 48)) * (pct == 100 ? 1 : 5);
                ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids_ap");
                for (int use_off = 0; use_off < 2; ++use_off) {
                    std::vector<int32_t> ref_plan(plan_words, 0);
                    strata::core::build_device_hits_plan(ids.data(), n, K, res_part.data(), NE, (uintptr_t) cache_base,
                                                         use_off ? off.data() : nullptr, blob, ref_plan.data(), capx);
                    const int groups = ref_plan[0];
                    const int entries = ref_plan[1];
                    const int32_t* rdst = ref_plan.data() + 4 + capx + 1;
                    // allow_partial
                    ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill_ap");
                    ck(cudaMemset(d_skip, 0, 4), "skip_ap");
                    k::resident_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx, d_skip, 7u, nullptr,
                                     nullptr, true);
                    ck(cudaDeviceSynchronize(), "sync_ap");
                    std::vector<int32_t> got(plan_words);
                    ck(cudaMemcpy(got.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "got_ap");
                    uint32_t skip = 0;
                    ck(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost), "skip_ap_r");
                    const int32_t* gdst = got.data() + 4 + capx + 1;
                    bool ok = skip == 7u && std::memcmp(got.data(), ref_plan.data(), 3 * 4) == 0 &&
                              std::memcmp(got.data() + 4, ref_plan.data() + 4, (size_t) (groups + 1) * 4) == 0 &&
                              std::memcmp(gdst, rdst, (size_t) entries * 4) == 0 &&
                              std::memcmp(gdst + capx, rdst + capx, (size_t) entries * 4) == 0 &&
                              std::memcmp(got.data() + ptr_off, ref_plan.data() + ptr_off, (size_t) groups * 8) == 0 &&
                              got[(size_t) (ptr_off + 4 * capx)] == entries;
                    ++cases;
                    if (!ok) {
                        std::printf("    *** resident_plan allow_partial pct=%d n=%d use_off=%d skip=%u differs ***\n", pct, n, use_off, skip);
                        ++bad;
                    }
                    // peer_plan
                    ck(cudaMemset(d_pstart, 0xAB, (capx + 2) * 4), "fill_pp");
                    ck(cudaMemset(d_pdst, 0xAB, (capx + 1) * 4), "fill_pp2");
                    ck(cudaMemset(d_prow, 0xAB, (capx + 1) * 4), "fill_pp3");
                    k::peer_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_pptr, d_pstart, d_pcount, d_pdst, d_ptok,
                                 d_prow, nullptr);
                    ck(cudaDeviceSynchronize(), "sync_pp");
                    std::vector<int32_t> pstart(capx + 2), pcount(4), pdst(capx + 1), ptok(capx + 1), prow(capx + 1);
                    std::vector<unsigned long long> pptr(capx + 1);
                    ck(cudaMemcpy(pstart.data(), d_pstart, (capx + 2) * 4, cudaMemcpyDeviceToHost), "pstart_r");
                    ck(cudaMemcpy(pcount.data(), d_pcount, 16, cudaMemcpyDeviceToHost), "pcount_r");
                    ck(cudaMemcpy(pdst.data(), d_pdst, (capx + 1) * 4, cudaMemcpyDeviceToHost), "pdst_r");
                    ck(cudaMemcpy(ptok.data(), d_ptok, (capx + 1) * 4, cudaMemcpyDeviceToHost), "ptok_r");
                    ck(cudaMemcpy(prow.data(), d_prow, (capx + 1) * 4, cudaMemcpyDeviceToHost), "prow_r");
                    ck(cudaMemcpy(pptr.data(), d_pptr, (capx + 1) * 8, cudaMemcpyDeviceToHost), "pptr_r");
                    bool pok = pcount[0] == groups && pcount[1] == entries &&
                               std::memcmp(pstart.data(), ref_plan.data() + 4, (size_t) (groups + 1) * 4) == 0 &&
                               std::memcmp(ptok.data(), rdst + capx, (size_t) entries * 4) == 0 &&
                               std::memcmp(prow.data(), rdst, (size_t) entries * 4) == 0 &&
                               std::memcmp(pptr.data(), ref_plan.data() + ptr_off, (size_t) groups * 8) == 0;
                    for (int i = 0; i < entries; ++i) pok = pok && pdst[i] == i;
                    ++cases;
                    if (!pok) {
                        std::printf("    *** peer_plan pct=%d n=%d use_off=%d (groups %d entries %d, got %d / %d) differs ***\n", pct, n, use_off,
                                    groups, entries, pcount[0], pcount[1]);
                        ++bad;
                    }
                }
            }
        }
    }

#ifdef STRATA_Q4_OPT
    // Fused route_and_hits_plan_publish_256x8 parity (n_tok = 1..8, NE = 256, K = 8):
    // verifies top-8 ids/weights, partial-VRAM hit plan (memcmp vs build_device_hits_plan), m_ids,
    // conditional m_x copy (copied on miss, untouched sentinel on 100% hit), and posted m_seq == ring_val.
    {
        const int QK = 8, QNE = 256, QN = 2048;
        const long long qcapx = (long long) k::kVerifyMaxT * QK;
        const long long qptr_off = ((4 + (qcapx + 1) + 2 * qcapx) + 1) & ~1ll;
        const size_t qplan_words = (size_t) (qptr_off + 4 * qcapx + qcapx + 16);
        float *d_qlog = nullptr, *d_qw = nullptr, *d_qx = nullptr;
        int32_t *d_qids = nullptr, *d_qres = nullptr, *d_qplan = nullptr;
        float *h_mx = nullptr, *m_mx = nullptr;
        int32_t *h_mids = nullptr, *m_mids = nullptr;
        uint32_t *h_mseq = nullptr, *m_mseq = nullptr;
        ck(cudaMalloc(&d_qlog, 8 * QNE * sizeof(float)), "qlog");
        ck(cudaMalloc(&d_qw, 8 * QK * sizeof(float)), "qw");
        ck(cudaMalloc(&d_qx, 8 * QN * sizeof(float)), "qx");
        ck(cudaMalloc(&d_qids, 8 * QK * sizeof(int32_t)), "qids");
        ck(cudaMalloc(&d_qres, QNE * sizeof(int32_t)), "qres");
        ck(cudaMalloc(&d_qplan, qplan_words * sizeof(int32_t)), "qplan");
        ck(cudaHostAlloc((void**) &h_mx, 8 * QN * sizeof(float), cudaHostAllocMapped), "h_mx");
        ck(cudaHostGetDevicePointer((void**) &m_mx, h_mx, 0), "m_mx");
        ck(cudaHostAlloc((void**) &h_mids, 8 * QK * sizeof(int32_t), cudaHostAllocMapped), "h_mids");
        ck(cudaHostGetDevicePointer((void**) &m_mids, h_mids, 0), "m_mids");
        ck(cudaHostAlloc((void**) &h_mseq, 64, cudaHostAllocMapped), "h_mseq");
        ck(cudaHostGetDevicePointer((void**) &m_mseq, h_mseq, 0), "m_mseq");

        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        std::vector<float> h_qx(8 * QN);
        for (size_t i = 0; i < h_qx.size(); ++i) h_qx[i] = dist(rng);
        ck(cudaMemcpy(d_qx, h_qx.data(), h_qx.size() * sizeof(float), cudaMemcpyHostToDevice), "qx_cp");

        uint32_t ring = 1;
        for (int pct : {0, 35, 75, 100}) {
            std::vector<int32_t> qres(QNE, -1);
            for (int e = 0; e < QNE; ++e)
                if (pct == 100 || (pct > 0 && (int) (rng() % 100) < pct)) qres[e] = res[e];
            ck(cudaMemcpy(d_qres, qres.data(), QNE * sizeof(int32_t), cudaMemcpyHostToDevice), "qres_cp");
            for (int n_tok : {1, 2, 4, 6, 8}) {
                std::vector<float> qlog((size_t) n_tok * QNE);
                for (float& v : qlog) v = dist(rng);
                // Force some expert collisions across tokens by boosting a few shared experts.
                for (int t = 0; t < n_tok; ++t) {
                    qlog[(size_t) t * QNE + 7] += 4.0f;
                    qlog[(size_t) t * QNE + 42] += 3.5f;
                    qlog[(size_t) t * QNE + 199] += 3.0f;
                }
                ck(cudaMemcpy(d_qlog, qlog.data(), qlog.size() * sizeof(float), cudaMemcpyHostToDevice), "qlog_cp");
                // Host top-8 reference matching topk_256x8_warp
                std::vector<int32_t> ref_ids((size_t) n_tok * QK);
                std::vector<float> ref_w((size_t) n_tok * QK);
                bool ref_has_miss = false;
                for (int t = 0; t < n_tok; ++t) {
                    std::vector<int> idx(QNE);
                    for (int e = 0; e < QNE; ++e) idx[e] = e;
                    std::partial_sort(idx.begin(), idx.begin() + QK, idx.end(), [&](int a, int b) {
                        const float va = qlog[(size_t) t * QNE + a], vb = qlog[(size_t) t * QNE + b];
                        return va > vb || (va == vb && a < b);
                    });
                    const float top0 = qlog[(size_t) t * QNE + idx[0]];
                    float sum = 0.0f;
                    for (int r = 0; r < QK; ++r) {
                        ref_ids[(size_t) t * QK + r] = idx[r];
                        if (qres[idx[r]] < 0) ref_has_miss = true;
                        ref_w[(size_t) t * QK + r] = std::exp(qlog[(size_t) t * QNE + idx[r]] - top0);
                        sum += ref_w[(size_t) t * QK + r];
                    }
                    sum = std::max(sum, 6.103515625e-5f);
                    for (int r = 0; r < QK; ++r) ref_w[(size_t) t * QK + r] /= sum;
                }
                for (int use_off = 0; use_off < 2; ++use_off) {
                    std::vector<int32_t> ref_plan(qplan_words, 0);
                    strata::core::build_device_hits_plan(ref_ids.data(), n_tok * QK, QK, qres.data(), QNE,
                                                         (uintptr_t) cache_base, use_off ? off.data() : nullptr,
                                                         blob, ref_plan.data(), qcapx);
                    ck(cudaMemset(d_qplan, 0xAB, qplan_words * sizeof(int32_t)), "fill_qplan");
                    std::memset(h_mx, 0xAB, (size_t) n_tok * QN * sizeof(float));
                    std::memset(h_mids, 0xCD, (size_t) n_tok * QK * sizeof(int32_t));
                    *h_mseq = 0u;
                    k::route_and_hits_plan_publish_256x8(d_qlog, d_qids, d_qw, n_tok, d_qres, cache_base,
                                                         use_off ? d_off : nullptr, blob, d_qplan, qcapx,
                                                         d_qx, QN, m_mx, m_mids, m_mseq, ring, nullptr);
                    ck(cudaDeviceSynchronize(), "sync_rhpp");
                    std::vector<int32_t> got_ids((size_t) n_tok * QK), got_plan(qplan_words);
                    std::vector<float> got_w((size_t) n_tok * QK);
                    ck(cudaMemcpy(got_ids.data(), d_qids, got_ids.size() * 4, cudaMemcpyDeviceToHost), "got_qids");
                    ck(cudaMemcpy(got_w.data(), d_qw, got_w.size() * 4, cudaMemcpyDeviceToHost), "got_qw");
                    ck(cudaMemcpy(got_plan.data(), d_qplan, qplan_words * 4, cudaMemcpyDeviceToHost), "got_qplan");

                    const int groups = ref_plan[0];
                    const int entries = ref_plan[1];
                    const int32_t* gdst = got_plan.data() + 4 + qcapx + 1;
                    const int32_t* rdst = ref_plan.data() + 4 + qcapx + 1;
                    bool ok = (*h_mseq == ring) &&
                              std::memcmp(got_ids.data(), ref_ids.data(), got_ids.size() * 4) == 0 &&
                              std::memcmp(h_mids, ref_ids.data(), got_ids.size() * 4) == 0 &&
                              std::memcmp(got_plan.data(), ref_plan.data(), 3 * 4) == 0 &&
                              std::memcmp(got_plan.data() + 4, ref_plan.data() + 4, (size_t) (groups + 1) * 4) == 0 &&
                              std::memcmp(gdst, rdst, (size_t) entries * 4) == 0 &&
                              std::memcmp(gdst + qcapx, rdst + qcapx, (size_t) entries * 4) == 0 &&
                              std::memcmp(got_plan.data() + qptr_off, ref_plan.data() + qptr_off, (size_t) groups * 8) == 0 &&
                              got_plan[(size_t) (qptr_off + 4 * qcapx)] == entries;
                    for (size_t i = 0; i < got_w.size(); ++i)
                        if (std::fabs(got_w[i] - ref_w[i]) > 1e-6f) ok = false;
                    if (ref_has_miss) {
                        ok = ok && std::memcmp(h_mx, h_qx.data(), (size_t) n_tok * QN * sizeof(float)) == 0;
                    } else {
                        const uint8_t* p = reinterpret_cast<const uint8_t*>(h_mx);
                        for (size_t i = 0; i < (size_t) n_tok * QN * sizeof(float); ++i)
                            if (p[i] != 0xAB) { ok = false; break; }
                    }
                    ++cases;
                    if (!ok) {
                        std::printf("    *** route_and_hits_plan_publish_256x8 pct=%d n_tok=%d use_off=%d miss=%d seq=%u(want %u) differs ***\n",
                                    pct, n_tok, use_off, (int) ref_has_miss, *h_mseq, ring);
                        ++bad;
                    }
                    ++ring;
                }
            }
        }
        cudaFree(d_qlog); cudaFree(d_qw); cudaFree(d_qx); cudaFree(d_qids); cudaFree(d_qres); cudaFree(d_qplan);
        cudaFreeHost(h_mx); cudaFreeHost(h_mids); cudaFreeHost(h_mseq);
    }
#endif

    std::printf("resident_plan: %d cases, %d failures\n", cases, bad);
    if (bad) return 1;
    std::printf("resident_plan_parity OK\n");
    return 0;
}
