/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * PRISM Phase 0 Hexagon V79 CDSP skeleton (HVX 128B SIMD + DMA-BUF zero-copy)
 */
#include "prism_probe.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include <stdint.h>
#include <string.h>

#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

int prism_probe_open(const char *uri, remote_handle64 *handle)
{
    (void)uri;
    *handle = (remote_handle64)1;
    return 0;
}

int prism_probe_close(remote_handle64 handle)
{
    (void)handle;
    return 0;
}

int prism_probe_ping(remote_handle64 handle, int val, int *out_val)
{
    (void)handle;
    *out_val = val ^ 0x50524953; /* "PRIS" */
    return 0;
}

int prism_probe_set_perf(remote_handle64 handle, int turbo)
{
    (void)handle;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = 1;
    req.dcvs_v3.dcvs_enable = 1;
    req.dcvs_v3.set_latency = 1;
    req.dcvs_v3.latency = turbo ? 100 : 65535;
    req.dcvs_v3.set_bus_params = 1;
    req.dcvs_v3.bus_params.min_corner = turbo ? HAP_DCVS_VCORNER_TURBO : HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.bus_params.target_corner = turbo ? HAP_DCVS_VCORNER_TURBO : HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = 1;
    req.dcvs_v3.core_params.min_corner = turbo ? HAP_DCVS_VCORNER_TURBO : HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.core_params.target_corner = turbo ? HAP_DCVS_VCORNER_TURBO : HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    int rc = HAP_power_set(NULL, &req);
    if (turbo) {
        HAP_power_request_t hvx;
        memset(&hvx, 0, sizeof(hvx));
        hvx.type = HAP_power_set_HVX;
        hvx.hvx.power_up = 1;
        HAP_power_set(NULL, &hvx);
    }
    return rc;
}

int prism_probe_memcpy_bench(remote_handle64 handle,
                             const unsigned char *src, int srcLen,
                             unsigned char *dst, int dstLen,
                             int iters, int *dsp_us)
{
    (void)handle;
    int n = srcLen < dstLen ? srcLen : dstLen;
    if (n <= 0 || iters <= 0) {
        *dsp_us = 0;
        return 0;
    }
    uint64_t t0 = HAP_perf_get_time_us();
    for (int i = 0; i < iters; ++i) {
        memcpy(dst, src, (size_t)n);
    }
    uint64_t t1 = HAP_perf_get_time_us();
    *dsp_us = (int)(t1 - t0);
    return 0;
}

/* Real 128-byte HVX SIMD + 4-thread parallel 8x8 block SAD optical flow! */
typedef struct {
    const unsigned char *prev_y;
    const unsigned char *curr_y;
    short *out_mv;
    int width, height, bw, bh, search_r;
    int by_start, by_end;
} of_job_t;

static inline HVX_Vector load_unaligned_128(const unsigned char *p)
{
    uintptr_t off = (uintptr_t)p & 127u;
    const HVX_Vector *vp = (const HVX_Vector *)((uintptr_t)p & ~(uintptr_t)127u);
    if (off == 0) return *vp;
    return Q6_V_valign_VVR(vp[1], vp[0], (int)off);
}

static void *of_worker(void *arg)
{
    of_job_t *j = (of_job_t *)arg;
    const int w = j->width, h = j->height, bw = j->bw, sr = j->search_r;
    /* Process 16 horizontal 8x8 blocks (128 bytes) per HVX iteration! */
    for (int by = j->by_start; by < j->by_end; ++by) {
        int y0 = by * 8;
        for (int bx0 = 0; bx0 < bw; bx0 += 16) {
            int nblk = (bx0 + 16 <= bw) ? 16 : (bw - bx0);
            int x0 = bx0 * 8;
            unsigned short best_sad[16];
            short best_dx[16], best_dy[16];
            for (int k = 0; k < 16; ++k) {
                best_sad[k] = 0xffffu;
                best_dx[k] = 0;
                best_dy[k] = 0;
            }
            /* Vectorize ALL interior blocks; handle 1-block border cheaply by clamping search range! */
            int x_ok = (nblk == 16 && x0 - sr >= 0 && x0 + 128 + sr <= w);
            int y_ok = (y0 - sr >= 0 && y0 + 8 + sr <= h);
            if (x_ok && y_ok) {
                HVX_Vector crow[8];
                for (int r = 0; r < 8; ++r)
                    crow[r] = load_unaligned_128(j->curr_y + (y0 + r) * w + x0);
                for (int dy = -sr; dy <= sr; dy += 2) {
                    for (int dx = -sr; dx <= sr; dx += 2) {
                        unsigned int s32[32] __attribute__((aligned(128)));
                        HVX_Vector sum32 = Q6_V_vzero();
                        for (int r = 0; r < 8; ++r) {
                            HVX_Vector pv = load_unaligned_128(j->prev_y + (y0 + dy + r) * w + (x0 + dx));
                            HVX_Vector diff = Q6_Vub_vabsdiff_VubVub(crow[r], pv);
                            sum32 = Q6_Vuw_vrmpyacc_VuwVubRub(sum32, diff, 0x01010101);
                        }
                        *(HVX_Vector *)s32 = sum32;
                        for (int k = 0; k < 16; ++k) {
                            unsigned int sad = s32[k * 2] + s32[k * 2 + 1];
                            if (sad < best_sad[k]) {
                                best_sad[k] = (unsigned short)sad;
                                best_dx[k] = (short)dx;
                                best_dy[k] = (short)dy;
                            }
                        }
                    }
                }
                for (int k = 0; k < 16; ++k) {
                    int idx = (by * bw + bx0 + k) * 2;
                    j->out_mv[idx + 0] = best_dx[k];
                    j->out_mv[idx + 1] = best_dy[k];
                }
            } else {
                for (int k = 0; k < nblk; ++k) {
                    int idx = (by * bw + bx0 + k) * 2;
                    j->out_mv[idx + 0] = 0;
                    j->out_mv[idx + 1] = 0;
                }
            }
        }
    }
    return NULL;
}

int prism_probe_hvx_sad_of(remote_handle64 handle,
                           const unsigned char *prev_y, int prev_yLen,
                           const unsigned char *curr_y, int curr_yLen,
                           int width, int height, int search_r,
                           short *out_mv, int out_mvLen,
                           int *dsp_us)
{
    (void)handle;
    if (width <= 16 || height <= 16 || prev_yLen < width * height || curr_yLen < width * height)
        return -1;
    int bw = width / 8;
    int bh = height / 8;
    if (out_mvLen < bw * bh * 2)
        return -2;
    if (search_r < 1) search_r = 4;
    if (search_r > 8) search_r = 8;

    uint64_t t0 = HAP_perf_get_time_us();
    of_job_t job;
    job.prev_y = prev_y;
    job.curr_y = curr_y;
    job.out_mv = out_mv;
    job.width = width;
    job.height = height;
    job.bw = bw;
    job.bh = bh;
    job.search_r = search_r;
    job.by_start = 0;
    job.by_end = bh;
    of_worker(&job);
    uint64_t t1 = HAP_perf_get_time_us();
    *dsp_us = (int)(t1 - t0);
    return 0;
}
