/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * PRISM Hexagon V79 4-thread HVX 128B SIMD optical-flow kernel (clean-room)
 */
#include "prism_npu.h"
#include "prism_npu_weights.h"
#include "HAP_perf.h"
#include "qurt_thread.h"
#include "qurt_sem.h"
#include "qurt_hvx.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

#define NUM_WORKERS 4
#define WORKER_STACK_SZ (16 * 1024)

typedef struct {
    const unsigned char *prev_y;
    const unsigned char *curr_y;
    short *out_mv_q4;
    unsigned char *out_conf;
    int width, height, bw, bh, sr;
    int by_start, by_end;
    qurt_sem_t done;
} npu_job_t;

static unsigned char g_stacks[NUM_WORKERS - 1][WORKER_STACK_SZ] __attribute__((aligned(128)));

int prism_npu_open(const char *uri, remote_handle64 *handle)
{
    (void)uri;
    *handle = (remote_handle64)1;
    return 0;
}

int prism_npu_close(remote_handle64 handle)
{
    (void)handle;
    return 0;
}

int prism_npu_ping(remote_handle64 handle, int val, int *out_val)
{
    (void)handle;
    *out_val = val ^ 0x4E505531; /* "NPU1" */
    return 0;
}

static inline HVX_Vector load_u128(const unsigned char *p)
{
    uintptr_t off = (uintptr_t)p & 127u;
    const HVX_Vector *vp = (const HVX_Vector *)((uintptr_t)p & ~(uintptr_t)127u);
    if (off == 0) return *vp;
    return Q6_V_valign_VVR(vp[1], vp[0], (int)off);
}

static void run_slice(npu_job_t *j)
{
    const int w = j->width, h = j->height, bw = j->bw, sr = j->sr;
    for (int by = j->by_start; by < j->by_end; ++by) {
        int y0 = by * 8;
        int y_ok = (y0 - sr >= 0 && y0 + 8 + sr <= h);
        for (int bx0 = 0; bx0 < bw; bx0 += 16) {
            int nblk = (bx0 + 16 <= bw) ? 16 : (bw - bx0);
            int x0 = bx0 * 8;
            int x_ok = (nblk == 16 && x0 - sr >= 0 && x0 + 128 + sr <= w);
            if (!x_ok || !y_ok) {
                for (int k = 0; k < nblk; ++k) {
                    int b = by * bw + bx0 + k;
                    j->out_mv_q4[b * 2 + 0] = 0;
                    j->out_mv_q4[b * 2 + 1] = 0;
                    j->out_conf[b] = 255;
                }
                continue;
            }
            HVX_Vector crow[8];
            for (int r = 0; r < 8; ++r)
                crow[r] = load_u128(j->curr_y + (y0 + r) * w + x0);

            unsigned int best_sad[16];
            int best_dx[16], best_dy[16];
            for (int k = 0; k < 16; ++k) {
                best_sad[k] = 0xffffffffu;
                best_dx[k] = 0;
                best_dy[k] = 0;
            }

            /* Stride-2 coarse search over [-sr, sr] with 128B HVX SIMD */
            for (int dy = -sr; dy <= sr; dy += 2) {
                for (int dx = -sr; dx <= sr; dx += 2) {
                    unsigned int s32[32] __attribute__((aligned(128)));
                    HVX_Vector sum32 = Q6_V_vzero();
                    for (int r = 0; r < 8; ++r) {
                        HVX_Vector pv = load_u128(j->prev_y + (y0 + dy + r) * w + (x0 + dx));
                        HVX_Vector diff = Q6_Vub_vabsdiff_VubVub(crow[r], pv);
                        sum32 = Q6_Vuw_vrmpyacc_VuwVubRub(sum32, diff, 0x01010101);
                    }
                    *(HVX_Vector *)s32 = sum32;
                    for (int k = 0; k < 16; ++k) {
                        unsigned int sad = s32[k * 2] + s32[k * 2 + 1];
                        /* Tiny bias toward zero motion prevents flat-wall drift */
                        sad += (unsigned int)((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy));
                        if (sad < best_sad[k]) {
                            best_sad[k] = sad;
                            best_dx[k] = dx;
                            best_dy[k] = dy;
                        }
                    }
                }
            }

            /* Fine stride-1 refinement vectorized with HVX 128B SIMD!
             * Dedup distinct (dx, dy) neighbor offsets across the 16 blocks so uniform
             * strips run only 8 HVX passes instead of 16x8 scalar loops. */
            unsigned int f_sad[16];
            int f_dx[16], f_dy[16];
            int cand_x[64], cand_y[64], n_cand = 0;
            int scalar_fallback = 0;
            for (int k = 0; k < 16; ++k) {
                f_sad[k] = best_sad[k];
                f_dx[k] = best_dx[k];
                f_dy[k] = best_dy[k];
            }
            for (int k = 0; k < 16 && !scalar_fallback; ++k) {
                int cx = best_dx[k], cy = best_dy[k];
                for (int oy = -1; oy <= 1 && !scalar_fallback; ++oy) {
                    int dy = cy + oy;
                    if (dy < -sr || dy > sr) continue;
                    for (int ox = -1; ox <= 1; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        int dx = cx + ox;
                        if (dx < -sr || dx > sr) continue;
                        int dup = 0;
                        for (int c = 0; c < n_cand; ++c) {
                            if (cand_x[c] == dx && cand_y[c] == dy) { dup = 1; break; }
                        }
                        if (!dup) {
                            if (n_cand >= 48) { scalar_fallback = 1; break; }
                            cand_x[n_cand] = dx;
                            cand_y[n_cand] = dy;
                            n_cand++;
                        }
                    }
                }
            }
            if (!scalar_fallback) {
                for (int c = 0; c < n_cand; ++c) {
                    int dx = cand_x[c], dy = cand_y[c];
                    unsigned int s32[32] __attribute__((aligned(128)));
                    HVX_Vector sum32 = Q6_V_vzero();
                    for (int r = 0; r < 8; ++r) {
                        HVX_Vector pv = load_u128(j->prev_y + (y0 + dy + r) * w + (x0 + dx));
                        HVX_Vector diff = Q6_Vub_vabsdiff_VubVub(crow[r], pv);
                        sum32 = Q6_Vuw_vrmpyacc_VuwVubRub(sum32, diff, 0x01010101);
                    }
                    *(HVX_Vector *)s32 = sum32;
                    unsigned int bias = (unsigned int)((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy));
                    for (int k = 0; k < 16; ++k) {
                        int ddx = dx - best_dx[k], ddy = dy - best_dy[k];
                        if (ddx >= -1 && ddx <= 1 && ddy >= -1 && ddy <= 1) {
                            unsigned int sad = s32[k * 2] + s32[k * 2 + 1] + bias;
                            if (sad < f_sad[k]) {
                                f_sad[k] = sad;
                                f_dx[k] = dx;
                                f_dy[k] = dy;
                            }
                        }
                    }
                }
            } else {
                for (int k = 0; k < 16; ++k) {
                    int cx = best_dx[k], cy = best_dy[k];
                    int rx = x0 + k * 8;
                    for (int oy = -1; oy <= 1; ++oy) {
                        int dy = cy + oy;
                        if (dy < -sr || dy > sr) continue;
                        for (int ox = -1; ox <= 1; ++ox) {
                            if (ox == 0 && oy == 0) continue;
                            int dx = cx + ox;
                            if (dx < -sr || dx > sr) continue;
                            unsigned int sad = 0;
                            for (int r = 0; r < 8; ++r) {
                                const unsigned char *cp = j->curr_y + (y0 + r) * w + rx;
                                const unsigned char *pp = j->prev_y + (y0 + dy + r) * w + (rx + dx);
                                for (int col = 0; col < 8; ++col) {
                                    int d = (int)cp[col] - (int)pp[col];
                                    sad += (unsigned int)(d < 0 ? -d : d);
                                }
                            }
                            sad += (unsigned int)((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy));
                            if (sad < f_sad[k]) {
                                f_sad[k] = sad;
                                f_dx[k] = dx;
                                f_dy[k] = dy;
                            }
                        }
                    }
                }
            }
            for (int k = 0; k < 16; ++k) {
                int b = by * bw + bx0 + k;
                /* Q4 fixed-point (1/16 px) */
                j->out_mv_q4[b * 2 + 0] = (short)(f_dx[k] * 16);
                j->out_mv_q4[b * 2 + 1] = (short)(f_dy[k] * 16);
                unsigned int avg_err = f_sad[k] >> 6; /* /64 pixels */
                int conf = 255 - (int)(avg_err * 4u);
                if (conf < 0) conf = 0;
                if (conf > 255) conf = 255;
                j->out_conf[b] = (unsigned char)conf;
            }
        }
    }
}

static void worker_entry(void *arg)
{
    npu_job_t *j = (npu_job_t *)arg;
    int locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
    if (locked)
        run_slice(j);
    if (locked)
        qurt_hvx_unlock();
    qurt_sem_up(&j->done);
}

int prism_npu_flow_hvx(remote_handle64 handle,
                       const unsigned char *prev_y, int prev_yLen,
                       const unsigned char *curr_y, int curr_yLen,
                       int width, int height, int search_r,
                       short *out_mv_q4, int out_mv_q4Len,
                       unsigned char *out_conf, int out_confLen,
                       int *dsp_us)
{
    (void)handle;
    int bw = width / 8, bh = height / 8;
    int nb = bw * bh;
    if (width < 128 || height < 24 || prev_yLen < width * height || curr_yLen < width * height)
        return -1;
    if (out_mv_q4Len < nb * 2 || out_confLen < nb)
        return -2;
    if (search_r < 2) search_r = 2;
    if (search_r > 8) search_r = 8;

    uint64_t t0 = HAP_perf_get_time_us();

    npu_job_t jobs[NUM_WORKERS];
    qurt_thread_t tids[NUM_WORKERS - 1];
    int spawned[NUM_WORKERS - 1];
    for (int t = 0; t < NUM_WORKERS; ++t) {
        jobs[t].prev_y = prev_y;
        jobs[t].curr_y = curr_y;
        jobs[t].out_mv_q4 = out_mv_q4;
        jobs[t].out_conf = out_conf;
        jobs[t].width = width;
        jobs[t].height = height;
        jobs[t].bw = bw;
        jobs[t].bh = bh;
        jobs[t].sr = search_r;
        jobs[t].by_start = (bh * t) / NUM_WORKERS;
        jobs[t].by_end = (bh * (t + 1)) / NUM_WORKERS;
        qurt_sem_init_val(&jobs[t].done, 0);
        if (t < NUM_WORKERS - 1) {
            qurt_thread_attr_t attr;
            qurt_thread_attr_init(&attr);
            qurt_thread_attr_set_name(&attr, "prism_hvx");
            qurt_thread_attr_set_priority(&attr, 128);
            qurt_thread_attr_set_stack_addr(&attr, g_stacks[t]);
            qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SZ);
            spawned[t] = (qurt_thread_create(&tids[t], &attr, worker_entry, &jobs[t]) == 0);
            if (!spawned[t]) {
                run_slice(&jobs[t]);
                qurt_sem_up(&jobs[t].done);
            }
        }
    }
    int main_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
    if (main_locked) {
        run_slice(&jobs[NUM_WORKERS - 1]);
        qurt_hvx_unlock();
    }
    for (int t = 0; t < NUM_WORKERS - 1; ++t) {
        qurt_sem_down(&jobs[t].done);
        if (spawned[t]) {
            int jst = 0;
            qurt_thread_join(tids[t], &jst);
        }
        qurt_sem_destroy(&jobs[t].done);
    }
    qurt_sem_destroy(&jobs[NUM_WORKERS - 1].done);

    uint64_t t1 = HAP_perf_get_time_us();
    *dsp_us = (int)(t1 - t0);
    return 0;
}

typedef struct {
    const unsigned char *curr_y;
    unsigned char *out_enh_rgba;
    int width, height, bw, bh;
    int by_start, by_end;
    qurt_sem_t done;
} enh_job_t;

static void run_enh_slice(enh_job_t *j)
{
    const int w = j->width, h = j->height, bw = j->bw;
    for (int by = j->by_start; by < j->by_end; ++by) {
        int y0 = by * 8;
        int y_ok = (y0 >= 0 && y0 + 8 < h);
        for (int bx0 = 0; bx0 < bw; bx0 += 16) {
            int nblk = (bx0 + 16 <= bw) ? 16 : (bw - bx0);
            int x0 = bx0 * 8;
            int x_ok = (nblk == 16 && x0 + 129 <= w);
            if (!x_ok || !y_ok) {
                for (int k = 0; k < nblk; ++k) {
                    int b = (by * bw + bx0 + k) * 4;
                    j->out_enh_rgba[b + 0] = 128;
                    j->out_enh_rgba[b + 1] = 100;
                    j->out_enh_rgba[b + 2] = 0;
                    j->out_enh_rgba[b + 3] = 96;
                }
                continue;
            }

            /* HVX 128B SIMD per-8x8-block mean luma, horiz grad (gx), vert grad (gy) */
            HVX_Vector mean32 = Q6_V_vzero();
            HVX_Vector gx32   = Q6_V_vzero();
            HVX_Vector gy32   = Q6_V_vzero();
            HVX_Vector prev_r = load_u128(j->curr_y + y0 * w + x0);
            for (int r = 0; r < 8; ++r) {
                HVX_Vector cr = (r == 0) ? prev_r : load_u128(j->curr_y + (y0 + r) * w + x0);
                HVX_Vector rx = load_u128(j->curr_y + (y0 + r) * w + (x0 + 1));
                HVX_Vector dy_v = load_u128(j->curr_y + (y0 + r + 1) * w + x0);
                mean32 = Q6_Vuw_vrmpyacc_VuwVubRub(mean32, cr, 0x01010101);
                gx32   = Q6_Vuw_vrmpyacc_VuwVubRub(gx32, Q6_Vub_vabsdiff_VubVub(cr, rx), 0x01010101);
                gy32   = Q6_Vuw_vrmpyacc_VuwVubRub(gy32, Q6_Vub_vabsdiff_VubVub(cr, dy_v), 0x01010101);
            }
            unsigned int m32[32] __attribute__((aligned(128)));
            unsigned int gxs[32] __attribute__((aligned(128)));
            unsigned int gys[32] __attribute__((aligned(128)));
            *(HVX_Vector *)m32 = mean32;
            *(HVX_Vector *)gxs = gx32;
            *(HVX_Vector *)gys = gy32;

            for (int k = 0; k < 16; ++k) {
                int mean = (int)((m32[k * 2] + m32[k * 2 + 1]) >> 6);
                int edge = (int)((gxs[k * 2] + gxs[k * 2 + 1] + gys[k * 2] + gys[k * 2 + 1]) >> 6);

                /* Noise-aware flat-region denoise weight */
                int dns = (edge < 14) ? (230 - edge * 14) : 0;
                if (dns < 0) dns = 0;
                if (dns > 255) dns = 255;

                /* Edge-adaptive detail boost: ramp up on real textures, taper at extreme edges */
                int shp = 0;
                if (edge >= 6 && edge <= 52) {
                    shp = (edge - 6) * 6;
                } else if (edge > 52) {
                    shp = 255 - (edge - 52) * 3;
                }
                if (shp < 0) shp = 0;
                if (shp > 255) shp = 255;

                /* Midtone & shadow clarity / vibrance intelligence */
                int clr = 0;
                if (mean >= 18 && mean <= 215) {
                    int dist = (mean < 110) ? (110 - mean) : (mean - 110);
                    clr = 225 - (dist * 3) / 2;
                    if (edge > 4 && edge < 48) clr += 35;
                } else {
                    clr = 45;
                }
                if (clr < 0) clr = 0;
                if (clr > 255) clr = 255;

                int b = (by * bw + bx0 + k) * 4;
                j->out_enh_rgba[b + 0] = (unsigned char)mean;
                j->out_enh_rgba[b + 1] = (unsigned char)shp;
                j->out_enh_rgba[b + 2] = (unsigned char)dns;
                j->out_enh_rgba[b + 3] = (unsigned char)clr;
            }
        }
    }
}

static void enh_worker_entry(void *arg)
{
    enh_job_t *j = (enh_job_t *)arg;
    int locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
    if (locked) {
        run_enh_slice(j);
        qurt_hvx_unlock();
    }
    qurt_sem_up(&j->done);
}

int prism_npu_enhance_hvx(remote_handle64 handle,
                          const unsigned char *curr_y, int curr_yLen,
                          int width, int height,
                          unsigned char *out_enh_rgba, int out_enh_rgbaLen,
                          int *dsp_us)
{
    (void)handle;
    int bw = width / 8, bh = height / 8;
    int nb = bw * bh;
    if (width < 128 || height < 16 || curr_yLen < width * height)
        return -1;
    if (out_enh_rgbaLen < nb * 4)
        return -2;

    uint64_t t0 = HAP_perf_get_time_us();
    enh_job_t jobs[NUM_WORKERS];
    qurt_thread_t tids[NUM_WORKERS - 1];
    int spawned[NUM_WORKERS - 1];
    for (int t = 0; t < NUM_WORKERS; ++t) {
        jobs[t].curr_y = curr_y;
        jobs[t].out_enh_rgba = out_enh_rgba;
        jobs[t].width = width;
        jobs[t].height = height;
        jobs[t].bw = bw;
        jobs[t].bh = bh;
        jobs[t].by_start = (bh * t) / NUM_WORKERS;
        jobs[t].by_end = (bh * (t + 1)) / NUM_WORKERS;
        qurt_sem_init_val(&jobs[t].done, 0);
        if (t < NUM_WORKERS - 1) {
            qurt_thread_attr_t attr;
            qurt_thread_attr_init(&attr);
            qurt_thread_attr_set_name(&attr, "prism_enh");
            qurt_thread_attr_set_priority(&attr, 128);
            qurt_thread_attr_set_stack_addr(&attr, g_stacks[t]);
            qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SZ);
            spawned[t] = (qurt_thread_create(&tids[t], &attr, enh_worker_entry, &jobs[t]) == 0);
            if (!spawned[t]) {
                run_enh_slice(&jobs[t]);
                qurt_sem_up(&jobs[t].done);
            }
        }
    }
    int main_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
    if (main_locked) {
        run_enh_slice(&jobs[NUM_WORKERS - 1]);
        qurt_hvx_unlock();
    }
    for (int t = 0; t < NUM_WORKERS - 1; ++t) {
        qurt_sem_down(&jobs[t].done);
        if (spawned[t]) {
            int jst = 0;
            qurt_thread_join(tids[t], &jst);
        }
        qurt_sem_destroy(&jobs[t].done);
    }
    qurt_sem_destroy(&jobs[NUM_WORKERS - 1].done);
    *dsp_us = (int)(HAP_perf_get_time_us() - t0);
    return 0;
}

/* ============================================================================
 * PRISM-NPU-EnhNet v2 (24,116 INT8 params) on Hexagon V79 4-thread HVX 128B
 *   c1: 4->24  (3x3, ReLU)
 *   c2: 24->32 (3x3, ReLU)
 *   c3: 32->32 (3x3, +ENHV2_RES_SCALE*f2, ReLU)
 *   c4: 32->24 (3x3, ReLU)
 *   c5: 24->4  (1x1, Sigmoid -> u8 [0..255])
 * Exact match to extract_block_feats() + PrismNPUEnhNetV2 in train_prism_models.py!
 * ============================================================================ */
#define NN_MAX_BW 160
#define NN_MAX_BH 92
#define NN_MAX_SX (NN_MAX_BW + 36) /* +1 left halo, +1 right halo, +34 vector tail slack */
#define NN_MAX_SY (NN_MAX_BH + 2)
#define NN_MAX_CG 8                /* 32 / 4 */

/* Packed signed int8x4 weights: [oc][k*k][ic_grp] */
static uint32_t g_w1[24 * 9 * 1];
static uint32_t g_w2[32 * 9 * 6];
static uint32_t g_w3[32 * 9 * 8];
static uint32_t g_w4[24 * 9 * 8];
static uint32_t g_w5[4 * 1 * 6];
static int g_nn_inited = 0;

/* Activation buffers in [cg][y][x][4] layout (128B aligned for HVX vrmpy) */
static unsigned char g_nn_a[NN_MAX_CG * NN_MAX_SY * NN_MAX_SX * 4] __attribute__((aligned(128)));
static unsigned char g_nn_b[NN_MAX_CG * NN_MAX_SY * NN_MAX_SX * 4] __attribute__((aligned(128)));
static unsigned char g_nn_res[NN_MAX_CG * NN_MAX_SY * NN_MAX_SX * 4] __attribute__((aligned(128)));

static void pack_weights_i8x4(const int8_t *src, uint32_t *dst, int oc_n, int ic_n, int k)
{
    int kk = k * k;
    int icg = ic_n >> 2;
    for (int oc = 0; oc < oc_n; ++oc) {
        for (int ki = 0; ki < kk; ++ki) {
            int ky = ki / k, kx = ki % k;
            for (int g = 0; g < icg; ++g) {
                int ic = g << 2;
                uint32_t b0 = (uint8_t)src[((oc * ic_n + ic + 0) * k + ky) * k + kx];
                uint32_t b1 = (uint8_t)src[((oc * ic_n + ic + 1) * k + ky) * k + kx];
                uint32_t b2 = (uint8_t)src[((oc * ic_n + ic + 2) * k + ky) * k + kx];
                uint32_t b3 = (uint8_t)src[((oc * ic_n + ic + 3) * k + ky) * k + kx];
                dst[(oc * kk + ki) * icg + g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
    }
}

static void ensure_nn_weights_packed(void)
{
    if (g_nn_inited) return;
    pack_weights_i8x4(ENHV2_W1, g_w1, 24, 4, 3);
    pack_weights_i8x4(ENHV2_W2, g_w2, 32, 24, 3);
    pack_weights_i8x4(ENHV2_W3, g_w3, 32, 32, 3);
    pack_weights_i8x4(ENHV2_W4, g_w4, 24, 32, 3);
    pack_weights_i8x4(ENHV2_W5, g_w5, 4, 24, 1);
    g_nn_inited = 1;
}

typedef struct {
    const unsigned char *curr_y;
    const unsigned char *src;
    const unsigned char *res;
    unsigned char *dst;
    const uint32_t *w_pk;
    const int32_t *bias;
    float mul;
    float res_scale;
    int width, height, bw, bh, sx, sy;
    int in_c, out_c, k, stage; /* 0=feat, 1=conv, 2=out_sig */
    int by_start, by_end;
    qurt_sem_t done;
} nn_job_t;

static inline unsigned char clamp_u8(int v)
{
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (unsigned char)v;
}

static inline unsigned char clamp_i7(int v)
{
    if (v < 0) return 0;
    if (v > 127) return 127;
    return (unsigned char)v;
}

static inline float fast_sqrtf(float x)
{
    if (x <= 0.0f) return 0.0f;
    float xh = 0.5f * x;
    uint32_t i;
    memcpy(&i, &x, sizeof(i));
    i = 0x5f3759dfu - (i >> 1);
    float y;
    memcpy(&y, &i, sizeof(y));
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return x * y;
}

static inline float fast_expf(float x)
{
    if (x < -16.0f) x = -16.0f;
    if (x >  16.0f) x =  16.0f;
    float fx = x * 1.44269504f;
    int k = (fx >= 0.0f) ? (int)(fx + 0.5f) : (int)(fx - 0.5f);
    float r = x - (float)k * 0.69314718f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float p2;
    memcpy(&p2, &bits, sizeof(p2));
    return p * p2;
}

static void run_nn_feat_slice(nn_job_t *j)
{
    const int w = j->width, h = j->height, bw = j->bw, sx = j->sx;
    for (int by = j->by_start; by < j->by_end; ++by) {
        int y0 = by * 8;
        int y_ok = (y0 >= 0 && y0 + 8 < h);
        unsigned char *row_dst = j->dst + (size_t)(by + 1) * sx * 4 + 4;
        /* Zero left/right halo for this row */
        memset(row_dst - 4, 0, 4);
        memset(row_dst + bw * 4, 0, 4);
        for (int bx0 = 0; bx0 < bw; bx0 += 16) {
            int nblk = (bx0 + 16 <= bw) ? 16 : (bw - bx0);
            int x0 = bx0 * 8;
            int x_ok = (nblk == 16 && x0 + 129 <= w);
            if (x_ok && y_ok) {
                HVX_Vector mean32 = Q6_V_vzero();
                HVX_Vector sq32   = Q6_V_vzero();
                HVX_Vector gx32   = Q6_V_vzero();
                HVX_Vector gy32   = Q6_V_vzero();
                for (int r = 0; r < 8; ++r) {
                    HVX_Vector cr   = load_u128(j->curr_y + (y0 + r) * w + x0);
                    HVX_Vector rx   = load_u128(j->curr_y + (y0 + r) * w + (x0 + 1));
                    HVX_Vector dy_v = load_u128(j->curr_y + (y0 + r + 1) * w + x0);
                    mean32 = Q6_Vuw_vrmpyacc_VuwVubRub(mean32, cr, 0x01010101);
                    sq32   = Q6_Vuw_vrmpyacc_VuwVubVub(sq32, cr, cr);
                    gx32   = Q6_Vuw_vrmpyacc_VuwVubRub(gx32, Q6_Vub_vabsdiff_VubVub(cr, rx), 0x01010101);
                    gy32   = Q6_Vuw_vrmpyacc_VuwVubRub(gy32, Q6_Vub_vabsdiff_VubVub(cr, dy_v), 0x01010101);
                }
                unsigned int m32[32] __attribute__((aligned(128)));
                unsigned int q32[32] __attribute__((aligned(128)));
                unsigned int gxs[32] __attribute__((aligned(128)));
                unsigned int gys[32] __attribute__((aligned(128)));
                *(HVX_Vector *)m32 = mean32;
                *(HVX_Vector *)q32 = sq32;
                *(HVX_Vector *)gxs = gx32;
                *(HVX_Vector *)gys = gy32;
                for (int k = 0; k < 16; ++k) {
                    float my = (float)(m32[k * 2] + m32[k * 2 + 1]) * (1.0f / 64.0f);
                    float mq = (float)(q32[k * 2] + q32[k * 2 + 1]) * (1.0f / 64.0f);
                    float var = mq - my * my;
                    float st = (var > 0.0f) ? fast_sqrtf(var) * 2.5f : 0.0f;
                    int gx = (int)((gxs[k * 2] + gxs[k * 2 + 1]) >> 4); /* *4/64 = /16 */
                    int gy = (int)((gys[k * 2] + gys[k * 2 + 1]) >> 4);
                    unsigned char *d = row_dst + (bx0 + k) * 4;
                    d[0] = clamp_u8((int)(my + 0.5f));
                    d[1] = clamp_u8(gx);
                    d[2] = clamp_u8(gy);
                    d[3] = clamp_u8((int)(st + 0.5f));
                }
            } else {
                /* Exact scalar border blocks (matches F.pad(..., (0,1,0,0)) in PyTorch) */
                for (int k = 0; k < nblk; ++k) {
                    int rx0 = x0 + k * 8;
                    unsigned int sm = 0, sq = 0, sgx = 0, sgy = 0;
                    for (int r = 0; r < 8; ++r) {
                        int yy = y0 + r;
                        int yyn = (yy + 1 < h) ? (yy + 1) : -1;
                        for (int c = 0; c < 8; ++c) {
                            int xx = rx0 + c;
                            unsigned int v = (unsigned int)j->curr_y[yy * w + xx];
                            sm += v;
                            sq += v * v;
                            if (xx + 1 < w) {
                                int d = (int)j->curr_y[yy * w + xx + 1] - (int)v;
                                sgx += (unsigned int)(d < 0 ? -d : d);
                            }
                            if (yyn >= 0) {
                                int d = (int)j->curr_y[yyn * w + xx] - (int)v;
                                sgy += (unsigned int)(d < 0 ? -d : d);
                            }
                        }
                    }
                    float my = (float)sm * (1.0f / 64.0f);
                    float mq = (float)sq * (1.0f / 64.0f);
                    float var = mq - my * my;
                    float st = (var > 0.0f) ? fast_sqrtf(var) * 2.5f : 0.0f;
                    unsigned char *d = row_dst + (bx0 + k) * 4;
                    d[0] = clamp_u8((int)(my + 0.5f));
                    d[1] = clamp_u8((int)(sgx >> 4));
                    d[2] = clamp_u8((int)(sgy >> 4));
                    d[3] = clamp_u8((int)(st + 0.5f));
                }
            }
        }
    }
}

static void run_nn_conv_slice(nn_job_t *j)
{
    const int bw = j->bw, sx = j->sx, sy = j->sy;
    const int icg = j->in_c >> 2;
    const int oc_n = j->out_c;
    const int k = j->k;
    const int kk = k * k;
    const int pad = (k == 3) ? 1 : 0;
    const size_t plane_sz = (size_t)sy * sx * 4;
    const float mul = j->mul;
    const float rscale = j->res_scale;

    for (int by = j->by_start; by < j->by_end; ++by) {
        int dy = by + 1;
        /* Zero left/right halo once per output channel group (conv layers only — NOT stage 2 output!) */
        if (j->stage != 2) {
            for (int og = 0; og < (oc_n >> 2); ++og) {
                unsigned char *dr = j->dst + (size_t)og * plane_sz + (size_t)dy * sx * 4;
                memset(dr, 0, 4);
                memset(dr + (bw + 1) * 4, 0, 4);
            }
        }
        for (int bx0 = 0; bx0 < bw; bx0 += 32) {
            int nblk = (bx0 + 32 <= bw) ? 32 : (bw - bx0);
            int dx = bx0 + 1;
            int32_t acc_s[32] __attribute__((aligned(128)));
            for (int oc = 0; oc < oc_n; ++oc) {
                HVX_Vector acc = Q6_V_vsplat_R(j->bias[oc]);
                const uint32_t *w_oc = j->w_pk + oc * kk * icg;
                for (int ky = 0; ky < k; ++ky) {
                    int iy = by + 1 + ky - pad;
                    for (int kx = 0; kx < k; ++kx) {
                        int ix = dx + kx - pad;
                        const uint32_t *w_tap = w_oc + (ky * k + kx) * icg;
                        size_t row_off = ((size_t)iy * sx + ix) * 4;
                        for (int g = 0; g < icg; ++g) {
                            HVX_Vector iv = load_u128(j->src + (size_t)g * plane_sz + row_off);
                            acc = Q6_Vw_vrmpyacc_VwVubRb(acc, iv, (int32_t)w_tap[g]);
                        }
                    }
                }
                *(HVX_Vector *)acc_s = acc;
                int og = oc >> 2;
                int ch = oc & 3;
                unsigned char *out_row = j->dst + (size_t)og * plane_sz + ((size_t)dy * sx + dx) * 4;
                if (j->stage == 2) {
                    /* Output 1x1 layer -> Sigmoid -> uint8 [0..255] packed RGBA */
                    for (int i = 0; i < nblk; ++i) {
                        float z = (float)acc_s[i] * mul;
                        float sig = 1.0f / (1.0f + fast_expf(-z));
                        int v = (int)(sig * 255.0f + 0.5f);
                        j->dst[((size_t)by * bw + bx0 + i) * 4 + ch] = clamp_u8(v);
                    }
                } else if (j->res) {
                    const unsigned char *res_row = j->res + (size_t)og * plane_sz + ((size_t)dy * sx + dx) * 4;
                    for (int i = 0; i < nblk; ++i) {
                        float v = (float)acc_s[i] * mul + (float)res_row[i * 4 + ch] * rscale;
                        out_row[i * 4 + ch] = (v <= 0.0f) ? 0 : clamp_i7((int)(v + 0.5f));
                    }
                } else {
                    for (int i = 0; i < nblk; ++i) {
                        float v = (float)acc_s[i] * mul;
                        out_row[i * 4 + ch] = (v <= 0.0f) ? 0 : clamp_i7((int)(v + 0.5f));
                    }
                }
            }
        }
    }
}

static void nn_worker_entry(void *arg)
{
    nn_job_t *j = (nn_job_t *)arg;
    int locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
    if (locked) {
        if (j->stage == 0) run_nn_feat_slice(j);
        else               run_nn_conv_slice(j);
        qurt_hvx_unlock();
    }
    qurt_sem_up(&j->done);
}

static void dispatch_nn_stage(nn_job_t *base)
{
    nn_job_t jobs[NUM_WORKERS];
    qurt_thread_t tids[NUM_WORKERS - 1];
    int spawned[NUM_WORKERS - 1];
    int bh = base->bh;
    for (int t = 0; t < NUM_WORKERS; ++t) {
        jobs[t] = *base;
        jobs[t].by_start = (bh * t) / NUM_WORKERS;
        jobs[t].by_end = (bh * (t + 1)) / NUM_WORKERS;
        qurt_sem_init_val(&jobs[t].done, 0);
        if (t < NUM_WORKERS - 1) {
            qurt_thread_attr_t attr;
            qurt_thread_attr_init(&attr);
            qurt_thread_attr_set_name(&attr, "prism_nn");
            qurt_thread_attr_set_priority(&attr, 128);
            qurt_thread_attr_set_stack_addr(&attr, g_stacks[t]);
            qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SZ);
            spawned[t] = (qurt_thread_create(&tids[t], &attr, nn_worker_entry, &jobs[t]) == 0);
            if (!spawned[t]) {
                if (jobs[t].stage == 0) run_nn_feat_slice(&jobs[t]);
                else                    run_nn_conv_slice(&jobs[t]);
                qurt_sem_up(&jobs[t].done);
            }
        }
    }
    int main_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
    if (main_locked) {
        if (jobs[NUM_WORKERS - 1].stage == 0) run_nn_feat_slice(&jobs[NUM_WORKERS - 1]);
        else                                  run_nn_conv_slice(&jobs[NUM_WORKERS - 1]);
        qurt_hvx_unlock();
    }
    for (int t = 0; t < NUM_WORKERS - 1; ++t) {
        qurt_sem_down(&jobs[t].done);
        if (spawned[t]) {
            int jst = 0;
            qurt_thread_join(tids[t], &jst);
        }
        qurt_sem_destroy(&jobs[t].done);
    }
    qurt_sem_destroy(&jobs[NUM_WORKERS - 1].done);
}

static void zero_tb_halo(unsigned char *buf, int cg_n, int bh, int sx, int sy)
{
    size_t plane_sz = (size_t)sy * sx * 4;
    size_t row_bytes = (size_t)sx * 4;
    for (int g = 0; g < cg_n; ++g) {
        unsigned char *p = buf + (size_t)g * plane_sz;
        memset(p, 0, row_bytes);
        memset(p + (size_t)(bh + 1) * row_bytes, 0, row_bytes);
    }
}

int prism_npu_nn_enh_hvx(remote_handle64 handle,
                         const unsigned char *curr_y, int curr_yLen,
                         int width, int height,
                         unsigned char *out_enh_rgba, int out_enh_rgbaLen,
                         int *dsp_us)
{
    (void)handle;
    int bw = width / 8, bh = height / 8;
    int nb = bw * bh;
    if (width < 128 || height < 16 || bw > NN_MAX_BW || bh > NN_MAX_BH || curr_yLen < width * height)
        return -1;
    if (out_enh_rgbaLen < nb * 4)
        return -2;

    ensure_nn_weights_packed();
    int sx = bw + 36;
    int sy = bh + 2;

    uint64_t t0 = HAP_perf_get_time_us();

    nn_job_t j;
    memset(&j, 0, sizeof(j));
    j.curr_y = curr_y;
    j.width = width; j.height = height;
    j.bw = bw; j.bh = bh; j.sx = sx; j.sy = sy;

    /* 0. Extract 8x8 block features [meanY, gx*4, gy*4, std*2.5] into g_nn_a */
    zero_tb_halo(g_nn_a, 1, bh, sx, sy);
    j.stage = 0; j.dst = g_nn_a;
    dispatch_nn_stage(&j);

    /* 1. c1: 4->24 (3x3, ReLU) g_nn_a -> g_nn_b */
    zero_tb_halo(g_nn_b, 6, bh, sx, sy);
    j.stage = 1; j.src = g_nn_a; j.dst = g_nn_b; j.res = NULL;
    j.w_pk = g_w1; j.bias = ENHV2_B1; j.mul = ENHV2_M1; j.res_scale = 0.0f;
    j.in_c = 4; j.out_c = 24; j.k = 3;
    dispatch_nn_stage(&j);

    /* 2. c2: 24->32 (3x3, ReLU) g_nn_b -> g_nn_res (saved for residual skip!) */
    zero_tb_halo(g_nn_res, 8, bh, sx, sy);
    j.src = g_nn_b; j.dst = g_nn_res; j.res = NULL;
    j.w_pk = g_w2; j.bias = ENHV2_B2; j.mul = ENHV2_M2;
    j.in_c = 24; j.out_c = 32; j.k = 3;
    dispatch_nn_stage(&j);

    /* 3. c3: 32->32 (3x3, +ENHV2_RES_SCALE*f2, ReLU) g_nn_res -> g_nn_a */
    zero_tb_halo(g_nn_a, 8, bh, sx, sy);
    j.src = g_nn_res; j.dst = g_nn_a; j.res = g_nn_res;
    j.w_pk = g_w3; j.bias = ENHV2_B3; j.mul = ENHV2_M3; j.res_scale = ENHV2_RES_SCALE;
    j.in_c = 32; j.out_c = 32; j.k = 3;
    dispatch_nn_stage(&j);

    /* 4. c4: 32->24 (3x3, ReLU) g_nn_a -> g_nn_b */
    zero_tb_halo(g_nn_b, 6, bh, sx, sy);
    j.src = g_nn_a; j.dst = g_nn_b; j.res = NULL;
    j.w_pk = g_w4; j.bias = ENHV2_B4; j.mul = ENHV2_M4; j.res_scale = 0.0f;
    j.in_c = 32; j.out_c = 24; j.k = 3;
    dispatch_nn_stage(&j);

    /* 5. c5: 24->4 (1x1, Sigmoid -> RGBA8) g_nn_b -> out_enh_rgba */
    j.stage = 2; j.src = g_nn_b; j.dst = out_enh_rgba; j.res = NULL;
    j.w_pk = g_w5; j.bias = ENHV2_B5; j.mul = ENHV2_M5;
    j.in_c = 24; j.out_c = 4; j.k = 1;
    dispatch_nn_stage(&j);

    *dsp_us = (int)(HAP_perf_get_time_us() - t0);
    return 0;
}
