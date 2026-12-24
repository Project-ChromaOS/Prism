/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * PRISM Phase 0 host benchmark: Unsigned PD + DMA-BUF zero-copy + CDSP latency
 */
#include "prism_probe.h"
#include "remote.h"
#include "rpcmem.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void run_of_bench(remote_handle64 h, int w, int hgt, int search_r, int iters)
{
    size_t y_bytes = (size_t)w * (size_t)hgt;
    int bw = w / 8, bh = hgt / 8;
    size_t mv_elems = (size_t)bw * (size_t)bh * 2;
    size_t mv_bytes = mv_elems * sizeof(int16_t);

    uint8_t *prev_y = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)y_bytes);
    uint8_t *curr_y = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)y_bytes);
    int16_t *out_mv = (int16_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)mv_bytes);
    if (!prev_y || !curr_y || !out_mv) {
        printf("OOM allocating rpcmem for %dx%d\n", w, hgt);
        return;
    }

    /* Synthetic gradient shifted by (dx=4, dy=2) to verify real MV recovery! */
    for (int y = 0; y < hgt; ++y) {
        for (int x = 0; x < w; ++x) {
            prev_y[y * w + x] = (uint8_t)(((x * 7) ^ (y * 13)) + ((x + y) >> 1));
            int sx = x + 4, sy = y + 2;
            if (sx >= w) sx = w - 1;
            if (sy >= hgt) sy = hgt - 1;
            curr_y[y * w + x] = (uint8_t)(((sx * 7) ^ (sy * 13)) + ((sx + sy) >> 1));
        }
    }
    memset(out_mv, 0, mv_bytes);

    int32_t dsp_us = 0;
    int rc = prism_probe_hvx_sad_of(h, prev_y, (int)y_bytes, curr_y, (int)y_bytes, w, hgt, search_r, out_mv, (int)mv_elems, &dsp_us);
    if (rc != 0) {
        printf("OF %dx%d failed rc=0x%x\n", w, hgt, rc);
        goto out;
    }

    double sum_rtt = 0, sum_dsp = 0, min_rtt = 1e18;
    for (int i = 0; i < iters; ++i) {
        double t0 = now_us();
        rc = prism_probe_hvx_sad_of(h, prev_y, (int)y_bytes, curr_y, (int)y_bytes, w, hgt, search_r, out_mv, (int)mv_elems, &dsp_us);
        double dt = now_us() - t0;
        if (rc != 0) { printf("OF iter %d rc=0x%x\n", i, rc); break; }
        sum_rtt += dt;
        sum_dsp += (double)dsp_us;
        if (dt < min_rtt) min_rtt = dt;
    }
    int cx = bw / 2, cy = bh / 2;
    int ci = (cy * bw + cx) * 2;
    printf("[OF %dx%d r=%d] RTT avg=%.2f ms (min=%.2f ms) | DSP=%.2f ms | RPC_overhead=%.2f ms | center MV=(%d,%d) expect (4,2)\n",
           w, hgt, search_r,
           sum_rtt / iters / 1000.0, min_rtt / 1000.0,
           sum_dsp / iters / 1000.0,
           (sum_rtt - sum_dsp) / iters / 1000.0,
           out_mv[ci], out_mv[ci + 1]);

out:
    rpcmem_free(prev_y);
    rpcmem_free(curr_y);
    rpcmem_free(out_mv);
}

int main(void)
{
    struct remote_rpc_control_unsigned_module data;
    memset(&data, 0, sizeof(data));
    data.domain = CDSP_DOMAIN_ID;
    data.enable = 1;
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &data, sizeof(data));
    printf("remote_session_control(UNSIGNED_MODULE, CDSP): rc=%d (0x%x)\n", rc, rc);

    rpcmem_init();

    remote_handle64 h = 0;
    rc = prism_probe_open(prism_probe_URI "&_dom=cdsp", &h);
    if (rc != 0) {
        printf("prism_probe_open FAILED: rc=0x%x\n", rc);
        rpcmem_deinit();
        return 1;
    }
    printf("prism_probe_open OK! handle=0x%llx\n", (unsigned long long)h);

    /* 1. Null ping RTT */
    int32_t out = 0;
    prism_probe_ping(h, 0x12345678, &out);
    printf("ping(0x12345678) = 0x%x (expect 0x%x)\n", (unsigned)out, 0x12345678u ^ 0x50524953u);

    const int N_PING = 200;
    double t0 = now_us();
    for (int i = 0; i < N_PING; ++i) prism_probe_ping(h, i, &out);
    double ping_us = (now_us() - t0) / N_PING;
    printf("[PING] avg RTT = %.1f us (%.3f ms)\n", ping_us, ping_us / 1000.0);

    /* 2. Boost CDSP to TURBO */
    int prc = prism_probe_set_perf(h, 1);
    printf("set_perf(TURBO): rc=%d (0x%x)\n", prc, prc);

    t0 = now_us();
    for (int i = 0; i < N_PING; ++i) prism_probe_ping(h, i, &out);
    ping_us = (now_us() - t0) / N_PING;
    printf("[PING TURBO] avg RTT = %.1f us (%.3f ms)\n", ping_us, ping_us / 1000.0);

    /* 3. Zero-copy DMA-BUF memcpy bandwidth (854x480 NV12 ~= 615 KB, 1 MB test) */
    const int BUF_SZ = 1024 * 1024;
    uint8_t *src = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, BUF_SZ);
    uint8_t *dst = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, BUF_SZ);
    memset(src, 0xA5, BUF_SZ);
    memset(dst, 0x00, BUF_SZ);
    int32_t dsp_us = 0;
    rc = prism_probe_memcpy_bench(h, src, BUF_SZ, dst, BUF_SZ, 1, &dsp_us); /* warmup */
    int match = (memcmp(src, dst, BUF_SZ) == 0);
    t0 = now_us();
    rc = prism_probe_memcpy_bench(h, src, BUF_SZ, dst, BUF_SZ, 100, &dsp_us);
    double total_us = now_us() - t0;
    double gb_s = (100.0 * BUF_SZ * 2.0) / (dsp_us * 1e3); /* read+write in GB/s */
    printf("[MEMCPY 1MBx100] rc=%d verify=%s | RTT=%.2f ms | DSP=%.2f ms | RPC_oh=%.2f ms | RW=%.2f GB/s\n",
           rc, match ? "OK" : "FAIL", total_us / 1000.0, dsp_us / 1000.0, (total_us - dsp_us) / 1000.0, gb_s);
    rpcmem_free(src);
    rpcmem_free(dst);

    /* 4. Real 360p & 480p luma SAD optical flow (scalar CDSP vs HVX next) */
    run_of_bench(h, 640, 360, 8, 10);
    run_of_bench(h, 854, 480, 8, 10);

    prism_probe_set_perf(h, 0);
    prism_probe_close(h);
    rpcmem_deinit();
    return 0;
}
