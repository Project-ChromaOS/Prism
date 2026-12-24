/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * prismd: Standalone Hexagon V79 HVX NPU daemon for ChromaVK VK_CHROMA_prism.
 * Listens on /run/prismd.sock (overridable via PRISMD_SOCKET).
 * Receives DMA-BUF / memfd descriptors via SCM_RIGHTS or raw inline frames,
 * executes 4-thread HVX 128B optical flow on SM8750 CDSP in Unsigned PD mode.
 */
#include "prism_npu.h"
#include "remote.h"
#include "rpcmem.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <time.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>

#define PRISM_MAGIC 0x5052534Du /* "PRSM" */

struct prism_ipc_req {
    uint32_t magic;
    uint32_t cmd;      /* 1=ping, 2=flow_y */
    uint32_t width;
    uint32_t height;
    uint32_t search_r;
    uint32_t flags;
};

struct prism_ipc_resp {
    uint32_t magic;
    int32_t  status;
    uint32_t dsp_us;
    uint32_t rtt_us;
    uint32_t flow_bytes;
    uint32_t conf_bytes;
};

static volatile int g_running = 1;
static void on_sig(int sig) { (void)sig; g_running = 0; }

static uint64_t now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static int read_full(int fd, void *buf, size_t n)
{
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r <= 0) return -1;
        p += r; n -= (size_t)r;
    }
    return 0;
}

static int write_full(int fd, const void *buf, size_t n)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return -1;
        p += w; n -= (size_t)w;
    }
    return 0;
}

int main(void)
{
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, SIG_IGN);

    const char *sock_path = getenv("PRISMD_SOCKET");
    if (!sock_path || !*sock_path) sock_path = "/run/prismd.sock";

    struct remote_rpc_control_unsigned_module data;
    memset(&data, 0, sizeof(data));
    data.domain = CDSP_DOMAIN_ID;
    data.enable = 1;
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &data, sizeof(data));
    if (rc != 0) {
        fprintf(stderr, "[prismd] WARNING: UNSIGNED_MODULE rc=0x%x\n", rc);
    }

    rpcmem_init();
    remote_handle64 h = 0;
    rc = prism_npu_open(prism_npu_URI "&_dom=cdsp", &h);
    if (rc != 0) {
        fprintf(stderr, "[prismd] prism_npu_open failed: rc=0x%x\n", rc);
        rpcmem_deinit();
        return 1;
    }

    int32_t pong = 0;
    prism_npu_ping(h, 0x1234, &pong);
    fprintf(stderr, "[prismd] Hexagon V79 CDSP ready! handle=0x%llx ping=0x%x\n",
            (unsigned long long)h, (unsigned)pong);

    /* Reusable zero-copy DMA-BUF buffers (up to 1280x720 luma) */
    const int MAX_Y = 1280 * 720;
    const int MAX_BLK = (1280 / 8) * (720 / 8);
    uint8_t *prev_y = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_Y);
    uint8_t *curr_y = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_Y);
    int16_t *out_mv = (int16_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_BLK * 4);
    uint8_t *out_cf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_BLK);
    uint8_t *out_enh = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_BLK * 4);
    if (!prev_y || !curr_y || !out_mv || !out_cf || !out_enh) {
        fprintf(stderr, "[prismd] rpcmem_alloc failed\n");
        return 1;
    }

    unlink(sock_path);
    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    snprintf(sun.sun_path, sizeof(sun.sun_path), "%s", sock_path);
    if (bind(lfd, (struct sockaddr *)&sun, sizeof(sun)) < 0) {
        perror("[prismd] bind");
        return 1;
    }
    chmod(sock_path, 0666);
    listen(lfd, 8);
    fprintf(stderr, "[prismd] Listening on %s\n", sock_path);

    uint64_t frames_served = 0;
    while (g_running) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int has_prev = 0;
        while (g_running) {
            struct prism_ipc_req req;
            if (read_full(cfd, &req, sizeof(req)) != 0) break;
            if (req.magic != PRISM_MAGIC) break;

            struct prism_ipc_resp resp = { .magic = PRISM_MAGIC };
            if (req.cmd == 1) {
                uint64_t t0 = now_us();
                int32_t out = 0;
                resp.status = prism_npu_ping(h, (int32_t)req.flags, &out);
                resp.dsp_us = (uint32_t)(now_us() - t0);
                resp.rtt_us = resp.dsp_us;
                write_full(cfd, &resp, sizeof(resp));
            } else if (req.cmd == 2) {
                size_t y_sz = (size_t)req.width * (size_t)req.height;
                if (y_sz == 0 || y_sz > (size_t)MAX_Y) {
                    resp.status = -1;
                    write_full(cfd, &resp, sizeof(resp));
                    continue;
                }
                if (read_full(cfd, curr_y, y_sz) != 0) break;
                int bw = (int)req.width / 8, bh = (int)req.height / 8;
                int nb = bw * bh;
                int32_t dsp_us = 0;
                uint64_t t0 = now_us();
                if (!has_prev || (req.flags & 1u)) {
                    memset(out_mv, 0, (size_t)nb * 4);
                    memset(out_cf, 255, (size_t)nb);
                    resp.status = 0;
                } else {
                    resp.status = prism_npu_flow_hvx(h, prev_y, (int)y_sz, curr_y, (int)y_sz,
                                                     (int)req.width, (int)req.height,
                                                     req.search_r ? (int)req.search_r : 8,
                                                     out_mv, nb * 2, out_cf, nb, &dsp_us);
                }
                uint64_t dt = now_us() - t0;
                resp.dsp_us = (uint32_t)dsp_us;
                resp.rtt_us = (uint32_t)dt;
                resp.flow_bytes = (uint32_t)(nb * 4);
                resp.conf_bytes = (uint32_t)nb;
                if (write_full(cfd, &resp, sizeof(resp)) != 0) break;
                if (write_full(cfd, out_mv, resp.flow_bytes) != 0) break;
                if (write_full(cfd, out_cf, resp.conf_bytes) != 0) break;
                memcpy(prev_y, curr_y, y_sz);
                has_prev = 1;
                frames_served++;
                if ((frames_served % 60) == 1) {
                    fprintf(stderr, "[prismd] flow frame=%llu %ux%u DSP=%u us RTT=%u us\n",
                            (unsigned long long)frames_served, req.width, req.height,
                            resp.dsp_us, resp.rtt_us);
                }
            } else if (req.cmd == 3 || req.cmd == 4) {
                size_t y_sz = (size_t)req.width * (size_t)req.height;
                if (y_sz == 0 || y_sz > (size_t)MAX_Y) {
                    resp.status = -1;
                    write_full(cfd, &resp, sizeof(resp));
                    continue;
                }
                if (read_full(cfd, curr_y, y_sz) != 0) break;
                int bw = (int)req.width / 8, bh = (int)req.height / 8;
                int nb = bw * bh;
                int32_t dsp_us = 0;
                uint64_t t0 = now_us();
                if (req.cmd == 4) {
                    resp.status = prism_npu_nn_enh_hvx(h, curr_y, (int)y_sz,
                                                       (int)req.width, (int)req.height,
                                                       out_enh, nb * 4, &dsp_us);
                } else {
                    resp.status = prism_npu_enhance_hvx(h, curr_y, (int)y_sz,
                                                        (int)req.width, (int)req.height,
                                                        out_enh, nb * 4, &dsp_us);
                }
                uint64_t dt = now_us() - t0;
                resp.dsp_us = (uint32_t)dsp_us;
                resp.rtt_us = (uint32_t)dt;
                resp.flow_bytes = (uint32_t)(nb * 4);
                resp.conf_bytes = 0;
                if (write_full(cfd, &resp, sizeof(resp)) != 0) break;
                if (resp.status == 0 && write_full(cfd, out_enh, resp.flow_bytes) != 0) break;
                frames_served++;
                if ((frames_served % 60) == 1) {
                    fprintf(stderr, "[prismd] %s frame=%llu %ux%u DSP=%u us RTT=%u us\n",
                            req.cmd == 4 ? "nn_enh" : "enh",
                            (unsigned long long)frames_served, req.width, req.height,
                            resp.dsp_us, resp.rtt_us);
                }
            } else {
                resp.status = -2;
                write_full(cfd, &resp, sizeof(resp));
            }
        }
        close(cfd);
    }

    close(lfd);
    unlink(sock_path);
    rpcmem_free(prev_y); rpcmem_free(curr_y); rpcmem_free(out_mv); rpcmem_free(out_cf); rpcmem_free(out_enh);
    prism_npu_close(h);
    rpcmem_deinit();
    return 0;
}
