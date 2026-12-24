#!/bin/bash
set -euo pipefail

SDK=/opt/hexagon-sdk/6.7.0.0
HT=$SDK/tools/HEXAGON_Tools/21.0.04/Tools
SRC="$(cd "$(dirname "$0")" && pwd)"
TARGET="${PRISM_TARGET:-user@target-device}"
WORK=/var/tmp/prismd_build

rm -rf "$WORK"
mkdir -p "$WORK"
for f in prism_npu.idl prism_npu_imp.c prism_npu_weights.h prismd.c; do
  tr -d '\r' < "$SRC/$f" > "$WORK/$f"
done

echo '=== 1. qaic IDL -> stub/skel ==='
$SDK/ipc/fastrpc/qaic/bin/qaic -mdll \
  -I "$SDK/incs" \
  -I "$SDK/ipc/fastrpc/incs" \
  -I /var/tmp/fastrpc-src/idl \
  -I /var/tmp/fastrpc-src/inc \
  -o "$WORK" \
  "$WORK/prism_npu.idl"

echo '=== 2. Compile 4-thread HVX 128B libprism_npu_skel.so (V79) ==='
$HT/bin/hexagon-clang -mv79 -mhvx -mhvx-length=128B -O3 -fPIC -shared \
  -I "$WORK" \
  -I "$SDK/incs" \
  -I "$SDK/ipc/fastrpc/incs" \
  -I "$SDK/incs/stddef" \
  -I "$SDK/rtos/qurt/computev79/include/qurt" \
  -I "$HT/target/hexagon/include" \
  -o "$WORK/libprism_npu_skel.so" \
  "$WORK/prism_npu_skel.c" \
  "$WORK/prism_npu_imp.c" \
  -Wl,-soname,libprism_npu_skel.so

ls -lh "$WORK/libprism_npu_skel.so"

echo '=== 3. Ship to tablet, compile prismd & benchmark 4-thread HVX! ==='
tar -C "$WORK" -czf /tmp/prismd.tgz prism_npu.h prism_npu_stub.c prismd.c libprism_npu_skel.so
ssh "$TARGET" \
  'rm -rf /var/tmp/prismd && mkdir -p /var/tmp/prismd && tar -C /var/tmp/prismd -xzf -' < /tmp/prismd.tgz

ssh "$TARGET" 'bash -s' <<'EOF'
set -euo pipefail
cd /var/tmp/prismd
gcc -O3 -I. -I/usr/local/include/fastrpc \
  prismd.c prism_npu_stub.c \
  -L/usr/local/lib64 -lcdsprpc -lrt -Wl,-rpath,/usr/local/lib64 \
  -o prismd

# Self-test client verifying 4-thread HVX speedup & MV recovery over /run/prismd.sock
cat > test_client.c <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <sys/socket.h>
#include <sys/un.h>
struct req { uint32_t magic, cmd, w, h, sr, flags; };
struct resp { uint32_t magic; int32_t status; uint32_t dsp_us, rtt_us, fb, cb; };
static double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e3 + ts.tv_nsec*1e-6; }
static int rfull(int fd, void *b, size_t n){ uint8_t *p=b; while(n){ ssize_t r=read(fd,p,n); if(r<=0)return -1; p+=r; n-=r;} return 0; }
static int wfull(int fd, const void *b, size_t n){ const uint8_t *p=b; while(n){ ssize_t w=write(fd,p,n); if(w<=0)return -1; p+=w; n-=w;} return 0; }
static void bench(int fd, uint32_t w, uint32_t h, int iters){
    size_t sz = (size_t)w*h;
    uint8_t *p0 = malloc(sz), *p1 = malloc(sz);
    for(uint32_t y=0;y<h;++y) for(uint32_t x=0;x<w;++x){
        p0[y*w+x] = (uint8_t)(((x*7)^(y*13)) + ((x+y)>>1));
        int sx = x+4, sy = y+2; if(sx>=(int)w)sx=w-1; if(sy>=(int)h)sy=h-1;
        p1[y*w+x] = (uint8_t)(((sx*7)^(sy*13)) + ((sx+sy)>>1));
    }
    int nb = (w/8)*(h/8);
    int16_t *mv = malloc(nb*4); uint8_t *cf = malloc(nb);
    struct req rq = {0x5052534Du, 2, w, h, 8, 1};
    struct resp rs;
    wfull(fd,&rq,sizeof(rq)); wfull(fd,p0,sz);
    rfull(fd,&rs,sizeof(rs)); rfull(fd,mv,rs.fb); rfull(fd,cf,rs.cb);
    rq.flags = 0;
    double s_dsp=0, s_rpc=0, s_tot=0;
    for(int i=0;i<iters;++i){
        double t0 = now_ms();
        wfull(fd,&rq,sizeof(rq)); wfull(fd,p1,sz);
        rfull(fd,&rs,sizeof(rs)); rfull(fd,mv,rs.fb); rfull(fd,cf,rs.cb);
        double dt = now_ms() - t0;
        s_dsp += rs.dsp_us/1000.0; s_rpc += rs.rtt_us/1000.0; s_tot += dt;
    }
    int ci = ((h/16)*(w/8) + (w/16))*2;
    printf("[PRISMD 4T-HVX %ux%u] status=%d DSP=%.2f ms | CDSP_RTT=%.2f ms | Socket_E2E=%.2f ms | MV_q4=(%d,%d) => (%.2f,%.2f) expect (4,2)\n",
           w, h, rs.status, s_dsp/iters, s_rpc/iters, s_tot/iters, mv[ci], mv[ci+1], mv[ci]/16.0, mv[ci+1]/16.0);
    /* Test PRISM-NPU-EnhNet v2 (cmd=4, 24,116 INT8 params) */
    uint8_t *enh = malloc(nb*4);
    struct req erq = {0x5052534Du, 4, w, h, 0, 0};
    double e_dsp=0, e_tot=0;
    for(int i=0;i<iters;++i){
        double t0 = now_ms();
        wfull(fd,&erq,sizeof(erq)); wfull(fd,p0,sz);
        rfull(fd,&rs,sizeof(rs)); if(rs.status==0) rfull(fd,enh,rs.fb);
        e_tot += now_ms() - t0; e_dsp += rs.dsp_us/1000.0;
    }
    int c4 = ((h/16)*(w/8) + (w/16))*4;
    printf("[PRISMD NN-ENH-v2 %ux%u] status=%d DSP=%.2f ms | Socket_E2E=%.2f ms | center RGBA=(%u,%u,%u,%u)\n",
           w, h, rs.status, e_dsp/iters, e_tot/iters, enh[c4], enh[c4+1], enh[c4+2], enh[c4+3]);
    /* Flat image sanity vs textured */
    memset(p0, 90, sz);
    wfull(fd,&erq,sizeof(erq)); wfull(fd,p0,sz);
    rfull(fd,&rs,sizeof(rs)); if(rs.status==0) rfull(fd,enh,rs.fb);
    printf("[PRISMD NN-ENH-v2 flat90 %ux%u] center RGBA=(%u,%u,%u,%u)\n",
           w, h, enh[c4], enh[c4+1], enh[c4+2], enh[c4+3]);
    free(enh);
    free(p0); free(p1); free(mv); free(cf);
}
int main(void){
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un s; memset(&s,0,sizeof(s)); s.sun_family=AF_UNIX; strcpy(s.sun_path,"/tmp/prismd_test.sock");
    if(connect(fd,(struct sockaddr*)&s,sizeof(s))<0){ perror("connect"); return 1; }
    bench(fd, 640, 424, 30);
    bench(fd, 864, 576, 30);
    close(fd); return 0;
}
C
gcc -O3 test_client.c -o test_client
sudo pkill -9 prismd || true
sudo rm -f /tmp/prismd_test.sock /tmp/prismd.log
sudo env PRISMD_SOCKET=/tmp/prismd_test.sock DSP_LIBRARY_PATH='/usr/lib/dsp/cdsp;/var/tmp/prismd' \
  LD_LIBRARY_PATH=/usr/local/lib64 setsid ./prismd </dev/null >/tmp/prismd.log 2>&1 &
sleep 1
timeout 15 ./test_client || echo "CLIENT_TIMEOUT_OR_FAIL=$?"
sudo pkill -TERM prismd || true
sleep 0.5
sudo pkill -9 prismd || true
cat /tmp/prismd.log
EOF
