#!/bin/bash
set -euo pipefail

SDK=/opt/hexagon-sdk/6.7.0.0
HT=$SDK/tools/HEXAGON_Tools/21.0.04/Tools
SRC="$(cd "$(dirname "$0")" && pwd)"
TARGET="${PRISM_TARGET:-user@target-device}"
WORK=/var/tmp/prism_npu_probe

rm -rf "$WORK"
mkdir -p "$WORK"
cp "$SRC"/prism_probe.idl "$SRC"/prism_probe_imp.c "$SRC"/prism_probe_host.c "$WORK/"

echo '=== 1. Generate stubs/skels with qaic ==='
$SDK/ipc/fastrpc/qaic/bin/qaic -mdll \
  -I "$SDK/incs" \
  -I "$SDK/ipc/fastrpc/incs" \
  -I /var/tmp/fastrpc-src/idl \
  -I /var/tmp/fastrpc-src/inc \
  -o "$WORK" \
  "$WORK/prism_probe.idl"
ls -la "$WORK"

echo '=== 2. Compile libprism_probe_skel.so for Hexagon V79 (-mv79 -mhvx) ==='
$HT/bin/hexagon-clang -mv79 -mhvx -mhvx-length=128B -O3 -fPIC -shared \
  -I "$WORK" \
  -I "$SDK/incs" \
  -I "$SDK/ipc/fastrpc/incs" \
  -I "$SDK/incs/stddef" \
  -I "$HT/target/hexagon/include" \
  -o "$WORK/libprism_probe_skel.so" \
  "$WORK/prism_probe_skel.c" \
  "$WORK/prism_probe_imp.c" \
  -Wl,-soname,libprism_probe_skel.so \
  -Wl,--no-undefined -lc -lgcc || \
$HT/bin/hexagon-clang -mv79 -mhvx -mhvx-length=128B -O3 -fPIC -shared \
  -I "$WORK" \
  -I "$SDK/incs" \
  -I "$SDK/ipc/fastrpc/incs" \
  -I "$SDK/incs/stddef" \
  -I "$HT/target/hexagon/include" \
  -o "$WORK/libprism_probe_skel.so" \
  "$WORK/prism_probe_skel.c" \
  "$WORK/prism_probe_imp.c" \
  -Wl,-soname,libprism_probe_skel.so

ls -lh "$WORK/libprism_probe_skel.so"

echo '=== 3. Ship to tablet, build host, and run on SM8750 CDSP! ==='
tar -C "$WORK" -czf /tmp/prism_npu_probe.tgz prism_probe.h prism_probe_stub.c prism_probe_host.c libprism_probe_skel.so
ssh "$TARGET" \
  'rm -rf /var/tmp/prism_npu_probe && mkdir -p /var/tmp/prism_npu_probe && tar -C /var/tmp/prism_npu_probe -xzf -' < /tmp/prism_npu_probe.tgz

ssh "$TARGET" 'bash -s' <<'EOF'
set -euo pipefail
cd /var/tmp/prism_npu_probe
gcc -O3 -I. -I/usr/local/include/fastrpc \
  prism_probe_host.c prism_probe_stub.c \
  -L/usr/local/lib64 -lcdsprpc -lrt -Wl,-rpath,/usr/local/lib64 \
  -o prism_probe_host
echo '=== RUNNING ON SM8750 HEXAGON V79 CDSP ==='
sudo env DSP_LIBRARY_PATH='/usr/lib/dsp/cdsp;/var/tmp/prism_npu_probe' \
  LD_LIBRARY_PATH=/usr/local/lib64 \
  timeout 30 ./prism_probe_host
EOF
