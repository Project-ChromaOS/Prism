# Project ChromaOS — PRISM

GPU + NPU hybrid temporal super-resolution, multi-frame generation, and neural global-illumination enhancement stack for Qualcomm Adreno 830 & Hexagon V79 CDSP (SM8750) on native ARM64 Linux.

- **Vulkan driver extension (`VK_CHROMA_prism`, ADVK + IR-Next / ChromaVK)**: https://github.com/Project-ChromaOS/Mesa-Chromaos
- **Ultra-lightweight Gen-3 temporal SR (`PRISM K3.1-Nano Preview`, `PRSN v9`, 72.8K FP16, `0.139 MB`, `9.81 GMACs` @ 1080p, 0-drift)**: https://huggingface.co/mycode002/Prism-K3.1-Nano
- **Gen-3 temporal SR (`PRISM K3-Flash`, `PRSN v9`, 151.6K FP16, `0.289 MB`, `19.33 GMACs` @ 1080p)**: https://huggingface.co/mycode002/Prism-K3-Flash
- **Previous temporal neural SR (`Prism K2.5 Temporal-SR`, `PRSN v8`, 368K FP16, 12ch 2×2 HR-SubPixel History)**: https://huggingface.co/mycode002/Prism-K2.5-Temporal-SR
- **Dual-Mode 2×/3×/4× neural MFG (`PRISM-FG K2`, `PRFG v1`, 231K FP16, 9L FlowHead + 11L SynthHead)**: https://huggingface.co/mycode002/Prism-FG-K2
- **Single-frame fast SR (`Prism K2 Flash-400K`, `PRSN v7`, 367K FP16, True 2×2 Sub-Pixel HR)**: https://huggingface.co/mycode002/Prism-K2-Flash-400K
- **Flagship single-frame SR (`Prism K2 Pro-600k`, `PRSN v6`, 593K FP16, True 2×2 Sub-Pixel HR)**: https://huggingface.co/mycode002/Prism-K2-Pro-600K
- **Legacy weight (`PRISM K1 Flash`, `PRSN v5`, 401K FP16)**: https://huggingface.co/mycode002/prism-k1-flash
- **Full legacy archive (`PRSN v3/v4/v5` & `EnhNet v2` INT8)**: https://huggingface.co/mycode002/prism-neural-gi
- **License**: GNU General Public License v3.0 (`GPL-3.0-or-later`)

## Repository Layout

| Path | Description |
| --- | --- |
| `include/vk_chroma_prism.h` | Public C header for the `VK_CHROMA_prism` Vulkan device extension |
| `prismd/` | Async Unix-socket daemon (`prismd`) + 4-thread Hexagon V79 HVX 128B CDSP skeleton (`libprism_npu_skel.so`): optical flow (`cmd=2`), enhancer (`cmd=3`), and `PRISM-NPU-EnhNet v2` INT8 (`cmd=4`, `prism_npu_weights.h`) |
| `npu_probe/` | Minimal FastRPC / Hexagon V79 HVX bring-up probe |
| `tests/prism_smoke.c` | Standalone `VK_CHROMA_prism` Vulkan smoke test |

## Building `prismd` (requires Hexagon SDK 6.7 / FastRPC)

```bash
PRISM_TARGET=user@device ./prismd/build_and_test_prismd.sh
```

No proprietary vendor firmware, QNN binaries, or Android blobs are distributed in this repository.
