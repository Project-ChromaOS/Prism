/*
 * Copyright (C) 2026 Project ChromaOS Contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Standalone VK_CHROMA_prism verifier & benchmark:
 *   - Verifies VK_CHROMA_prism extension & all 4 entry points
 *   - Runs 360p->900p (2.50x) and 480p->1080p (2.25x) TSR (Track A+ & Track B)
 *   - Runs 2x Frame Generation (GENERATE_FRAME_BIT)
 *   - Reports GPU pass ms (timestamps) & PSNR (dB) vs ground-truth reference
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <vulkan/vulkan.h>
#include "../include/vk_chroma_prism.h"

static float halton(uint32_t i, uint32_t b)
{
    float f = 1.0f, r = 0.0f;
    while (i > 0) { f /= (float)b; r += f * (float)(i % b); i /= b; }
    return r - 0.5f;
}

static uint8_t u8(float v) { int x = (int)lroundf(v * 255.0f); return (uint8_t)(x < 0 ? 0 : x > 255 ? 255 : x); }

/* High-frequency sub-pixel test pattern with uniform panning velocity (vx, vy in UV/frame) */
static void eval_scene(float u, float v, float shift_u, float shift_v, float out_rgb[3])
{
    float su = u - shift_u;
    float sv = v - shift_v;
    float dx = su - 0.5f, dy = sv - 0.5f;
    float r = sqrtf(dx * dx * 2.5f + dy * dy);
    float rings = 0.5f + 0.5f * sinf(r * 190.0f);
    float diag = (sinf(su * 160.0f + sv * 110.0f) > 0.0f) ? 0.9f : 0.15f;
    float grid = ((((int)floorf(su * 64.0f)) ^ ((int)floorf(sv * 36.0f))) & 1) ? 0.85f : 0.12f;
    float bars = 0.5f + 0.5f * sinf(su * 380.0f);
    float val = (r < 0.22f) ? rings : ((su > 0.65f) ? bars : ((sv < 0.35f) ? diag : grid));
    out_rgb[0] = 0.08f + 0.86f * val * (0.65f + 0.35f * u);
    out_rgb[1] = 0.10f + 0.82f * val * (0.45f + 0.55f * (1.0f - v));
    out_rgb[2] = 0.14f + 0.80f * (0.35f + 0.65f * val) * (0.4f + 0.6f * v);
}

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags flags)
{
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags)
            return i;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if (bits & (1u << i)) return i;
    return 0;
}

typedef struct Img { VkImage img; VkDeviceMemory mem; VkImageView view; uint32_t w, h; VkFormat fmt; } Img;
typedef struct Buf { VkBuffer buf; VkDeviceMemory mem; void *map; VkDeviceSize sz; } Buf;

static Img mk_img(VkDevice dev, VkPhysicalDevice pd, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage)
{
    Img o = {0};
    o.w = w; o.h = h; o.fmt = fmt;
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {w, h, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(dev, &ici, NULL, &o.img) != VK_SUCCESS) { fprintf(stderr, "vkCreateImage fail\n"); exit(1); }
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, o.img, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    vkAllocateMemory(dev, &mai, NULL, &o.mem);
    vkBindImageMemory(dev, o.img, o.mem, 0);
    VkImageViewCreateInfo iv = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = o.img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCreateImageView(dev, &iv, NULL, &o.view);
    return o;
}

static Buf mk_buf(VkDevice dev, VkPhysicalDevice pd, VkDeviceSize sz, VkBufferUsageFlags usage)
{
    Buf b = {0}; b.sz = sz;
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    vkCreateBuffer(dev, &bci, NULL, &b.buf);
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
        .memoryTypeIndex = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    vkAllocateMemory(dev, &mai, NULL, &b.mem);
    vkBindBufferMemory(dev, b.buf, b.mem, 0);
    vkMapMemory(dev, b.mem, 0, sz, 0, &b.map);
    return b;
}

static void barrier_img(VkCommandBuffer cb, VkImage img, VkImageLayout ol, VkImageLayout nl, VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds)
{
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = sa, .dstAccessMask = da, .oldLayout = ol, .newLayout = nl,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cb, ss, ds, 0, 0, NULL, 0, NULL, 1, &b);
}

static void fill_mv_buf(float *p, uint32_t w, uint32_t h, float mv_u, float mv_v)
{
    for (uint32_t i = 0; i < w * h; ++i) { p[i * 2 + 0] = mv_u; p[i * 2 + 1] = mv_v; }
}

static void fill_src_buf(uint8_t *p, uint32_t w, uint32_t h, float shift_u, float shift_v, float jx, float jy)
{
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float u = ((float)x + 0.5f + jx) / (float)w;
            float v = ((float)y + 0.5f + jy) / (float)h;
            float rgb[3];
            eval_scene(u, v, shift_u, shift_v, rgb);
            size_t o = ((size_t)y * w + x) * 4;
            p[o+0] = u8(rgb[0]); p[o+1] = u8(rgb[1]); p[o+2] = u8(rgb[2]); p[o+3] = 255;
        }
    }
}

static double calc_psnr_vs_gt(const uint8_t *img, uint32_t w, uint32_t h, float shift_u, float shift_v)
{
    double mse = 0.0;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float u = ((float)x + 0.5f) / (float)w;
            float v = ((float)y + 0.5f) / (float)h;
            float gt[3];
            eval_scene(u, v, shift_u, shift_v, gt);
            size_t o = ((size_t)y * w + x) * 4;
            for (int c = 0; c < 3; ++c) {
                double d = (double)img[o + c] - (double)u8(gt[c]);
                mse += d * d;
            }
        }
    }
    mse /= (double)w * (double)h * 3.0;
    return mse > 1e-12 ? 10.0 * log10(255.0 * 255.0 / mse) : 99.99;
}

static double calc_bilinear_psnr(const uint8_t *src, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh, float shift_u, float shift_v)
{
    double mse = 0.0;
    for (uint32_t y = 0; y < dh; ++y) {
        for (uint32_t x = 0; x < dw; ++x) {
            float fx = ((float)x + 0.5f) * (float)sw / (float)dw - 0.5f;
            float fy = ((float)y + 0.5f) * (float)sh / (float)dh - 0.5f;
            int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
            float tx = fx - x0, ty = fy - y0;
            if (x0 < 0) { x0 = 0; tx = 0; } if (x0 >= (int)sw - 1) { x0 = sw - 2; tx = 1; }
            if (y0 < 0) { y0 = 0; ty = 0; } if (y0 >= (int)sh - 1) { y0 = sh - 2; ty = 1; }
            float gt[3]; eval_scene(((float)x + 0.5f)/dw, ((float)y + 0.5f)/dh, shift_u, shift_v, gt);
            for (int c = 0; c < 3; ++c) {
                float p00 = src[((size_t)y0 * sw + x0) * 4 + c];
                float p10 = src[((size_t)y0 * sw + x0 + 1) * 4 + c];
                float p01 = src[((size_t)(y0 + 1) * sw + x0) * 4 + c];
                float p11 = src[((size_t)(y0 + 1) * sw + x0 + 1) * 4 + c];
                float v = (p00*(1-tx) + p10*tx)*(1-ty) + (p01*(1-tx) + p11*tx)*ty;
                double d = (double)v - (double)u8(gt[c]);
                mse += d * d;
            }
        }
    }
    mse /= (double)dw * (double)dh * 3.0;
    return mse > 1e-12 ? 10.0 * log10(255.0 * 255.0 / mse) : 99.99;
}

static void save_ppm(const char *path, const uint8_t *rgba, uint32_t w, uint32_t h)
{
    FILE *f = fopen(path, "wb"); if (!f) return;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    for (uint32_t i = 0; i < w * h; ++i) { fwrite(rgba + i * 4, 1, 3, f); }
    fclose(f);
}

static void run_case(VkDevice dev, VkPhysicalDevice pd, VkQueue q, VkCommandPool cp, VkQueryPool qp, float tsPeriodNs,
                     PFN_vkCreatePrismSessionCHROMA pCreate,
                     PFN_vkDestroyPrismSessionCHROMA pDestroy,
                     PFN_vkCmdPrismExecuteCHROMA pExec,
                     PFN_vkGetPrismStatusCHROMA pStatus,
                     const char *label, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh, int use_mv, int nframes)
{
    VkImageUsageFlags src_u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageUsageFlags dst_u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    Img src = mk_img(dev, pd, sw, sh, VK_FORMAT_R8G8B8A8_UNORM, src_u);
    Img mv  = mk_img(dev, pd, sw, sh, VK_FORMAT_R32G32_SFLOAT, src_u);
    Img dst = mk_img(dev, pd, dw, dh, VK_FORMAT_R8G8B8A8_UNORM, dst_u);
    Img fg  = mk_img(dev, pd, dw, dh, VK_FORMAT_R8G8B8A8_UNORM, dst_u);
    Buf srcB = mk_buf(dev, pd, (VkDeviceSize)sw * sh * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buf mvB  = mk_buf(dev, pd, (VkDeviceSize)sw * sh * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buf dstB = mk_buf(dev, pd, (VkDeviceSize)dw * dh * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf fgB  = mk_buf(dev, pd, (VkDeviceSize)dw * dh * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    VkPrismCreateInfoCHROMA ci = {
        .sType = VK_STRUCTURE_TYPE_PRISM_CREATE_INFO_CHROMA,
        .mode = VK_PRISM_MODE_CUSTOM_CHROMA,
        .maxSrcExtent = {sw, sh}, .maxDstExtent = {dw, dh}, .dstFormat = VK_FORMAT_R8G8B8A8_UNORM,
    };
    VkPrismSessionCHROMA sess = 0;
    VkResult r = pCreate(dev, &ci, &sess);
    if (r != VK_SUCCESS) { printf("[%s] create failed %d\n", label, r); return; }

    const float vx = 0.0025f, vy = 0.0012f; /* panning velocity per frame */
    fill_mv_buf((float *)mvB.map, sw, sh, -vx, -vy); /* curr -> prev */

    VkCommandBufferAllocateInfo cba = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb; vkAllocateCommandBuffers(dev, &cba, &cb);
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fen; vkCreateFence(dev, &fci, NULL, &fen);

    double sum_tsr_ms = 0, sum_fg_ms = 0;
    float last_su = 0, last_sv = 0, last_jx = 0, last_jy = 0;
    for (int f = 0; f < nframes; ++f) {
        float su = (float)f * vx, sv = (float)f * vy;
        float jx = use_mv ? halton((uint32_t)(f % 8 + 1), 2) : 0.0f;
        float jy = use_mv ? halton((uint32_t)(f % 8 + 1), 3) : 0.0f;
        fill_src_buf((uint8_t *)srcB.map, sw, sh, su, sv, jx, jy);
        last_su = su; last_sv = sv; last_jx = jx; last_jy = jy;

        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cb, &bi);
        vkCmdResetQueryPool(cb, qp, 0, 4);

        barrier_img(cb, src.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy reg = { .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {sw, sh, 1} };
        vkCmdCopyBufferToImage(cb, srcB.buf, src.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        barrier_img(cb, src.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        if (f == 0) {
            barrier_img(cb, mv.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            vkCmdCopyBufferToImage(cb, mvB.buf, mv.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
            barrier_img(cb, mv.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        barrier_img(cb, dst.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
        VkPrismExecuteInfoCHROMA ei = {
            .sType = VK_STRUCTURE_TYPE_PRISM_EXECUTE_INFO_CHROMA,
            .srcColorView = src.view, .dstColorView = dst.view,
            .motionVectorView = use_mv ? mv.view : VK_NULL_HANDLE,
            .srcExtent = {sw, sh}, .dstExtent = {dw, dh},
            .jitterOffsetX = jx, .jitterOffsetY = jy,
            .mvScaleX = 1.0f, .mvScaleY = 1.0f,
            .sharpness = 0.35f,
            .flags = (use_mv ? VK_PRISM_FLAG_USE_MOTION_VECTORS_BIT_CHROMA : 0u) | (f == 0 ? VK_PRISM_FLAG_RESET_HISTORY_BIT_CHROMA : 0u),
        };
        pExec(cb, sess, &ei);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);

        if (f == nframes - 1) {
            barrier_img(cb, fg.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 2);
            VkPrismExecuteInfoCHROMA fei = ei;
            fei.dstColorView = fg.view;
            fei.interpAlpha = 0.5f;
            fei.flags = (use_mv ? VK_PRISM_FLAG_USE_MOTION_VECTORS_BIT_CHROMA : 0u) | VK_PRISM_FLAG_GENERATE_FRAME_BIT_CHROMA;
            pExec(cb, sess, &fei);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 3);

            barrier_img(cb, dst.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            barrier_img(cb, fg.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy dreg = { .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {dw, dh, 1} };
            vkCmdCopyImageToBuffer(cb, dst.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstB.buf, 1, &dreg);
            vkCmdCopyImageToBuffer(cb, fg.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, fgB.buf, 1, &dreg);
        }

        vkEndCommandBuffer(cb);
        vkResetFences(dev, 1, &fen);
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
        vkQueueSubmit(q, 1, &si, fen);
        vkWaitForFences(dev, 1, &fen, VK_TRUE, UINT64_MAX);

        uint64_t ts[4] = {0};
        vkGetQueryPoolResults(dev, qp, 0, (f == nframes - 1) ? 4 : 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (f >= 4) sum_tsr_ms += (double)(ts[1] - ts[0]) * tsPeriodNs * 1e-6;
        if (f == nframes - 1) sum_fg_ms = (double)(ts[3] - ts[2]) * tsPeriodNs * 1e-6;
    }

    double bilin_psnr = calc_bilinear_psnr((const uint8_t *)srcB.map, sw, sh, dw, dh, last_su, last_sv);
    double prism_psnr = calc_psnr_vs_gt((const uint8_t *)dstB.map, dw, dh, last_su, last_sv);
    double fg_psnr = calc_psnr_vs_gt((const uint8_t *)fgB.map, dw, dh, last_su - vx * 0.5f, last_sv - vy * 0.5f);
    VkPrismStatusCHROMA st = { .sType = VK_STRUCTURE_TYPE_PRISM_STATUS_CHROMA };
    pStatus(dev, sess, &st);

    printf("[%-22s] %ux%u -> %ux%u | TSR=%.2f ms | FG=%.2f ms | Bilin=%.2f dB | PRISM=%.2f dB (%+.2f dB) | FG_0.5=%.2f dB | exec=%llu gen=%llu\n",
           label, sw, sh, dw, dh,
           sum_tsr_ms / (nframes - 4), sum_fg_ms,
           bilin_psnr, prism_psnr, prism_psnr - bilin_psnr, fg_psnr,
           (unsigned long long)st.framesExecuted, (unsigned long long)st.framesGenerated);
    (void)last_jx; (void)last_jy;

    char fn[128];
    snprintf(fn, sizeof(fn), "/tmp/prism_%s.ppm", label);
    save_ppm(fn, (const uint8_t *)dstB.map, dw, dh);

    pDestroy(dev, sess);
    vkDestroyFence(dev, fen, NULL);
    vkFreeCommandBuffers(dev, cp, 1, &cb);
    vkDestroyBuffer(dev, srcB.buf, NULL); vkFreeMemory(dev, srcB.mem, NULL);
    vkDestroyBuffer(dev, mvB.buf, NULL);  vkFreeMemory(dev, mvB.mem, NULL);
    vkDestroyBuffer(dev, dstB.buf, NULL); vkFreeMemory(dev, dstB.mem, NULL);
    vkDestroyBuffer(dev, fgB.buf, NULL);  vkFreeMemory(dev, fgB.mem, NULL);
    vkDestroyImageView(dev, src.view, NULL); vkDestroyImage(dev, src.img, NULL); vkFreeMemory(dev, src.mem, NULL);
    vkDestroyImageView(dev, mv.view, NULL);  vkDestroyImage(dev, mv.img, NULL);  vkFreeMemory(dev, mv.mem, NULL);
    vkDestroyImageView(dev, dst.view, NULL); vkDestroyImage(dev, dst.img, NULL); vkFreeMemory(dev, dst.mem, NULL);
    vkDestroyImageView(dev, fg.view, NULL);  vkDestroyImage(dev, fg.img, NULL);  vkFreeMemory(dev, fg.mem, NULL);
}

int main(void)
{
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { fprintf(stderr, "vkCreateInstance fail\n"); return 1; }

    uint32_t pc = 0; vkEnumeratePhysicalDevices(inst, &pc, NULL);
    VkPhysicalDevice pd; pc = 1; vkEnumeratePhysicalDevices(inst, &pc, &pd);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    printf("GPU: %s | driver=%u.%u.%u\n", props.deviceName, VK_VERSION_MAJOR(props.driverVersion), VK_VERSION_MINOR(props.driverVersion), VK_VERSION_PATCH(props.driverVersion));

    uint32_t ec = 0; vkEnumerateDeviceExtensionProperties(pd, NULL, &ec, NULL);
    VkExtensionProperties *exts = calloc(ec, sizeof(*exts));
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ec, exts);
    int has_prism = 0;
    for (uint32_t i = 0; i < ec; ++i)
        if (!strcmp(exts[i].extensionName, VK_CHROMA_PRISM_EXTENSION_NAME)) has_prism = 1;
    printf("VK_CHROMA_prism supported: %s\n", has_prism ? "YES" : "NO");
    if (!has_prism) return 1;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &prio };
    const char *en[] = { VK_CHROMA_PRISM_EXTENSION_NAME };
    VkPhysicalDeviceSynchronization2Features s2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, .synchronization2 = VK_TRUE };
    VkPhysicalDeviceFeatures f = { .shaderStorageImageWriteWithoutFormat = VK_TRUE };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &s2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .enabledExtensionCount = 1, .ppEnabledExtensionNames = en, .pEnabledFeatures = &f };
    VkDevice dev;
    if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice fail\n"); return 1; }

    PFN_vkCreatePrismSessionCHROMA pCreate = (PFN_vkCreatePrismSessionCHROMA)vkGetDeviceProcAddr(dev, "vkCreatePrismSessionCHROMA");
    PFN_vkDestroyPrismSessionCHROMA pDestroy = (PFN_vkDestroyPrismSessionCHROMA)vkGetDeviceProcAddr(dev, "vkDestroyPrismSessionCHROMA");
    PFN_vkCmdPrismExecuteCHROMA pExec = (PFN_vkCmdPrismExecuteCHROMA)vkGetDeviceProcAddr(dev, "vkCmdPrismExecuteCHROMA");
    PFN_vkGetPrismStatusCHROMA pStatus = (PFN_vkGetPrismStatusCHROMA)vkGetDeviceProcAddr(dev, "vkGetPrismStatusCHROMA");
    printf("ProcAddrs: create=%p destroy=%p exec=%p status=%p\n", (void*)pCreate, (void*)pDestroy, (void*)pExec, (void*)pStatus);
    if (!pCreate || !pDestroy || !pExec || !pStatus) return 1;

    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = 0 };
    VkCommandPool cp; vkCreateCommandPool(dev, &cpci, NULL, &cp);
    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 4 };
    VkQueryPool qp; vkCreateQueryPool(dev, &qpci, NULL, &qp);

    run_case(dev, pd, q, cp, qp, props.limits.timestampPeriod, pCreate, pDestroy, pExec, pStatus, "360p_900p_TrackA_OF",  640, 360, 1600, 900,  0, 32);
    run_case(dev, pd, q, cp, qp, props.limits.timestampPeriod, pCreate, pDestroy, pExec, pStatus, "360p_900p_TrackB_MV",  640, 360, 1600, 900,  1, 32);
    run_case(dev, pd, q, cp, qp, props.limits.timestampPeriod, pCreate, pDestroy, pExec, pStatus, "480p_1080p_TrackA_OF", 854, 480, 1920, 1080, 0, 32);
    run_case(dev, pd, q, cp, qp, props.limits.timestampPeriod, pCreate, pDestroy, pExec, pStatus, "480p_1080p_TrackB_MV", 854, 480, 1920, 1080, 1, 32);

    vkDestroyQueryPool(dev, qp, NULL);
    vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
