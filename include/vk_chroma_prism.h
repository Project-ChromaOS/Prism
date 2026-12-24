/*
 * Copyright (C) 2026 Project ChromaOS Contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Public header for the VK_CHROMA_prism device extension (ChromaVK / Adreno 830).
 * Provides NS2-style aggressive temporal super-resolution (360p->900p, 480p->1080p,
 * 540p->1080p, 720p->1440p) and multi-frame generation (2x/3x/4x).
 */
#ifndef VK_CHROMA_PRISM_H
#define VK_CHROMA_PRISM_H

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VK_CHROMA_PRISM_SPEC_VERSION      1
#define VK_CHROMA_PRISM_EXTENSION_NAME    "VK_CHROMA_prism"

#define VK_STRUCTURE_TYPE_PRISM_CREATE_INFO_CHROMA   ((VkStructureType)1000739000)
#define VK_STRUCTURE_TYPE_PRISM_EXECUTE_INFO_CHROMA  ((VkStructureType)1000739001)
#define VK_STRUCTURE_TYPE_PRISM_STATUS_CHROMA        ((VkStructureType)1000739002)

typedef uint64_t VkPrismSessionCHROMA;

typedef enum VkPrismModeCHROMA {
    VK_PRISM_MODE_OFF_CHROMA             = 0,
    VK_PRISM_MODE_ULTRA_PERF_900P_CHROMA = 1, /* 640x360  -> 1600x900  (2.50x, 16:9) */
    VK_PRISM_MODE_NS2_1080P_CHROMA       = 2, /* 854x480  -> 1920x1080 (2.25x, 16:9) */
    VK_PRISM_MODE_PERF_1080P_CHROMA      = 3, /* 960x540  -> 1920x1080 (2.00x, 16:9) */
    VK_PRISM_MODE_BALANCED_1440P_CHROMA  = 4, /* 1280x720 -> 2560x1440 (2.00x, 16:9) */
    VK_PRISM_MODE_CUSTOM_CHROMA          = 5,
    /* Xiaomi Pad 8 Pro tablet-native 3:2 (panel 3200x2136, ~1.498:1) presets */
    VK_PRISM_MODE_TAB_ULTRA_1068P_CHROMA = 6, /* 640x424   -> 1600x1068 (2.50x, 1/2 native) */
    VK_PRISM_MODE_TAB_PERF_1068P_CHROMA  = 7, /* 800x536   -> 1600x1068 (2.00x, 1/2 native) */
    VK_PRISM_MODE_TAB_NS2_1280P_CHROMA   = 8, /* 864x576   -> 1920x1280 (2.22x, exact 3:2) */
    VK_PRISM_MODE_TAB_BAL_2136P_CHROMA   = 9, /* 1280x856  -> 3200x2136 (2.50x, full native) */
    VK_PRISM_MODE_TAB_ULTRA_2136P_CHROMA = 10,/* 1064x712  -> 3200x2136 (3.00x, full native) */
    VK_PRISM_MODE_MAX_ENUM_CHROMA        = 0x7FFFFFFF
} VkPrismModeCHROMA;

typedef enum VkPrismFlagBitsCHROMA {
    VK_PRISM_FLAG_USE_DEPTH_BIT_CHROMA          = 1u << 0,
    VK_PRISM_FLAG_USE_MOTION_VECTORS_BIT_CHROMA = 1u << 1,
    VK_PRISM_FLAG_RESET_HISTORY_BIT_CHROMA      = 1u << 2,
    VK_PRISM_FLAG_HUDLESS_BIT_CHROMA            = 1u << 3,
    VK_PRISM_FLAG_MV_IN_PIXELS_BIT_CHROMA       = 1u << 4,
    VK_PRISM_FLAG_USE_NPU_BIT_CHROMA            = 1u << 5,
    VK_PRISM_FLAG_GENERATE_FRAME_BIT_CHROMA     = 1u << 6,
    VK_PRISM_FLAG_MV_FLIP_Y_BIT_CHROMA          = 1u << 7,
    VK_PRISM_FLAG_ENHANCE_BIT_CHROMA            = 1u << 8,
    VK_PRISM_FLAG_NN_SR_BIT_CHROMA              = 1u << 9,
    VK_PRISM_FLAG_NN_ENH_BIT_CHROMA             = 1u << 10,
} VkPrismFlagBitsCHROMA;

typedef struct VkPrismCreateInfoCHROMA {
    VkStructureType sType;
    const void     *pNext;
    uint32_t        mode;
    uint32_t        flags;
    VkExtent2D      maxSrcExtent;
    VkExtent2D      maxDstExtent;
    VkFormat        dstFormat;
} VkPrismCreateInfoCHROMA;

typedef struct VkPrismExecuteInfoCHROMA {
    VkStructureType sType;
    const void     *pNext;
    VkImageView     srcColorView;
    VkImageView     dstColorView;
    VkImageView     depthView;         /* Optional (USE_DEPTH_BIT) */
    VkImageView     motionVectorView;  /* Optional (USE_MOTION_VECTORS_BIT) */
    VkImageView     hudlessView;       /* Optional (HUDLESS_BIT) */
    VkExtent2D      srcExtent;
    VkExtent2D      dstExtent;
    float           jitterOffsetX;     /* Input pixel units [-0.5, 0.5] */
    float           jitterOffsetY;
    float           mvScaleX;          /* Scale to map MV sample to input UV delta (curr -> prev) */
    float           mvScaleY;
    float           sharpness;         /* 0.0 .. 1.0 */
    float           interpAlpha;       /* 0.0 .. 1.0 for GENERATE_FRAME_BIT (0.5=2x, 0.25/0.5/0.75=4x) */
    uint32_t        flags;
    uint32_t        mode;
} VkPrismExecuteInfoCHROMA;

typedef struct VkPrismStatusCHROMA {
    VkStructureType sType;
    void           *pNext;
    uint32_t        activeBackend;     /* 0=GPU, 1=NPU-HVX, 2=NPU-HTP */
    uint32_t        npuConnected;
    uint64_t        framesExecuted;
    uint64_t        framesGenerated;
    uint64_t        historyResets;
    uint32_t        lastFlowUs;
} VkPrismStatusCHROMA;

typedef VkResult (VKAPI_PTR *PFN_vkCreatePrismSessionCHROMA)(
    VkDevice device, const VkPrismCreateInfoCHROMA *pCreateInfo, VkPrismSessionCHROMA *pSession);
typedef void (VKAPI_PTR *PFN_vkDestroyPrismSessionCHROMA)(
    VkDevice device, VkPrismSessionCHROMA session);
typedef void (VKAPI_PTR *PFN_vkCmdPrismExecuteCHROMA)(
    VkCommandBuffer commandBuffer, VkPrismSessionCHROMA session, const VkPrismExecuteInfoCHROMA *pInfo);
typedef VkResult (VKAPI_PTR *PFN_vkGetPrismStatusCHROMA)(
    VkDevice device, VkPrismSessionCHROMA session, VkPrismStatusCHROMA *pStatus);

#ifdef __cplusplus
}
#endif

#endif /* VK_CHROMA_PRISM_H */
