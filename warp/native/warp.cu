// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "warp.h"

#include "alloc_tracker.h"
#include "apic.h"
#include "apic_internal.h"
#if defined(__HIP_PLATFORM_AMD__)
#include <pthread.h>
#endif

#include "cuda_util.h"
#include "error.h"
#include "scan.h"
#include "sort.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#if !defined(__HIP_PLATFORM_AMD__)
#include <nvPTXCompiler.h>
#include <nvrtc.h>
#if WP_ENABLE_MATHDX
#include <libcublasdx.h>
#include <libcufftdx.h>
#include <libcusolverdx.h>
#include <libmathdx.h>
#include <nvJitLink.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
// True on success. A failed HIP runtime call also stays pending as the thread's last error, where rocPRIM and
// Warp's launch checks would read it against unrelated work (see hip_driver_result in cuda_util.cpp); calls
// whose failure is handled locally go through this so that nothing stays pending.
static inline bool hip_call_ok(hipError_t result)
{
    if (result == hipSuccess)
        return true;
    (void)hipGetLastError();
    return false;
}
#endif  // defined(__HIP_PLATFORM_AMD__)

#define check_any(result) (check_generic(result, __FILE__, __LINE__))
#define check_nvrtc(code) (check_nvrtc_result(code, __FILE__, __LINE__))
#if !defined(__HIP_PLATFORM_AMD__)
#define check_nvptx(code) (check_nvptx_result(code, __FILE__, __LINE__))
#else
#define check_nvptx(code) (false)
#endif
#if WP_ENABLE_MATHDX && !defined(__HIP_PLATFORM_AMD__)
#define check_nvjitlink(handle, code) (check_nvjitlink_result(handle, code, __FILE__, __LINE__))
#else
#define check_nvjitlink(handle, code) (false)
#endif
#define check_cufftdx(code) (check_cufftdx_result(code, __FILE__, __LINE__))
#define check_cublasdx(code) (check_cublasdx_result(code, __FILE__, __LINE__))
#define check_cusolver(code) (check_cusolver_result(code, __FILE__, __LINE__))
#define CHECK_ANY(code) \
{ \
    do { \
        bool out = (check_any(code)); \
        if(!out) { \
            return out; \
        } \
    } while(0); \
}
#define CHECK_CUFFTDX(code) \
{ \
    do { \
        bool out = (check_cufftdx(code)); \
        if(!out) { \
            return out; \
        } \
    } while(0); \
}
#define CHECK_CUBLASDX(code) \
{ \
    do { \
        bool out = (check_cublasdx(code)); \
        if(!out) { \
            return out; \
        } \
    } while(0); \
}
#define CHECK_CUSOLVER(code) \
{ \
    do { \
        bool out = (check_cusolver(code)); \
        if(!out) { \
            return out; \
        } \
    } while(0); \
}

bool check_nvrtc_result(nvrtcResult result, const char* file, int line)
{
    if (result == NVRTC_SUCCESS)
        return true;

    const char* error_string = nvrtcGetErrorString(result);
    fprintf(stderr, "Warp NVRTC compilation error %u: %s (%s:%d)\n", unsigned(result), error_string, file, line);
    return false;
}

#if !defined(__HIP_PLATFORM_AMD__)
bool check_nvptx_result(nvPTXCompileResult result, const char* file, int line)
{
    if (result == NVPTXCOMPILE_SUCCESS)
        return true;

    const char* error_string;
    switch (result) {
    case NVPTXCOMPILE_ERROR_INVALID_COMPILER_HANDLE:
        error_string = "Invalid compiler handle";
        break;
    case NVPTXCOMPILE_ERROR_INVALID_INPUT:
        error_string = "Invalid input";
        break;
    case NVPTXCOMPILE_ERROR_COMPILATION_FAILURE:
        error_string = "Compilation failure";
        break;
    case NVPTXCOMPILE_ERROR_INTERNAL:
        error_string = "Internal error";
        break;
    case NVPTXCOMPILE_ERROR_OUT_OF_MEMORY:
        error_string = "Out of memory";
        break;
    case NVPTXCOMPILE_ERROR_COMPILER_INVOCATION_INCOMPLETE:
        error_string = "Incomplete compiler invocation";
        break;
    case NVPTXCOMPILE_ERROR_UNSUPPORTED_PTX_VERSION:
        error_string = "Unsupported PTX version";
        break;
    default:
        error_string = "Unknown error";
        break;
    }

    fprintf(stderr, "Warp PTX compilation error %u: %s (%s:%d)\n", unsigned(result), error_string, file, line);
    return false;
}
#endif

bool check_generic(int result, const char* file, int line)
{
    if (!result) {
        fprintf(stderr, "Error %d on %s:%d\n", (int)result, file, line);
        return false;
    } else {
        return true;
    }
}

struct DeviceInfo {
    static constexpr int kNameLen = 128;
    static constexpr int kArchLen = 32;

    CUdevice device = -1;
    CUuuid uuid = { 0 };
    int ordinal = -1;
    int pci_domain_id = -1;
    int pci_bus_id = -1;
    int pci_device_id = -1;
    char name[kNameLen] = "";
    char arch_str[kArchLen] = "";
    int arch = 0;
    int is_uva = 0;
    int pageable_memory_access = 0;
    int direct_managed_mem_access_from_host = 0;
    int host_native_atomic_supported = 0;
    int managed_memory = 0;
    int concurrent_managed_access = 0;
    int is_mempool_supported = 0;
    int is_uma = 0;  // Unified Memory Architecture (APU/iGPU) — use managed memory
    int sm_count = 0;
    int is_ipc_supported = -1;
    int max_smem_bytes = 0;
    CUcontext primary_context = NULL;
};

struct ContextInfo {
    DeviceInfo* device_info = NULL;

    // the current stream, managed from Python (see wp_cuda_context_set_stream() and wp_cuda_context_get_stream())
    CUstream stream = NULL;

    // conditional graph node support, loaded on demand if the driver supports it (CUDA 12.4+)
    CUmodule conditional_module = NULL;
};

// Extra resources tied to a graph, freed after the graph is released by CUDA.
// Used with the on_graph_destroy() callback.
struct GraphDestroyCallbackInfo {
    void* context = NULL;  // graph CUDA context
    std::vector<void*> unfreed_allocs;  // graph allocations not freed by the graph
    std::vector<FreeInfo> tmp_allocs;  // temporary allocations owned by the graph (e.g., staged array fill values)
};

// Information for a graph allocation.
// If the allocation is not freed in the graph, it has a shared ownership:
// - The graph instance allocates/maps the memory on each launch, even if the user reference is released.
// - The user reference must remain valid even if the graph is destroyed.
// The memory will be freed once the user reference is released and the graph is destroyed.
struct GraphAllocInfo {
    uint64_t capture_id = 0;
    void* context = NULL;
    cudaGraphNode_t node = NULL;  // corresponding mem alloc node in the graph
    bool ref_exists = false;  // whether user reference still exists
    bool graph_destroyed = false;  // whether graph instance was destroyed
    bool stable = false;  // plain allocation made under a paused capture; free with the plain allocator
};

static std::unordered_map<CUfunction, std::string> g_kernel_names;

// cached info for all devices, indexed by ordinal
static std::vector<DeviceInfo> g_devices;

// maps CUdevice to DeviceInfo
static std::map<CUdevice, DeviceInfo*> g_device_map;

// cached info for all known contexts
static std::map<CUcontext, ContextInfo> g_contexts;

// cached info for all known streams (including registered external streams)
static std::unordered_map<CUstream, StreamInfo> g_streams;

// Ongoing graph captures registered using wp.capture_begin().
// This maps the capture id to the stream where capture was started.
// See wp_cuda_graph_begin_capture(), wp_cuda_graph_end_capture(), and wp_free_device_async().
static std::unordered_map<uint64_t, CaptureInfo*> g_captures;

// Memory allocated during graph capture requires special handling.
// See wp_alloc_device_async() and wp_free_device_async().
static std::unordered_map<void*, GraphAllocInfo> g_graph_allocs;

// Allocations of captures Warp doesn't track, e.g. conditional bodies; their graph may never run.
static std::unordered_set<void*> g_untracked_graph_allocs;

// Releases that would invalidate a graph capture, queued until all captures end.
struct ReleaseInfo {
    ReleaseKind kind;
    void* context;  // NULL for releases that are not tied to a context
    uint64_t handle;
};
static std::vector<ReleaseInfo> g_deferred_releases;
// Garbage collection can release resources from any Python thread.
static std::mutex g_deferred_releases_mutex;

// Data from on_graph_destroy() callbacks that run on a different thread.
static std::vector<GraphDestroyCallbackInfo*> g_deferred_graph_destroy_list;
static std::mutex g_graph_destroy_mutex;


void wp_cuda_set_context_restore_policy(bool always_restore) { ContextGuard::always_restore = always_restore; }

int wp_cuda_get_context_restore_policy() { return int(ContextGuard::always_restore); }

int cuda_init()
{
    if (!init_cuda_driver())
        return -1;

    int device_count = 0;
    if (check_cu(cuDeviceGetCount_f(&device_count))) {
        g_devices.resize(device_count);

        for (int i = 0; i < device_count; i++) {
            CUdevice device;
            if (check_cu(cuDeviceGet_f(&device, i))) {
                // query device info
                g_devices[i].device = device;
                g_devices[i].ordinal = i;
                check_cu(cuDeviceGetName_f(g_devices[i].name, DeviceInfo::kNameLen, device));
                check_cu(cuDeviceGetUuid_f(&g_devices[i].uuid, device));
                check_cu(
                    cuDeviceGetAttribute_f(&g_devices[i].pci_domain_id, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, device)
                );
                check_cu(cuDeviceGetAttribute_f(&g_devices[i].pci_bus_id, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, device));
                check_cu(
                    cuDeviceGetAttribute_f(&g_devices[i].pci_device_id, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, device)
                );
                check_cu(cuDeviceGetAttribute_f(&g_devices[i].is_uva, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, device));
                check_cu(cuDeviceGetAttribute_f(
                    &g_devices[i].pageable_memory_access, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, device
                ));
                check_cu(cuDeviceGetAttribute_f(
                    &g_devices[i].direct_managed_mem_access_from_host,
                    CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST, device
                ));
                check_cu(cuDeviceGetAttribute_f(
                    &g_devices[i].host_native_atomic_supported, CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED, device
                ));
                check_cu(
                    cuDeviceGetAttribute_f(&g_devices[i].managed_memory, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, device)
                );
                check_cu(cuDeviceGetAttribute_f(
                    &g_devices[i].concurrent_managed_access, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, device
                ));
                check_cu(cuDeviceGetAttribute_f(
                    &g_devices[i].is_mempool_supported, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, device
                ));

#if defined(__HIP_PLATFORM_AMD__)
                // Detect Unified Memory Architecture (APU/iGPU with shared physical memory).
                // ConcurrentManagedAccess indicates the GPU can coherently access managed memory
                // concurrently with the CPU — true for APUs sharing the same DRAM.
                // Note: hipDeviceAttributeIntegrated may misreport on some AMD APUs,
                // so we use ConcurrentManagedAccess as the reliable UMA indicator.
                // HIP-only: discrete NVIDIA GPUs also report ConcurrentManagedAccess=1
                // (it indicates HMM support, not shared physical memory), which would
                // misclassify every modern dGPU as UMA.
                {
                    int concurrent_managed = 0;
                    if (cuDeviceGetAttribute_f(
                            &concurrent_managed, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, device
                        )
                        == CUDA_SUCCESS) {
                        g_devices[i].is_uma = (concurrent_managed != 0) ? 1 : 0;
                    }
                }
#endif
                check_cu(
                    cuDeviceGetAttribute_f(&g_devices[i].sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device)
                );
#if !defined(__HIP_PLATFORM_AMD__) && defined(CUDA_VERSION) && CUDA_VERSION >= 12000
                int device_attribute_integrated = 0;
                check_cu(cuDeviceGetAttribute_f(&device_attribute_integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, device));
                if (device_attribute_integrated == 0) {
                    check_cu(cuDeviceGetAttribute_f(
                        &g_devices[i].is_ipc_supported, CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED, device
                    ));
                } else {
                    // integrated devices do not support CUDA IPC
                    g_devices[i].is_ipc_supported = 0;
                }
#else
#if defined(__HIP_PLATFORM_AMD__)
                g_devices[i].is_ipc_supported = 0;
                int prev_device = -1;
                if (hip_call_ok(hipGetDevice(&prev_device))) {
                    if (hip_call_ok(hipSetDevice(i))) {
                        void* ipc_ptr = nullptr;
                        if (hip_call_ok(hipMalloc(&ipc_ptr, 4))) {
                            CUipcMemHandle mem_handle;
                            if (cuIpcGetMemHandle_f(&mem_handle, (CUdeviceptr)ipc_ptr) == CUDA_SUCCESS) {
                                g_devices[i].is_ipc_supported = 1;
                            }
                            ignore_cuda_error(hipFree(ipc_ptr));
                        }
                        ignore_cuda_error(hipSetDevice(prev_device));
                    }
                }
#else
                g_devices[i].is_ipc_supported = 0;
#endif
#endif
                check_cu(cuDeviceGetAttribute_f(
                    &g_devices[i].max_smem_bytes, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device
                ));
#if !defined(__HIP_PLATFORM_AMD__)
                int major = 0;
                int minor = 0;
                check_cu(cuDeviceGetAttribute_f(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
                check_cu(cuDeviceGetAttribute_f(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
                g_devices[i].arch = 10 * major + minor;
#ifdef CUDA_VERSION
#if CUDA_VERSION < 13000
                if (g_devices[i].arch == 110) {
                    g_devices[i].arch = 101;  // Thor SM change
                }
#endif
#endif
#else
                g_devices[i].arch = 0;
#endif
#if defined(__HIP_PLATFORM_AMD__)
                cudaDeviceProp props;
                if (check_cuda(cudaGetDeviceProperties(&props, i))) {
                    snprintf(g_devices[i].arch_str, DeviceInfo::kArchLen, "%s", props.gcnArchName);
                }
#else
                snprintf(g_devices[i].arch_str, DeviceInfo::kArchLen, "sm_%d", g_devices[i].arch);
#endif
                g_device_map[device] = &g_devices[i];
            } else {
                return -1;
            }
        }
    } else {
        return -1;
    }

    // initialize default timing state
    static CudaTimingState default_timing_state(0, NULL);
    g_cuda_timing_state = &default_timing_state;

    return 0;
}


CUcontext get_current_context()
{
    CUcontext ctx;
    if (check_cu(cuCtxGetCurrent_f(&ctx)))
        return ctx;
    else
        return NULL;
}

static inline CUstream get_current_stream(void* context = NULL)
{
    return static_cast<CUstream>(wp_cuda_context_get_stream(context));
}

// Stream to use for stream-ordered deallocation (cudaFreeAsync).
// CUDA: the NULL (legacy default) stream is synchronizing, so it safely
// postpones the free past all prior work. HIP/ROCm: the NULL stream does
// NOT synchronize with Warp's streams, so we must free on the current stream
// to keep the deallocation ordered after the memory's last use (otherwise the
// pool recycles in-use memory -> silent aliasing/corruption under churn).
#if defined(__HIP_PLATFORM_AMD__)
#define WP_HIP_FREE_STREAM(ctx) (get_current_stream(ctx))
#else
#define WP_HIP_FREE_STREAM(ctx) (NULL)
#endif

static ContextInfo* get_context_info(CUcontext ctx)
{
    if (!ctx) {
        ctx = get_current_context();
        if (!ctx)
            return NULL;
    }

    auto it = g_contexts.find(ctx);
    if (it != g_contexts.end()) {
        return &it->second;
    } else {
        // previously unseen context, add the info
        ContextGuard guard(ctx, true);

        CUdevice device;
        if (check_cu(cuCtxGetDevice_f(&device))) {
            DeviceInfo* device_info = g_device_map[device];

            // Work around a CUDA driver bug observed with Linux driver 535.54.03: cudaFreeAsync() could crash when
            // directly freeing a graph allocation on an uninitialized default stream. Prime the stream's allocator
            // bookkeeping with an ordinary asynchronous allocation and free.
            if (device_info->is_mempool_supported) {
                void* dummy = NULL;
                check_cuda(cudaMallocAsync(&dummy, 1, NULL));
                check_cuda(cudaFreeAsync(dummy, NULL));

#if defined(__HIP_PLATFORM_AMD__)
                // gfx1151/ROCm: the async pool's default "opportunistic reuse"
                // hands a just-freed block back to a new allocation before the
                // free has actually completed on its stream. On ROCm 7.2 this
                // aliases still-in-use memory -> silent corruption under
                // allocation churn (whole classes of unit tests fail
                // nondeterministically; disabling mempools entirely fixes it
                // but breaks graph-capture allocation and hurts perf). Disable
                // opportunistic / internal-dependency reuse so the pool only
                // recycles memory whose free has completed, while keeping the
                // pool's fast alloc/free path.
                hipMemPool_t pool;
                if (check_cuda(hipDeviceGetDefaultMemPool(&pool, device_info->ordinal))) {
                    int disable = 0;
                    hipMemPoolSetAttribute(pool, hipMemPoolReuseAllowOpportunistic, &disable);
                    hipMemPoolSetAttribute(pool, hipMemPoolReuseAllowInternalDependencies, &disable);
                }
#endif
            }

            ContextInfo context_info;
            context_info.device_info = device_info;
            auto result = g_contexts.insert(std::make_pair(ctx, context_info));
            return &result.first->second;
        }
    }

    return NULL;
}

static inline ContextInfo* get_context_info(void* context) { return get_context_info(static_cast<CUcontext>(context)); }

StreamInfo* get_stream_info(CUstream stream)
{
    auto it = g_streams.find(stream);
    if (it != g_streams.end())
        return &it->second;
    else
        return NULL;
}

CaptureInfo* get_capture_info(CUstream stream)
{
    if (!g_captures.empty() && wp_cuda_stream_is_capturing(stream)) {
        uint64_t capture_id = get_capture_id(stream);
        auto capture_iter = g_captures.find(capture_id);
        if (capture_iter != g_captures.end())
            return capture_iter->second;
    }
    return NULL;
}

CaptureInfo* find_capture_info(uint64_t capture_id)
{
    // Find the registered capture that owns the given capture id, either directly
    // (top-level capture) or as the parent of a child graph capture currently being
    // recorded. While a child body graph is captured, the parent capture's main
    // stream also reports the child's capture id (capture ids are stable across
    // pause/resume), which identifies the parent from any participating stream,
    // including forked streams that carry no capture info of their own.
    for (const auto& capture_iter : g_captures) {
        CaptureInfo* capture = capture_iter.second;
        if (capture && (capture->id == capture_id || get_capture_id(capture->stream) == capture_id))
            return capture;
    }
    return NULL;
}

// Remember a stream that an event wait has just pulled into a capture that began on another
// stream. CUDA accepts the dependency-set join that wp_cuda_graph_end_capture() performs; HIP
// still reports such streams as unjoined work, so they are joined back there with events.
static void note_forked_stream(CUstream stream)
{
#if defined(__HIP_PLATFORM_AMD__)
    if (g_captures.empty() || !wp_cuda_stream_is_capturing(stream))
        return;
    CaptureInfo* capture = find_capture_info(get_capture_id(stream));
    if (!capture || capture->stream == stream)
        return;
    for (CUstream forked : capture->forked_streams)
        if (forked == stream)
            return;
    capture->forked_streams.push_back(stream);
#else
    (void)stream;
#endif
}

static inline bool is_context_capturing(CUcontext context)
{
    if (g_captures.empty())
        return false;

    for (const auto& capture_iter : g_captures) {
        CaptureInfo* capture = capture_iter.second;
        if (capture && capture->context == context)
            return true;
    }

    return false;
}

// helper function to copy a value to device memory in a graph-friendly way
static bool capturable_tmp_alloc(void* context, const void* data, size_t size, void** devptr_ret, bool* free_devptr_ret)
{
    ContextGuard guard(context);

    CUstream stream = get_current_stream();
    CaptureInfo* capture_info = get_capture_info(stream);
    int device_ordinal = wp_cuda_context_get_device_ordinal(context);
    void* devptr = NULL;
    bool free_devptr = true;

    if (capture_info) {
        // ongoing graph capture - need to stage the fill value so that it persists with the graph

#if !defined(__HIP_PLATFORM_AMD__) && CUDA_VERSION >= 12040
        if (wp_cuda_driver_version() >= 12040) {
            // pause the capture so that the alloc/memcpy won't be captured
            void* graph = NULL;
            if (!wp_cuda_graph_pause_capture(WP_CURRENT_CONTEXT, stream, &graph))
                return false;

            // copy value to device memory
            devptr = wp_alloc_device(WP_CURRENT_CONTEXT, size);
            if (!devptr) {
                fprintf(
                    stderr, "Warp error: Failed to allocate %llu bytes on device 'cuda:%d' (in function %s)\n",
                    (unsigned long long)size, device_ordinal, __FUNCTION__
                );
                return false;
            }
            if (!check_cuda(cudaMemcpyAsync(devptr, data, size, cudaMemcpyDefault, stream)))
                return false;

            // graph takes ownership of the value storage
            FreeInfo free_info;
            free_info.context = context ? context : get_current_context();
            free_info.ptr = devptr;
            free_info.is_async = wp_cuda_device_is_mempool_supported(device_ordinal);

            // allocation will be freed when graph is destroyed
            capture_info->tmp_allocs.push_back(free_info);

            // resume the capture
            if (!wp_cuda_graph_resume_capture(WP_CURRENT_CONTEXT, stream, graph))
                return false;

            free_devptr = false;  // memory is owned by the graph, doesn't need to be freed
        } else
#endif
        {
            // older CUDA can't pause/resume the capture, so stage in CPU memory
            void* hostptr = wp_alloc_host(size);
            if (!hostptr) {
                fprintf(
                    stderr, "Warp error: Failed to allocate %llu bytes on device 'cpu' (in function %s)\n",
                    (unsigned long long)size, __FUNCTION__
                );
                return false;
            }
            memcpy(hostptr, data, size);

            // the device allocation and h2d copy will be captured in the graph
            devptr = wp_alloc_device(WP_CURRENT_CONTEXT, size);
            if (!devptr) {
                fprintf(
                    stderr, "Warp error: Failed to allocate %llu bytes on device 'cuda:%d' (in function %s)\n",
                    (unsigned long long)size, device_ordinal, __FUNCTION__
                );
                return false;
            }
            if (!check_cuda(cudaMemcpyAsync(devptr, hostptr, size, cudaMemcpyDefault, stream)))
                return false;

            // graph takes ownership of the value storage
            FreeInfo free_info;
            free_info.context = NULL;
            free_info.ptr = hostptr;
            free_info.is_async = false;

            // allocation will be freed when graph is destroyed
            capture_info->tmp_allocs.push_back(free_info);
        }
    } else {
        // not capturing, copy the value to device memory
        devptr = wp_alloc_device(WP_CURRENT_CONTEXT, size);
        if (!devptr) {
            fprintf(
                stderr, "Warp error: Failed to allocate %llu bytes on device 'cuda:%d' (in function %s)\n",
                (unsigned long long)size, device_ordinal, __FUNCTION__
            );
            return false;
        }
        if (!check_cuda(cudaMemcpyAsync(devptr, data, size, cudaMemcpyDefault, stream)))
            return false;
    }

    *devptr_ret = devptr;
    *free_devptr_ret = free_devptr;

    return true;
}

// The resource's context, if any, must be current.
static bool release_now(ReleaseKind kind, void* context, uint64_t handle)
{
    (void)context;  // selects the free stream on HIP only
    switch (kind) {
    case ReleaseKind::DeviceFree:
        return check_cuda(cudaFree((void*)handle));
    case ReleaseKind::DeviceFreeAsync:
        // Consumer streams are unknown. Callers must provide dependencies for non-blocking
        // uses; single-stream scratch should use free_device_on_stream(). On HIP the NULL
        // stream does not synchronize with Warp's streams; see WP_HIP_FREE_STREAM.
        return check_cuda(cudaFreeAsync((void*)handle, WP_HIP_FREE_STREAM(context)));
    case ReleaseKind::DeviceFreeAsyncUnmapped: {
        cudaError_t res = cudaFreeAsync((void*)handle, WP_HIP_FREE_STREAM(context));
        if (res == cudaErrorInvalidValue) {
            // The graph was never launched, so the memory isn't mapped. Clear the error.
            cudaGetLastError();
            return true;
        }
        return check_cuda(res);
    }
    case ReleaseKind::PinnedFree:
        // errors were never reported here; keep it that way
        cudaFreeHost((void*)handle);
        return true;
    case ReleaseKind::Module:
        return check_cu(cuModuleUnload_f((CUmodule)handle));
    case ReleaseKind::Graph:
        return check_cuda(cudaGraphDestroy((cudaGraph_t)handle));
    case ReleaseKind::GraphExec:
        return check_cuda(cudaGraphExecDestroy((cudaGraphExec_t)handle));
    case ReleaseKind::TextureObject:
        return check_cu(cuTexObjectDestroy_f((CUtexObject)handle));
    case ReleaseKind::SurfaceObject:
        return check_cuda(cudaDestroySurfaceObject((cudaSurfaceObject_t)handle));
    case ReleaseKind::Array:
        return check_cu(cuArrayDestroy_f((CUarray)handle));
    case ReleaseKind::MipmappedArray:
        return check_cu(cuMipmappedArrayDestroy_f((CUmipmappedArray)handle));
    }
    return false;
}

// Queue unconditionally, e.g. while tearing down a failed capture.
static void defer_release(ReleaseKind kind, void* context, uint64_t handle)
{
    if (kind == ReleaseKind::PinnedFree || kind == ReleaseKind::Graph)
        context = NULL;
    else if (!context)
        context = get_current_context();

    std::lock_guard<std::mutex> lock(g_deferred_releases_mutex);
    g_deferred_releases.push_back({ kind, context, handle });
}

bool release_or_defer(ReleaseKind kind, void* context, uint64_t handle)
{
    if (!handle)
        return true;

    // Conservative: the release may only be unsafe for some captures, depending on device and mode.
    if (!g_captures.empty()) {
        defer_release(kind, context, handle);
        return true;
    }

    ContextGuard guard(context);
    return release_now(kind, context, handle);
}

static int release_deferred(void* context = NULL)
{
    if (!g_captures.empty())
        return 0;

    // release outside the lock, since frees can block on device synchronization
    std::vector<ReleaseInfo> pending;
    {
        std::lock_guard<std::mutex> lock(g_deferred_releases_mutex);
        std::vector<ReleaseInfo> kept;
        for (const ReleaseInfo& info : g_deferred_releases) {
            if (!context || !info.context || info.context == context)
                pending.push_back(info);
            else
                kept.push_back(info);
        }
        g_deferred_releases.swap(kept);
    }

    for (const ReleaseInfo& info : pending) {
        // restore, since deferred work must not change the current device
        ContextGuard guard(info.context, true);
        release_now(info.kind, info.context, info.handle);
    }

    return int(pending.size());
}

// The driver releases a context's resources with it, except stream-ordered allocations,
// which belong to the device's memory pool, so free those from another context of the device.
static void discard_deferred_releases(void* context, void* device_context)
{
    std::lock_guard<std::mutex> lock(g_deferred_releases_mutex);
    std::vector<ReleaseInfo> kept;
    for (ReleaseInfo info : g_deferred_releases) {
        if (info.context == context) {
            bool stream_ordered
                = info.kind == ReleaseKind::DeviceFreeAsync || info.kind == ReleaseKind::DeviceFreeAsyncUnmapped;
            if (!stream_ordered || !device_context)
                continue;
            info.context = device_context;
        }
        kept.push_back(info);
    }
    g_deferred_releases.swap(kept);
}

static int process_deferred_graph_destroy_callbacks(void* context = NULL)
{
    int num_freed = 0;

    // Take the matching entries off the shared list first and release them without the lock.
    // Freeing can synchronize the device (a plain free of a stable capture allocation on HIP does),
    // and a runtime that completes another destroyed graph inside that call runs on_graph_destroy()
    // on this thread, which would then wait on the mutex this function still held.
    std::vector<GraphDestroyCallbackInfo*> ready;
    {
        std::lock_guard<std::mutex> lock(g_graph_destroy_mutex);
        for (auto it = g_deferred_graph_destroy_list.begin(); it != g_deferred_graph_destroy_list.end(); /*noop*/) {
            GraphDestroyCallbackInfo* graph_info = *it;
            if (graph_info->context == context || !context) {
                ready.push_back(graph_info);
                it = g_deferred_graph_destroy_list.erase(it);
            } else {
                ++it;
            }
        }
    }

    for (GraphDestroyCallbackInfo* graph_info : ready) {
        // handle unfreed graph allocations (may have outstanding user references)
        for (void* ptr : graph_info->unfreed_allocs) {
            auto alloc_iter = g_graph_allocs.find(ptr);
            if (alloc_iter != g_graph_allocs.end()) {
                // unlink this allocation from the destroyed graph
                // and free it if no user reference remains
                GraphAllocInfo& alloc_info = alloc_iter->second;
                alloc_info.graph_destroyed = true;
                if (!alloc_info.ref_exists) {
                    // Multi-GPU graphs own allocations of other contexts than their own.
                    // Restore, since deferred work must not change the current device.
                    ContextGuard guard(alloc_info.context, true);
                    wp_free_device_async(alloc_info.context, ptr);
                }
            }
        }

        // handle temporary allocations owned by the graph (no user references)
        for (const FreeInfo& tmp_info : graph_info->tmp_allocs) {
            if (tmp_info.context) {
                // GPU alloc; restore the context as above
                ContextGuard guard(tmp_info.context, true);
                if (tmp_info.is_async) {
                    wp_free_device_async(tmp_info.context, tmp_info.ptr);
                } else {
                    wp_free_device_default(tmp_info.context, tmp_info.ptr);
                }
            } else {
                // CPU alloc
                wp_free_host(tmp_info.ptr);
            }
        }

        ++num_freed;
        delete graph_info;
    }

    return num_freed;
}

static int run_deferred_actions(void* context = NULL)
{
    int num_actions = 0;
    num_actions += release_deferred(context);
    num_actions += process_deferred_graph_destroy_callbacks(context);
    return num_actions;
}

// Callback used when a graph is destroyed.
// NOTE: this runs on an internal CUDA thread and requires synchronization.
static void CUDART_CB on_graph_destroy(void* user_data)
{
    if (user_data) {
        std::lock_guard<std::mutex> lock(g_graph_destroy_mutex);
        g_deferred_graph_destroy_list.push_back(static_cast<GraphDestroyCallbackInfo*>(user_data));
    }
}

static inline const char* get_cuda_kernel_name(void* kernel)
{
    CUfunction cuda_func = static_cast<CUfunction>(kernel);
    auto name_iter = g_kernel_names.find((CUfunction)cuda_func);
    if (name_iter != g_kernel_names.end())
        return name_iter->second.c_str();
    else
        return "unknown_kernel";
}

template <typename HaystackIter, typename NeedleIter>
static bool
contains_any(HaystackIter haystack_begin, HaystackIter haystack_end, NeedleIter needle_begin, NeedleIter needle_end)
{
    for (auto it = needle_begin; it != needle_end; ++it) {
        if (std::find(haystack_begin, haystack_end, *it) != haystack_end) {
            return true;
        }
    }
    return false;
}


void* wp_alloc_pinned(size_t s, const char* tag)
{
    void* ptr = NULL;
    check_cuda(cudaMallocHost(&ptr, s));
    if (g_alloc_tracker.enabled && ptr)
        g_alloc_tracker.record_alloc(ptr, s, ALLOC_KIND_PINNED, -1, tag);
    return ptr;
}

void wp_free_pinned(void* ptr)
{
    if (g_alloc_tracker.enabled && ptr)
        g_alloc_tracker.record_free(ptr);
    release_or_defer(ReleaseKind::PinnedFree, NULL, (uint64_t)ptr);
}

#if defined(__HIP_PLATFORM_AMD__)
// Pointers served from the stream-ordered pool: everything wp_alloc_device_async
// returns except the plain stable-capture allocations, which g_graph_allocs
// tracks instead. wp_alloc_device reaches the pool only during graph capture,
// while some native scratch (scan, run-length encode, sort) calls
// wp_alloc_device_async directly. wp_free_device consults this so each pointer
// goes back to the allocator it came from.
//
// Both low-level deallocators drop the pointer as well, because several call
// sites free memory through them directly rather than through wp_free_device.
// Leaving a stale entry behind is not harmless: the address gets handed out
// again by the plain allocator, and the next wp_free_device would then release
// a plain pointer through the pool and corrupt the heap.
static std::unordered_set<void*> g_hip_pool_allocs;
static std::mutex g_hip_pool_allocs_mutex;
// Plain allocations wp_alloc_device_async handed out in place of pool ones
// (a stream outside a relaxed capture); guarded by g_hip_pool_allocs_mutex.
static std::unordered_set<void*> g_hip_plain_fallback_allocs;

static bool hip_plain_fallback_forget(void* ptr)
{
    std::lock_guard<std::mutex> guard(g_hip_pool_allocs_mutex);
    return g_hip_plain_fallback_allocs.erase(ptr) > 0;
}

static void hip_pool_allocs_forget(void* ptr)
{
    if (!ptr)
        return;
    std::lock_guard<std::mutex> guard(g_hip_pool_allocs_mutex);
    g_hip_pool_allocs.erase(ptr);
}
#endif

void* wp_alloc_device(void* context, size_t s, const char* tag)
{
    int ordinal = wp_cuda_context_get_device_ordinal(context);

#if defined(__HIP_PLATFORM_AMD__)
    // ROCm's stream-ordered pool hands a block freed on one stream to an
    // allocation on another before the first stream has finished reading it, so
    // concurrent work aliases live memory and quietly returns wrong answers.
    // Warp's Python allocator already sidesteps this by using the plain
    // allocator outside graph capture; the native half never did, which is why
    // native structures (hash grids, sort scratch, meshes) still aliased.
    //
    // Do the same here. The pool is only needed during capture, where plain
    // allocations are not capturable, so pointers served from it are tracked and
    // freed the matching way.
    if (wp_cuda_device_is_mempool_supported(ordinal)) {
        if (!wp_cuda_stream_is_capturing(get_current_stream(context)))
            return wp_alloc_device_default(context, s, tag);

        return wp_alloc_device_async(context, s, WP_CURRENT_STREAM, tag);
    }
    return wp_alloc_device_default(context, s, tag);
#else
    if (wp_cuda_device_is_mempool_supported(ordinal))
        return wp_alloc_device_async(context, s, WP_CURRENT_STREAM, tag);
    else
        return wp_alloc_device_default(context, s, tag);
#endif
}

#if defined(__HIP_PLATFORM_AMD__)

// Pool of descriptor blocks, keyed by context and size.
//
// A BVH or Mesh id is the device address of its descriptor, so destroying one
// object and creating another hands the same address to the new object. On HIP
// that is where traversal breaks: a kernel reading a descriptor through a
// recycled address can see the previous contents instead of the ones just
// written, and an all-zero descriptor has a null root pointer, so the query
// faults at address zero. Writing the descriptor from a kernel rather than a
// copy does not help, nor does synchronizing before the free, nor disabling the
// memory pool. What the fault tracks is the address being released and
// re-acquired at all, so these blocks stay mapped for the life of the process.
//
// The cost is bounded by the high-water mark of concurrently live objects, at
// one descriptor each.
static std::mutex g_descriptor_pool_mutex;
static std::map<std::pair<void*, size_t>, std::vector<void*>> g_descriptor_pool;

void* wp_descriptor_alloc(void* context, size_t s, const char* tag)
{
    // WP_CURRENT_CONTEXT is NULL, meaning "the current context". Resolve it to
    // the real context handle before using it as the pool key. Otherwise every
    // device shares the single { NULL, s } bucket, so a descriptor freed on one
    // device is handed back to an object being built on another: its kernels
    // then dereference a foreign-device address and fault (e.g. building a Mesh
    // on cuda:1 after destroying one on cuda:0).
    if (context == NULL)
        context = get_current_context();

    {
        std::lock_guard<std::mutex> lock(g_descriptor_pool_mutex);
        auto it = g_descriptor_pool.find({ context, s });
        if (it != g_descriptor_pool.end() && !it->second.empty()) {
            void* ptr = it->second.back();
            it->second.pop_back();
            return ptr;
        }
    }
    return wp_alloc_device(context, s, tag);
}

void wp_descriptor_free(void* context, void* ptr, size_t s)
{
    if (!ptr)
        return;
    // Match wp_descriptor_alloc: key the pool by the real context so a freed
    // descriptor is only recycled for objects on the same device.
    if (context == NULL)
        context = get_current_context();
    std::lock_guard<std::mutex> lock(g_descriptor_pool_mutex);
    g_descriptor_pool[{ context, s }].push_back(ptr);
}

void wp_descriptor_pool_release(void* context)
{
    // The blocks are not freed individually: this runs while the context that
    // owns them is being destroyed, which releases them anyway. Dropping the
    // entries is what matters, so a later context that happens to reuse the
    // handle does not get pointers belonging to the old one.
    std::lock_guard<std::mutex> lock(g_descriptor_pool_mutex);
    for (auto it = g_descriptor_pool.begin(); it != g_descriptor_pool.end();)
        it = (it->first.first == context) ? g_descriptor_pool.erase(it) : std::next(it);
}

#else

// CUDA recycles these addresses safely, so descriptors are allocated and freed
// like any other device memory.
void* wp_descriptor_alloc(void* context, size_t s, const char* tag) { return wp_alloc_device(context, s, tag); }

void wp_descriptor_free(void* context, void* ptr, size_t s) { wp_free_device(context, ptr); }

void wp_descriptor_pool_release(void* context) { }

#endif  // __HIP_PLATFORM_AMD__

void wp_free_device(void* context, void* ptr)
{
#if defined(__HIP_PLATFORM_AMD__)
    // return the pointer to whichever allocator produced it; see wp_alloc_device
    bool from_pool = false;
    {
        std::lock_guard<std::mutex> guard(g_hip_pool_allocs_mutex);
        auto it = g_hip_pool_allocs.find(ptr);
        from_pool = (it != g_hip_pool_allocs.end());
        if (from_pool)
            g_hip_pool_allocs.erase(it);
    }
    // graph allocations, including plain stable ones, need the graph-aware path
    if (from_pool || g_graph_allocs.find(ptr) != g_graph_allocs.end())
        wp_free_device_async(context, ptr);
    else
        wp_free_device_default(context, ptr);
#else
    int ordinal = wp_cuda_context_get_device_ordinal(context);

    // use stream-ordered allocator if available
    if (wp_cuda_device_is_mempool_supported(ordinal))
        wp_free_device_async(context, ptr);
    else
        wp_free_device_default(context, ptr);
#endif
}

void free_device_on_stream(void* context, void* ptr, void* stream)
{
    if (!ptr)
        return;

    int ordinal = wp_cuda_context_get_device_ordinal(context);
    if (!wp_cuda_device_is_mempool_supported(ordinal)) {
        wp_free_device_default(context, ptr);
        return;
    }

    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);
    bool is_legacy_stream = cuda_stream == NULL || cuda_stream == CU_STREAM_LEGACY;

    // Preserve graph-aware cleanup. Check the legacy stream first: querying its capture
    // status during a blocking-stream capture is invalid.
    if ((is_legacy_stream && !g_captures.empty()) || g_graph_allocs.find(ptr) != g_graph_allocs.end()
        || wp_cuda_stream_is_capturing(stream)) {
        wp_free_device_async(context, ptr);
        return;
    }

    if (g_alloc_tracker.enabled)
        g_alloc_tracker.record_free(ptr);

    check_cuda(cudaFreeAsync(ptr, cuda_stream));
}

void* wp_alloc_device_default(void* context, size_t s, const char* tag)
{
    ContextGuard guard(context);

    void* ptr = NULL;
    check_cuda(cudaMalloc(&ptr, s));

    if (g_alloc_tracker.enabled && ptr)
        g_alloc_tracker.record_alloc(ptr, s, ALLOC_KIND_DEVICE, wp_cuda_context_get_device_ordinal(context), tag);
    return ptr;
}

// UMA managed memory allocator — allocates via hipMallocManaged so the
// allocation is registered in warp.so's HIP runtime (not Python's ctypes one).
void* wp_alloc_managed_device(void* context, size_t s)
{
    ContextGuard guard(context);

    void* ptr = NULL;
    cudaError_t err = cudaMallocManaged(&ptr, s, cudaMemAttachGlobal);
    if (err != cudaSuccess || ptr == NULL) {
        return NULL;
    }
    return ptr;
}

void wp_free_managed_device(void* context, void* ptr)
{
    if (!ptr)
        return;
    ContextGuard guard(context);
    cudaFree(ptr);
}

void wp_free_device_default(void* context, void* ptr)
{
#if defined(__HIP_PLATFORM_AMD__)
    hip_pool_allocs_forget(ptr);
    hip_plain_fallback_forget(ptr);
#endif

    if (g_alloc_tracker.enabled && ptr)
        g_alloc_tracker.record_free(ptr);

    release_or_defer(ReleaseKind::DeviceFree, context, (uint64_t)ptr);
}

void* wp_alloc_device_async(void* context, size_t s, void* stream_, const char* tag)
{
    // stream-ordered allocations don't rely on the current context,
    // but we set the context here for consistent behaviour
    ContextGuard guard(context);

    CUstream stream;
    if (stream_ != WP_CURRENT_STREAM)
        stream = static_cast<CUstream>(stream_);
    else
        stream = get_current_stream(context);

#if defined(__HIP_PLATFORM_AMD__)
    // Opt-in stable capture allocations: pause the capture, allocate with the
    // plain allocator, resume. The graph then records no MEM_ALLOC node for
    // this buffer, so replays touch a stable address instead of re-executing
    // an allocation ROCm cannot reliably rematerialize (see
    // KNOWN_ISSUES-AMD.md). The graph owns the buffer until it is destroyed
    // and the user reference is gone, through the same GraphAllocInfo
    // handshake pool allocations use.
    if (wp_hip_stable_capture_allocs_enabled() && wp_cuda_stream_is_capturing(stream)) {
        // Resolve the owning capture through the stream when it is one Warp
        // manages; fall back to the id registry (kept current by the re-key
        // in resume_capture) for forked streams.
        CaptureInfo* stable_capture = NULL;
        StreamInfo* stable_stream_info = get_stream_info(stream);
        if (stable_stream_info && stable_stream_info->capture) {
            stable_capture = stable_stream_info->capture;
        } else {
            auto stable_capture_iter = g_captures.find(get_capture_id(stream));
            if (stable_capture_iter != g_captures.end())
                stable_capture = stable_capture_iter->second;
        }
        // Only intercept allocations made on the capture's origin stream:
        // pausing requires EndCapture on the origin, and ending the capture
        // from a forked stream is invalid. Forked-stream allocations keep the
        // pooled path (alloc nodes), which multi-stream captures used before
        // this opt-in existed.
        if (stable_capture && static_cast<CUstream>(stream) == stable_capture->stream) {
            // Pause/resume must run on the stream that began the capture. The
            // plain allocation itself is not stream-bound.
            CUstream origin_stream = stable_capture->stream;

            // HIP refuses to end a capture while a stream that an event wait
            // pulled into it still has unjoined work (hipErrorStreamCaptureUnjoined),
            // and a failed pause leaves the origin stream in capture state for
            // the rest of the process. Join every live fork into the origin
            // before the pause and fork it again after the resume, so its
            // later work stays in the capture; the added edges only order the
            // fork's work around the allocation. The events live until the
            // capture ends.
            std::vector<CUstream> live_forks;
            for (CUstream forked : stable_capture->forked_streams) {
                if (forked != origin_stream && wp_cuda_stream_is_capturing(forked))
                    live_forks.push_back(forked);
            }
            for (CUstream forked : live_forks) {
                CUevent join_event = NULL;
                if (!check_cu(cuEventCreate_f(&join_event, CU_EVENT_DISABLE_TIMING)))
                    return NULL;
                stable_capture->pause_events.push_back(join_event);
                if (!check_cu(cuEventRecordWithFlags_f(join_event, forked, CU_EVENT_RECORD_DEFAULT))
                    || !check_cu(cuStreamWaitEvent_f(origin_stream, join_event, CU_EVENT_WAIT_DEFAULT)))
                    return NULL;
            }

            void* graph = NULL;
            if (!wp_cuda_graph_pause_capture(context, origin_stream, &graph))
                return NULL;
            void* stable_ptr = wp_alloc_device_default(context, s, tag);
            if (!wp_cuda_graph_resume_capture(context, origin_stream, graph)) {
                wp_free_device_default(context, stable_ptr);
                return NULL;
            }
            for (CUstream forked : live_forks) {
                CUevent fork_event = NULL;
                if (!check_cu(cuEventCreate_f(&fork_event, CU_EVENT_DISABLE_TIMING)))
                    break;
                stable_capture->pause_events.push_back(fork_event);
                check_cu(cuEventRecordWithFlags_f(fork_event, origin_stream, CU_EVENT_RECORD_DEFAULT));
                check_cu(cuStreamWaitEvent_f(forked, fork_event, CU_EVENT_WAIT_DEFAULT));
            }
            if (stable_ptr) {
                GraphAllocInfo alloc_info;
                alloc_info.capture_id = stable_capture->id;
                alloc_info.context = context ? context : get_current_context();
                alloc_info.node = NULL;
                alloc_info.ref_exists = true;
                alloc_info.stable = true;
                g_graph_allocs[stable_ptr] = alloc_info;
            }
            return stable_ptr;
        }
    }
#endif  // defined(__HIP_PLATFORM_AMD__)

#if defined(__HIP_PLATFORM_AMD__)
    // HIP refuses a stream-ordered allocation on any stream while another
    // stream captures (hipErrorStreamCaptureUnsupported), where CUDA allows it
    // on a stream outside the capture. Serve those from the plain allocator
    // and remember them, so every free path returns them to it.
    // That is legal only when every active capture is in relaxed mode: in
    // the other modes HIP rejects the plain allocation too and the rejection
    // invalidates the capture, so the request is left to fail below, which
    // keeps the capture valid.
    if (!g_captures.empty() && !wp_cuda_stream_is_capturing(stream)) {
        bool all_relaxed = true;
        for (const auto& entry : g_captures)
            all_relaxed = all_relaxed && entry.second->mode == cudaStreamCaptureModeRelaxed;
        if (all_relaxed) {
            void* plain_ptr = wp_alloc_device_default(context, s, tag);
            if (plain_ptr) {
                std::lock_guard<std::mutex> guard(g_hip_pool_allocs_mutex);
                g_hip_plain_fallback_allocs.insert(plain_ptr);
            }
            return plain_ptr;
        }
    }
#endif  // defined(__HIP_PLATFORM_AMD__)

    void* ptr = NULL;
    check_cuda(cudaMallocAsync(&ptr, s, stream));

#if defined(__HIP_PLATFORM_AMD__)
    if (ptr) {
        std::lock_guard<std::mutex> guard(g_hip_pool_allocs_mutex);
        g_hip_pool_allocs.insert(ptr);
    }
#endif

    if (ptr) {
        // if the stream is capturing, the allocation requires special handling
        if (wp_cuda_stream_is_capturing(stream)) {
            // check if this is a known capture
            uint64_t capture_id = get_capture_id(stream);
            auto capture_iter = g_captures.find(capture_id);
            if (capture_iter != g_captures.end()) {
                // remember graph allocation details
                GraphAllocInfo alloc_info;
                alloc_info.capture_id = capture_id;
                alloc_info.context = context ? context : get_current_context();
                alloc_info.ref_exists = true;  // user reference created and returned here
                alloc_info.graph_destroyed = false;  // graph not destroyed yet

                // find the MemAllocNode that was just added
                std::vector<cudaGraphNode_t> deps;
                if (get_capture_dependencies(stream, deps)) {
                    for (cudaGraphNode_t node : deps) {
                        CUgraphNodeType node_type;
                        if (check_cu(cuGraphNodeGetType_f(node, &node_type))) {
                            if (node_type == CU_GRAPH_NODE_TYPE_MEM_ALLOC) {
                                cudaMemAllocNodeParams params;
                                if (check_cuda(cudaGraphMemAllocNodeGetParams(node, &params))) {
                                    if (params.dptr == ptr) {
                                        alloc_info.node = node;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                // Warn if the node is not found. This is unlikely and it's not a critical error,
                // but we must also handle this situation in wp_free_device_async().
                if (!alloc_info.node) {
                    fprintf(stderr, "Warp warning: %s: failed to find memory allocation node\n", __FUNCTION__);
                }

                g_graph_allocs[ptr] = alloc_info;
            } else {
                g_untracked_graph_allocs.insert(ptr);
            }
        }
    }

    if (g_alloc_tracker.enabled && ptr)
        g_alloc_tracker.record_alloc(ptr, s, ALLOC_KIND_DEVICE, wp_cuda_context_get_device_ordinal(context), tag);

    return ptr;
}

void* wp_alloc_device_managed(void* context, size_t s, const char* tag)
{
    ContextGuard guard(context);

    ContextInfo* context_info = get_context_info(context);
    if (!context_info || !context_info->device_info)
        return NULL;

    DeviceInfo* device_info = context_info->device_info;
    if (!device_info->managed_memory)
        return NULL;

    void* ptr = NULL;

    if (!check_cuda(cudaMallocManaged(&ptr, s, cudaMemAttachGlobal)))
        return NULL;

    if (g_alloc_tracker.enabled && ptr)
        g_alloc_tracker.record_alloc(ptr, s, ALLOC_KIND_DEVICE, wp_cuda_context_get_device_ordinal(context), tag);

    return ptr;
}

void wp_free_device_async(void* context, void* ptr, void** dbg_node_ret)
{
#if defined(__HIP_PLATFORM_AMD__)
    // a plain allocation made in place of a pool one goes back to the plain allocator
    if (hip_plain_fallback_forget(ptr)) {
        wp_free_device_default(context, ptr);
        return;
    }
    hip_pool_allocs_forget(ptr);
#endif

    if (g_alloc_tracker.enabled && ptr)
        g_alloc_tracker.record_free(ptr);

    // stream-ordered allocators generally don't rely on the current context,
    // but we set the context here for consistent behaviour
    ContextGuard guard(context);

    // NB: Stream-ordered deallocations are tricky, because the memory could still be used on another stream
    // or even multiple streams.  To avoid use-after-free errors, we need to ensure that all preceding work
    // completes before releasing the memory.  The strategy is different for regular stream-ordered allocations
    // and allocations made during graph capture.  See below for details.

    // check if this allocation was made during graph capture
    auto alloc_iter = g_graph_allocs.find(ptr);
    if (alloc_iter == g_graph_allocs.end()) {
        ReleaseKind kind
            = g_untracked_graph_allocs.erase(ptr) ? ReleaseKind::DeviceFreeAsyncUnmapped : ReleaseKind::DeviceFreeAsync;
        release_or_defer(kind, context, (uint64_t)ptr);
    } else {
        // get the graph allocation details
        GraphAllocInfo& alloc_info = alloc_iter->second;

#if defined(__HIP_PLATFORM_AMD__)
        if (alloc_info.stable) {
            // A stable allocation has no MEM_ALLOC node; the graph's kernels
            // read this address on every replay, so the buffer must outlive
            // the graph whether or not the capture is still active. Free it
            // only once the graph is gone, with the plain allocator that
            // created it.
            if (alloc_info.graph_destroyed) {
                release_or_defer(ReleaseKind::DeviceFree, context, (uint64_t)ptr);
                g_graph_allocs.erase(alloc_iter);
            } else {
                alloc_info.ref_exists = false;
            }
            return;
        }
#endif  // defined(__HIP_PLATFORM_AMD__)

        uint64_t capture_id = alloc_info.capture_id;

        // Check if the capture is still active on its stream. The second condition guards
        // against conditional body captures (wp.capture_if()/wp.capture_while()): while a
        // body graph is being captured, the owning capture is paused and its stream is
        // capturing the body graph under a different capture id. The allocation's node and
        // dependencies live in the paused parent graph, so a free node cannot be added
        // here; fall through and let the graph retain the allocation instead.
        // Note: the capture id is stable across pause/resume of the same graph, so this
        // path is taken again for frees that occur after the conditional completes.
        auto capture_iter = g_captures.find(capture_id);
        if (capture_iter != g_captures.end() && capture_id == get_capture_id(capture_iter->second->stream)) {
            CaptureInfo* capture = capture_iter->second;
            cudaGraph_t graph = get_capture_graph(capture->stream);
            if (!graph) {
                fprintf(stderr, "Warp warning: %s: failed to get capture graph\n", __FUNCTION__);
                g_graph_allocs.erase(alloc_iter);
                return;
            }

#if defined(__HIP_PLATFORM_AMD__)
            // hipGraphAddMemFreeNode rejects pointers that came from
            // hipMallocAsync during stream capture (hipErrorInvalidValue); it
            // accepts only pointers from hipGraphAddMemAllocNode on explicitly
            // constructed graphs. Freeing on the capturing stream instead lets
            // the capture machinery record the free as a proper graph node.
            if (wp_hip_graph_free_nodes_enabled()) {
                check_cuda(cudaFreeAsync(ptr, capture->stream));
                if (dbg_node_ret)
                    *dbg_node_ret = NULL;
                g_graph_allocs.erase(alloc_iter);
                return;
            }
#endif

            cudaGraphNode_t free_node = NULL;

            const bool add_free_node = alloc_info.node != NULL && wp_hip_graph_free_nodes_enabled();

            if (add_free_node) {
                // Find all leaf nodes that depend on the alloc node.
                std::vector<cudaGraphNode_t> alloc_leaf_nodes;
                if (!get_dependent_leaf_nodes(alloc_info.node, alloc_leaf_nodes)) {
                    fprintf(stderr, "Warp warning: %s: failed to get allocation-dependent nodes\n", __FUNCTION__);
                    g_graph_allocs.erase(alloc_iter);
                    return;
                }

                // Add a mem free node. All graph leaf nodes that are descendants of the alloc node
                // will be used as dependencies to ensure that all prior work completes before deallocating.
                // This works with both Warp-initiated and external captures and avoids the need to explicitly
                // track all streams used during the capture.
                if (!check_cuda(cudaGraphAddMemFreeNode(
                        &free_node, graph, alloc_leaf_nodes.data(), alloc_leaf_nodes.size(), ptr
                    ))) {
                    fprintf(stderr, "Warp warning: %s: failed to add a memory free node\n", __FUNCTION__);
                    g_graph_allocs.erase(alloc_iter);
                    return;
                }

                // Update the capture dependencies for affected child streams, if the streams are still alive.
                // Adding the MemFreeNode as a dependency allows the memory to be reused later,
                // leading to smaller graph memory footprints.
                // This creates an implicit synchronization point between all streams that
                // potentially depend on the allocation, but other streams are unaffected.
                // Implementation notes:
                // - Brute force search through all streams known to Warp, since we don't track
                //   which streams are part of a capture. FIXME?
                // - If a stream's frontier includes alloc-dependent nodes:
                //   - The free node already depends on these nodes
                //     (get_dependent_leaf_nodes() + cudaGraphAddMemFreeNode() above).
                //   - We replace all alloc-dependent deps with the new free node. Other deps remain unchanged.
                for (const auto& kv : g_streams) {
                    cudaStream_t other_stream = kv.first;
                    CUstreamCaptureStatus other_capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
                    uint64_t other_capture_id = 0;
                    const cudaGraphNode_t* other_capture_deps = NULL;
                    size_t other_dep_count = 0;
                    if (check_cu(cuStreamGetCaptureInfo_f(
                            other_stream, &other_capture_status, &other_capture_id, NULL, &other_capture_deps,
                            &other_dep_count
                        ))) {
                        // check if the other stream is part of the same capture
                        if (other_capture_status == CU_STREAM_CAPTURE_STATUS_ACTIVE && other_capture_id == capture_id) {
                            // check if the stream's frontier includes alloc-dependent nodes
                            if (contains_any(
                                    other_capture_deps, other_capture_deps + other_dep_count, alloc_leaf_nodes.begin(),
                                    alloc_leaf_nodes.end()
                                )) {
                                // Update the stream's capture deps. We replace all alloc-dependent deps with the new
                                // free node. Other deps remain unchanged.
                                std::vector<cudaGraphNode_t> new_deps { free_node };
                                for (size_t i = 0; i < other_dep_count; i++) {
                                    cudaGraphNode_t dep = other_capture_deps[i];
                                    if (std::find(alloc_leaf_nodes.begin(), alloc_leaf_nodes.end(), dep)
                                        == alloc_leaf_nodes.end()) {
                                        new_deps.push_back(dep);
                                    }
                                }
                                check_cu(cuStreamUpdateCaptureDependencies_f(
                                    other_stream, new_deps.data(), new_deps.size(), CU_STREAM_SET_CAPTURE_DEPENDENCIES
                                ));
                            }
                        }
                    }
                }
            } else {
                // Fallback if the allocation node was not found in wp_alloc_device_async().
                // Use all current leaf nodes as dependencies to ensure that all prior work completes before
                // deallocating. This produces correct graphs, but may introduce unnecessary stream serialization with
                // multi-stream captures.
                std::vector<cudaGraphNode_t> leaf_nodes;
                if (wp_hip_graph_free_nodes_enabled() && get_graph_leaf_nodes(graph, leaf_nodes)) {
                    if (check_cuda(
                            cudaGraphAddMemFreeNode(&free_node, graph, leaf_nodes.data(), leaf_nodes.size(), ptr)
                        )) {
                        check_cu(cuStreamUpdateCaptureDependencies_f(
                            capture->stream, &free_node, 1, CU_STREAM_SET_CAPTURE_DEPENDENCIES
                        ));
                    }
                }
            }

            // return the free node for testing/debugging
            if (dbg_node_ret)
                *dbg_node_ret = free_node;

            // we're done with this allocation, it's owned by the graph
            g_graph_allocs.erase(alloc_iter);
        } else {
            // The capture has ended, or it is paused while a conditional body graph is
            // being captured. If the owning graph was already destroyed, we can free the
            // pointer now.
            if (alloc_info.graph_destroyed) {
                release_or_defer(ReleaseKind::DeviceFreeAsyncUnmapped, context, (uint64_t)ptr);

                // we're done with this allocation
                g_graph_allocs.erase(alloc_iter);
            } else {
                // The graph still exists (or is still being captured).
                // Unreference the pointer so it will be deallocated once the graph instance
                // is destroyed. This keeps the memory alive for the lifetime of the graph,
                // which is required when the free occurs during conditional body capture:
                // the body may reference the allocation on any launch of the graph.
                alloc_info.ref_exists = false;
            }
        }
    }
}

bool wp_memcpy_h2d(void* context, void* dest, void* src, size_t n, void* stream)
{
    if (n == 0)
        return true;

    ContextGuard guard(context);

    CUstream cuda_stream;
    if (stream != WP_CURRENT_STREAM)
        cuda_stream = static_cast<CUstream>(stream);
    else
        cuda_stream = get_current_stream(context);

    begin_cuda_range(WP_TIMING_MEMCPY, cuda_stream, context, "memcpy HtoD");

    bool result = check_cuda(
        cudaMemcpyAsync(dest, src, n, cudaMemcpyDefault, cuda_stream)
    );  // cudaMemcpyDefault for managed ptr compat

    end_cuda_range(WP_TIMING_MEMCPY, cuda_stream);

    return result;
}

bool wp_memcpy_d2h(void* context, void* dest, void* src, size_t n, void* stream)
{
    if (n == 0)
        return true;

    ContextGuard guard(context);

    CUstream cuda_stream;
    if (stream != WP_CURRENT_STREAM)
        cuda_stream = static_cast<CUstream>(stream);
    else
        cuda_stream = get_current_stream(context);

    begin_cuda_range(WP_TIMING_MEMCPY, cuda_stream, context, "memcpy DtoH");

    bool result = check_cuda(
        cudaMemcpyAsync(dest, src, n, cudaMemcpyDefault, cuda_stream)
    );  // cudaMemcpyDefault for managed ptr compat

    end_cuda_range(WP_TIMING_MEMCPY, cuda_stream);

    return result;
}

bool wp_memcpy_d2d(void* context, void* dest, void* src, size_t n, void* stream)
{
    ContextGuard guard(context);

    CUstream cuda_stream;
    if (stream != WP_CURRENT_STREAM)
        cuda_stream = static_cast<CUstream>(stream);
    else
        cuda_stream = get_current_stream(context);

    begin_cuda_range(WP_TIMING_MEMCPY, cuda_stream, context, "memcpy DtoD");

    bool result = check_cuda(cudaMemcpyAsync(dest, src, n, cudaMemcpyDefault, cuda_stream));

    end_cuda_range(WP_TIMING_MEMCPY, cuda_stream);

    // APIC recording.
    // TODO: When execution becomes fully deferred (like the CPU path), move
    // CUDA-result checking to replay time (capture_launch / load+launch) and
    // make recording unconditional at capture time. For now we still execute
    // the CUDA op live under stream capture, but the record itself is API-
    // intent only and doesn't depend on the live call's result.
    APICState* apic_state = wp_apic_get_cuda_recording_state();
    if (apic_state && n > 0) {
        APICAddress dst_addr = apic_resolve_live_ptr(apic_state, (uint64_t)dest, n);
        APICAddress src_addr = apic_resolve_live_ptr(apic_state, (uint64_t)src, n);
        apic_record_memcpy_d2d(apic_state, dst_addr.region_id, dst_addr.offset, src_addr.region_id, src_addr.offset, n);
    }

    return result;
}

bool wp_memcpy_p2p(void* dst_context, void* dst, void* src_context, void* src, size_t n, void* stream)
{
    // ContextGuard guard(context);

    CUstream cuda_stream;
    if (stream != WP_CURRENT_STREAM)
        cuda_stream = static_cast<CUstream>(stream);
    else
        cuda_stream = get_current_stream(dst_context);

    // Notes:
    // - cuMemcpyPeerAsync() works fine with both regular and pooled allocations (cudaMalloc() and cudaMallocAsync(),
    // respectively)
    //   when not capturing a graph.
    // - cuMemcpyPeerAsync() is not supported during graph capture, so we must use cudaMemcpyAsync() with
    // kind=cudaMemcpyDefault.
    // - cudaMemcpyAsync() works fine with regular allocations, but doesn't work with pooled allocations
    //   unless mempool access has been enabled.
    // - There is no reliable way to check if mempool access is enabled during graph capture,
    //   because cudaMemPoolGetAccess() cannot be called during graph capture.
    // - CUDA will report error 1 (invalid argument) if cudaMemcpyAsync() is called but mempool access is not enabled.

    if (!wp_cuda_stream_is_capturing(stream)) {
        begin_cuda_range(WP_TIMING_MEMCPY, cuda_stream, get_stream_context(stream), "memcpy PtoP");

        bool result = check_cu(cuMemcpyPeerAsync_f(
            (CUdeviceptr)dst, (CUcontext)dst_context, (CUdeviceptr)src, (CUcontext)src_context, n, cuda_stream
        ));

        end_cuda_range(WP_TIMING_MEMCPY, cuda_stream);

        return result;
    } else {
        cudaError_t result = cudaSuccess;

        // cudaMemcpyAsync() is sensitive to the bound context to resolve pointer locations.
        // If fails with cudaErrorInvalidValue if it cannot resolve an argument.
        // We first try the copy in the destination context, then if it fails we retry in the source context.
        // The cudaErrorInvalidValue error doesn't cause graph capture to fail, so it's ok to retry.
        // Since this trial-and-error shenanigans only happens during capture, there
        // is no perf impact when the graph is launched.
        // For bonus points, this approach simplifies memory pool access requirements.
        // Access only needs to be enabled one way, either from the source device to the destination device
        // or vice versa.  Sometimes, when it's really quiet, you can actually hear my genius.
        {
            // try doing the copy in the destination context
            ContextGuard guard(dst_context);
            result = cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, cuda_stream);

            if (result != cudaSuccess) {
                // clear error in destination context
                ignore_cuda_error(cudaGetLastError());

                // try doing the copy in the source context
                ContextGuard guard(src_context);
                result = cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, cuda_stream);

                // clear error in source context
                ignore_cuda_error(cudaGetLastError());
            }
        }

        // If the copy failed, try to detect if mempool allocations are involved to generate a helpful error message.
        if (!check_cuda(result)) {
            if (result == cudaErrorInvalidValue && src != NULL && dst != NULL) {
                // check if either of the pointers was allocated from a mempool
                void* src_mempool = NULL;
                void* dst_mempool = NULL;
                ignore_cu_result(
                    cuPointerGetAttribute_f(&src_mempool, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, (CUdeviceptr)src)
                );
                ignore_cu_result(
                    cuPointerGetAttribute_f(&dst_mempool, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, (CUdeviceptr)dst)
                );
                ignore_cuda_error(cudaGetLastError());  // clear any errors
                // check if either of the pointers was allocated during graph capture
                auto src_alloc = g_graph_allocs.find(src);
                auto dst_alloc = g_graph_allocs.find(dst);
                if (src_mempool != NULL || src_alloc != g_graph_allocs.end() || dst_mempool != NULL
                    || dst_alloc != g_graph_allocs.end()) {
                    wp::append_error_string(
                        "*** CUDA mempool allocations were used in a peer-to-peer copy during graph capture."
                    );
                    wp::append_error_string(
                        "*** This operation fails if mempool access is not enabled between the peer devices."
                    );
                    wp::append_error_string(
                        "*** Either enable mempool access between the devices or use the default CUDA allocator"
                    );
                    wp::append_error_string("*** to pre-allocate the arrays before graph capture begins.");
                }
            }

            return false;
        }

        return true;
    }
}

bool wp_memcpy_batch(void* context, void** dsts, void** srcs, size_t* sizes, size_t count, void* stream)
{
    ContextGuard guard(context);

    CUstream cuda_stream;
    if (stream != WP_CURRENT_STREAM)
        cuda_stream = static_cast<CUstream>(stream);
    else
        cuda_stream = get_current_stream(context);

    begin_cuda_range(WP_TIMING_MEMCPY, cuda_stream, context, "memcpy batch");

    bool result = true;

#if WP_HAS_MEMCPY_BATCH
    bool use_batch = true;
#if !defined(__HIP_PLATFORM_AMD__)
    use_batch = (wp_cuda_driver_version() >= 12080);
#endif
    if (use_batch) {
        CUmemcpyAttributes attr = {};
        attr.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
        // attr.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;
        size_t attr_idx = 0;
        size_t fail_idx = 0;
        result = check_cuda(cuMemcpyBatchAsync_f(
            (CUdeviceptr*)dsts, (CUdeviceptr*)srcs, sizes, count, &attr, &attr_idx, 1, &fail_idx, cuda_stream
        ));
    } else {
        for (size_t i = 0; i < count; i++)
            result = result && check_cuda(cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, cuda_stream));
    }
#else
    for (size_t i = 0; i < count; i++)
        result = result && check_cuda(cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, cuda_stream));
#endif

    end_cuda_range(WP_TIMING_MEMCPY, cuda_stream);

    return result;
}


__global__ void memset_kernel(int* dest, int value, size_t n)
{
    const size_t tid
        = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);

    if (tid < n) {
        dest[tid] = value;
    }
}

bool wp_memset_device(void* context, void* dest, int value, size_t n, void* stream)
{
    // HIP returns hipErrorInvalidValue for zero-size or null-dest memset;
    // CUDA silently ignores these. Guard here for cross-platform compat.
    if (n == 0 || dest == nullptr)
        return true;

    // DEBUG ENABLED via env var WP_DEBUG_MEMSET=1
    static int debug_enabled = -1;
    if (debug_enabled == -1) {
        const char* e = getenv("WP_DEBUG_MEMSET");
        debug_enabled = (e && e[0] == '1') ? 1 : 0;
    }

    ContextGuard guard(context);

    // gfx1151 quirk: hipMemsetAsync rejects managed pointers in warp's context.
    // Use a compute kernel instead — runs on iGPU, no SDMA/stream restrictions.
    cudaPointerAttributes attr;
    cudaError_t pga_err = cudaPointerGetAttributes(&attr, dest);

    if (debug_enabled) {
        cudaStream_t cur_stream = get_current_stream();

#if defined(__HIP_PLATFORM_AMD__)
        // isManaged/allocationFlags exist only in HIP's pointer attributes
        fprintf(
            stderr,
            "[WP_DEBUG memset] dest=%p n=%zu val=%d | "
            "pga_err=%d attr.type=%d isManaged=%d device=%d "
            "devPtr=%p hostPtr=%p flags=0x%x | stream=%p\n",
            dest, n, value, (int)pga_err, (int)attr.type, (int)attr.isManaged, (int)attr.device, attr.devicePointer,
            attr.hostPointer, (unsigned)attr.allocationFlags, (void*)cur_stream
        );
#else
        fprintf(
            stderr,
            "[WP_DEBUG memset] dest=%p n=%zu val=%d | "
            "pga_err=%d attr.type=%d device=%d "
            "devPtr=%p hostPtr=%p | stream=%p\n",
            dest, n, value, (int)pga_err, (int)attr.type, (int)attr.device, attr.devicePointer, attr.hostPointer,
            (void*)cur_stream
        );
#endif
        fflush(stderr);
    }

    if (pga_err == cudaSuccess
#if defined(__HIP_PLATFORM_AMD__)
        && attr.type == hipMemoryTypeManaged)
#else
        && attr.type == cudaMemoryTypeManaged)
#endif
    {
        if (debug_enabled)
            fprintf(stderr, "[WP_DEBUG memset] -> MANAGED PATH (kernel fill)\n");
        // Word-fill via compute kernel. Allocations from CudaUmaHybridAllocator
        // are always page-aligned (>= 4096) and sizes are >= 64KB (4-byte aligned).
        const size_t num_words = n / 4;
        int word_value = (value & 0xFF);
        word_value |= (word_value << 8);
        word_value |= (word_value << 16);
        wp_launch_device(WP_CURRENT_CONTEXT, memset_kernel, num_words, ((int*)dest, word_value, num_words));

        if (debug_enabled) {
            cudaError_t after_err = cudaGetLastError();
            fprintf(stderr, "[WP_DEBUG memset] kernel launch err=%d\n", (int)after_err);
        }
        return true;
    }

    if (debug_enabled)
        fprintf(stderr, "[WP_DEBUG memset] -> STREAM PATH (cudaMemsetAsync)\n");

    cudaStream_t cuda_stream;
    if (stream != WP_CURRENT_STREAM)
        cuda_stream = static_cast<CUstream>(stream);
    else
        cuda_stream = get_current_stream();

    begin_cuda_range(WP_TIMING_MEMSET, cuda_stream, context, "memset");

    bool result = check_cuda(cudaMemsetAsync(dest, value, n, cuda_stream));

    end_cuda_range(WP_TIMING_MEMSET, cuda_stream);

    // APIC recording.
    // TODO: When execution becomes fully deferred (like the CPU path), move
    // CUDA-result checking to replay time (capture_launch / load+launch) and
    // make recording unconditional at capture time. For now we still execute
    // the CUDA op live under stream capture, but the record itself is API-
    // intent only and doesn't depend on the live call's result.
    APICState* apic_state = wp_apic_get_cuda_recording_state();
    if (apic_state && n > 0) {
        APICAddress addr = apic_resolve_live_ptr(apic_state, (uint64_t)dest, n);
        apic_record_memset(apic_state, addr.region_id, addr.offset, n, value);
    }
    return result;
}

// POD value buffer passed by value to fill kernels so they don't need to read the
// fill bytes from a device pointer (which would otherwise require host->device
// staging through capturable_tmp_alloc + pause/resume capture, which breaks under
// forked-stream and shared-graph captures). The bucket sizes trade off kernel
// instantiation count against support for reasonable user-defined struct dtypes.
constexpr size_t WP_FILL_VALUE_INLINE_BYTES_0 = 256;
constexpr size_t WP_FILL_VALUE_INLINE_BYTES_1 = 1024;
constexpr size_t WP_FILL_VALUE_INLINE_BYTES_2 = 3968;

template <size_t N> struct FillValue {
    uint8_t bytes[N];
};

template <size_t N> static FillValue<N> make_fill_value(const void* src, size_t srcsize)
{
    FillValue<N> value = {};
    memcpy(value.bytes, src, srcsize);
    return value;
}

// fill memory buffer with a value: generic memtile kernel using memcpy for each element
__global__ void memtile_kernel(void* dst, const void* src, size_t srcsize, size_t n)
{
    size_t tid = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
    if (tid < n) {
        memcpy((int8_t*)dst + srcsize * tid, src, srcsize);
    }
}

template <size_t N> __global__ void memtile_kernel_by_value(void* dst, FillValue<N> value, size_t srcsize, size_t n)
{
    size_t tid = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
    if (tid < n) {
        memcpy((int8_t*)dst + srcsize * tid, value.bytes, srcsize);
    }
}

template <size_t N> static void launch_memtile_kernel_by_value(void* dst, const void* src, size_t srcsize, size_t n)
{
    FillValue<N> value = make_fill_value<N>(src, srcsize);
    wp_launch_device(WP_CURRENT_CONTEXT, (memtile_kernel_by_value<N>), n, (dst, value, srcsize, n));
}

static bool launch_memtile_kernel_by_value(void* dst, const void* src, size_t srcsize, size_t n)
{
    if (srcsize <= WP_FILL_VALUE_INLINE_BYTES_0) {
        launch_memtile_kernel_by_value<WP_FILL_VALUE_INLINE_BYTES_0>(dst, src, srcsize, n);
        return true;
    }
    if (srcsize <= WP_FILL_VALUE_INLINE_BYTES_1) {
        launch_memtile_kernel_by_value<WP_FILL_VALUE_INLINE_BYTES_1>(dst, src, srcsize, n);
        return true;
    }
    if (srcsize <= WP_FILL_VALUE_INLINE_BYTES_2) {
        launch_memtile_kernel_by_value<WP_FILL_VALUE_INLINE_BYTES_2>(dst, src, srcsize, n);
        return true;
    }
    return false;
}

// this should be faster than memtile_kernel, but requires proper alignment of dst
template <typename T> __global__ void memtile_value_kernel(T* dst, T value, size_t n)
{
    size_t tid = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
    if (tid < n) {
        dst[tid] = value;
    }
}

// Record-and-execute a contiguous memtile (multi-byte arr.fill_) under CUDA APIC
// capture: record the fill value and destination into the byte stream, then fall
// through so the live tile issues onto the captured stream. Only small fills are
// recordable -- the value is embedded inline and replayed by value. Large fills
// (> WP_FILL_VALUE_INLINE_BYTES_2) use capturable_tmp_alloc (pause/resume +
// device staging) that the byte-stream rebuild cannot reproduce; the Python
// fill_() path rejects those under CUDA APIC capture, so they never reach here
// during a capture. No-op outside a CUDA APIC capture.
static void apic_capture_memtile_device(void* dst, const void* src, size_t srcsize, size_t n)
{
    APICState* state = wp_apic_get_cuda_recording_state();
    if (!state || n == 0 || srcsize == 0 || srcsize > WP_FILL_VALUE_INLINE_BYTES_2)
        return;
    // Guard the byte-span multiplication against overflow (srcsize is already
    // bounded above, so this is defensive) before resolving the region.
    if (n > (~static_cast<size_t>(0)) / srcsize)
        return;
    APICAddress addr = apic_resolve_live_ptr(state, reinterpret_cast<uint64_t>(dst), srcsize * n);
    apic_record_memtile(state, addr.region_id, addr.offset, static_cast<uint32_t>(srcsize), src, n);
}

void wp_memtile_device(void* context, void* dst, const void* src, size_t srcsize, size_t n)
{
    ContextGuard guard(context);

    apic_capture_memtile_device(dst, src, srcsize, n);

    size_t dst_addr = reinterpret_cast<size_t>(dst);
    size_t src_addr = reinterpret_cast<size_t>(src);

    // try memtile_value first because it should be faster, but we need to ensure proper alignment
    if (srcsize == 8 && (dst_addr & 7) == 0 && (src_addr & 7) == 0) {
        int64_t* p = reinterpret_cast<int64_t*>(dst);
        int64_t value = *reinterpret_cast<const int64_t*>(src);
        wp_launch_device(WP_CURRENT_CONTEXT, memtile_value_kernel, n, (p, value, n));
    } else if (srcsize == 4 && (dst_addr & 3) == 0 && (src_addr & 3) == 0) {
        int32_t* p = reinterpret_cast<int32_t*>(dst);
        int32_t value = *reinterpret_cast<const int32_t*>(src);
        wp_launch_device(WP_CURRENT_CONTEXT, memtile_value_kernel, n, (p, value, n));
    } else if (srcsize == 2 && (dst_addr & 1) == 0 && (src_addr & 1) == 0) {
        int16_t* p = reinterpret_cast<int16_t*>(dst);
        int16_t value = *reinterpret_cast<const int16_t*>(src);
        wp_launch_device(WP_CURRENT_CONTEXT, memtile_value_kernel, n, (p, value, n));
    } else if (srcsize == 1) {
        wp_memset_device(context, dst, *reinterpret_cast<const int8_t*>(src), n, WP_CURRENT_STREAM);
    } else if (!launch_memtile_kernel_by_value(dst, src, srcsize, n)) {
        // generic fallback for values too large to pass through kernel args
        void* value_devptr = NULL;  // fill value in device memory
        bool free_devptr = true;  // whether we need to free the memory

        if (!capturable_tmp_alloc(WP_CURRENT_CONTEXT, src, srcsize, &value_devptr, &free_devptr)) {
            fprintf(stderr, "Warp fill error: failed to copy value to device memory\n");
            return;
        }

        wp_launch_device(WP_CURRENT_CONTEXT, memtile_kernel, n, (dst, value_devptr, srcsize, n));

        if (free_devptr) {
            free_device_on_stream(WP_CURRENT_CONTEXT, value_devptr, get_current_stream());
        }
    }
}


static __global__ void array_copy_1d_kernel(
    void* dst,
    const void* src,
    size_t dst_stride,
    size_t src_stride,
    const int* dst_indices,
    const int* src_indices,
    size_t n,
    size_t elem_size
)
{
    size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (i < n) {
        size_t src_idx = src_indices ? src_indices[i] : i;
        size_t dst_idx = dst_indices ? dst_indices[i] : i;
        const char* p = (const char*)src + src_idx * src_stride;
        char* q = (char*)dst + dst_idx * dst_stride;
        memcpy(q, p, elem_size);
    }
}

static __global__ void array_copy_2d_kernel(
    void* dst,
    const void* src,
    wp::vec_t<2, size_t> dst_strides,
    wp::vec_t<2, size_t> src_strides,
    wp::vec_t<2, const int*> dst_indices,
    wp::vec_t<2, const int*> src_indices,
    wp::vec_t<2, size_t> shape,
    size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t i = tid / n;
    size_t j = tid % n;
    if (i < shape[0] /*&& j < shape[1]*/) {
        size_t src_idx0 = src_indices[0] ? src_indices[0][i] : i;
        size_t dst_idx0 = dst_indices[0] ? dst_indices[0][i] : i;
        size_t src_idx1 = src_indices[1] ? src_indices[1][j] : j;
        size_t dst_idx1 = dst_indices[1] ? dst_indices[1][j] : j;
        const char* p = (const char*)src + src_idx0 * src_strides[0] + src_idx1 * src_strides[1];
        char* q = (char*)dst + dst_idx0 * dst_strides[0] + dst_idx1 * dst_strides[1];
        memcpy(q, p, elem_size);
    }
}

static __global__ void array_copy_3d_kernel(
    void* dst,
    const void* src,
    wp::vec_t<3, size_t> dst_strides,
    wp::vec_t<3, size_t> src_strides,
    wp::vec_t<3, const int*> dst_indices,
    wp::vec_t<3, const int*> src_indices,
    wp::vec_t<3, size_t> shape,
    size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t o = shape[2];
    size_t i = tid / (n * o);
    size_t j = tid % (n * o) / o;
    size_t k = tid % o;
    if (i < shape[0] && j < shape[1] /*&& k < shape[2]*/) {
        size_t src_idx0 = src_indices[0] ? src_indices[0][i] : i;
        size_t dst_idx0 = dst_indices[0] ? dst_indices[0][i] : i;
        size_t src_idx1 = src_indices[1] ? src_indices[1][j] : j;
        size_t dst_idx1 = dst_indices[1] ? dst_indices[1][j] : j;
        size_t src_idx2 = src_indices[2] ? src_indices[2][k] : k;
        size_t dst_idx2 = dst_indices[2] ? dst_indices[2][k] : k;
        const char* p
            = (const char*)src + src_idx0 * src_strides[0] + src_idx1 * src_strides[1] + src_idx2 * src_strides[2];
        char* q = (char*)dst + dst_idx0 * dst_strides[0] + dst_idx1 * dst_strides[1] + dst_idx2 * dst_strides[2];
        memcpy(q, p, elem_size);
    }
}

static __global__ void array_copy_4d_kernel(
    void* dst,
    const void* src,
    wp::vec_t<4, size_t> dst_strides,
    wp::vec_t<4, size_t> src_strides,
    wp::vec_t<4, const int*> dst_indices,
    wp::vec_t<4, const int*> src_indices,
    wp::vec_t<4, size_t> shape,
    size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t o = shape[2];
    size_t p = shape[3];
    size_t i = tid / (n * o * p);
    size_t j = tid % (n * o * p) / (o * p);
    size_t k = tid % (o * p) / p;
    size_t l = tid % p;
    if (i < shape[0] && j < shape[1] && k < shape[2] /*&& l < shape[3]*/) {
        size_t src_idx0 = src_indices[0] ? src_indices[0][i] : i;
        size_t dst_idx0 = dst_indices[0] ? dst_indices[0][i] : i;
        size_t src_idx1 = src_indices[1] ? src_indices[1][j] : j;
        size_t dst_idx1 = dst_indices[1] ? dst_indices[1][j] : j;
        size_t src_idx2 = src_indices[2] ? src_indices[2][k] : k;
        size_t dst_idx2 = dst_indices[2] ? dst_indices[2][k] : k;
        size_t src_idx3 = src_indices[3] ? src_indices[3][l] : l;
        size_t dst_idx3 = dst_indices[3] ? dst_indices[3][l] : l;
        const char* p = (const char*)src + src_idx0 * src_strides[0] + src_idx1 * src_strides[1]
            + src_idx2 * src_strides[2] + src_idx3 * src_strides[3];
        char* q = (char*)dst + dst_idx0 * dst_strides[0] + dst_idx1 * dst_strides[1] + dst_idx2 * dst_strides[2]
            + dst_idx3 * dst_strides[3];
        memcpy(q, p, elem_size);
    }
}


static __global__ void array_copy_from_fabric_kernel(
    wp::fabricarray_t<void> src, void* dst_data, size_t dst_stride, const int* dst_indices, size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);

    if (tid < src.size) {
        size_t dst_idx = dst_indices ? dst_indices[tid] : tid;
        void* dst_ptr = (char*)dst_data + dst_idx * dst_stride;
        const void* src_ptr = fabricarray_element_ptr(src, tid, elem_size);
        memcpy(dst_ptr, src_ptr, elem_size);
    }
}

static __global__ void array_copy_from_fabric_indexed_kernel(
    wp::indexedfabricarray_t<void> src, void* dst_data, size_t dst_stride, const int* dst_indices, size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);

    if (tid < src.size) {
        size_t src_index = src.indices[tid];
        size_t dst_idx = dst_indices ? dst_indices[tid] : tid;
        void* dst_ptr = (char*)dst_data + dst_idx * dst_stride;
        const void* src_ptr = fabricarray_element_ptr(src.fa, src_index, elem_size);
        memcpy(dst_ptr, src_ptr, elem_size);
    }
}

static __global__ void array_copy_to_fabric_kernel(
    wp::fabricarray_t<void> dst, const void* src_data, size_t src_stride, const int* src_indices, size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);

    if (tid < dst.size) {
        size_t src_idx = src_indices ? src_indices[tid] : tid;
        const void* src_ptr = (const char*)src_data + src_idx * src_stride;
        void* dst_ptr = fabricarray_element_ptr(dst, tid, elem_size);
        memcpy(dst_ptr, src_ptr, elem_size);
    }
}

static __global__ void array_copy_to_fabric_indexed_kernel(
    wp::indexedfabricarray_t<void> dst,
    const void* src_data,
    size_t src_stride,
    const int* src_indices,
    size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);

    if (tid < dst.size) {
        size_t src_idx = src_indices ? src_indices[tid] : tid;
        const void* src_ptr = (const char*)src_data + src_idx * src_stride;
        size_t dst_idx = dst.indices[tid];
        void* dst_ptr = fabricarray_element_ptr(dst.fa, dst_idx, elem_size);
        memcpy(dst_ptr, src_ptr, elem_size);
    }
}


static __global__ void
array_copy_fabric_to_fabric_kernel(wp::fabricarray_t<void> dst, wp::fabricarray_t<void> src, size_t elem_size)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);

    if (tid < dst.size) {
        const void* src_ptr = fabricarray_element_ptr(src, tid, elem_size);
        void* dst_ptr = fabricarray_element_ptr(dst, tid, elem_size);
        memcpy(dst_ptr, src_ptr, elem_size);
    }
}


static __global__ void array_copy_fabric_to_fabric_indexed_kernel(
    wp::indexedfabricarray_t<void> dst, wp::fabricarray_t<void> src, size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);

    if (tid < dst.size) {
        const void* src_ptr = fabricarray_element_ptr(src, tid, elem_size);
        size_t dst_index = dst.indices[tid];
        void* dst_ptr = fabricarray_element_ptr(dst.fa, dst_index, elem_size);
        memcpy(dst_ptr, src_ptr, elem_size);
    }
}


static __global__ void array_copy_fabric_indexed_to_fabric_kernel(
    wp::fabricarray_t<void> dst, wp::indexedfabricarray_t<void> src, size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);

    if (tid < dst.size) {
        size_t src_index = src.indices[tid];
        const void* src_ptr = fabricarray_element_ptr(src.fa, src_index, elem_size);
        void* dst_ptr = fabricarray_element_ptr(dst, tid, elem_size);
        memcpy(dst_ptr, src_ptr, elem_size);
    }
}


static __global__ void array_copy_fabric_indexed_to_fabric_indexed_kernel(
    wp::indexedfabricarray_t<void> dst, wp::indexedfabricarray_t<void> src, size_t elem_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);

    if (tid < dst.size) {
        size_t src_index = src.indices[tid];
        size_t dst_index = dst.indices[tid];
        const void* src_ptr = fabricarray_element_ptr(src.fa, src_index, elem_size);
        void* dst_ptr = fabricarray_element_ptr(dst.fa, dst_index, elem_size);
        memcpy(dst_ptr, src_ptr, elem_size);
    }
}


WP_API bool wp_array_copy_device(void* context, void* dst, void* src, int dst_type, int src_type, int elem_size)
{
    if (!src || !dst)
        return false;

    const void* src_data = NULL;
    void* dst_data = NULL;
    int src_ndim = 0;
    int dst_ndim = 0;
    const int* src_shape = NULL;
    const int* dst_shape = NULL;
    const int* src_strides = NULL;
    const int* dst_strides = NULL;
    const int* const* src_indices = NULL;
    const int* const* dst_indices = NULL;

    const wp::fabricarray_t<void>* src_fabricarray = NULL;
    wp::fabricarray_t<void>* dst_fabricarray = NULL;

    const wp::indexedfabricarray_t<void>* src_indexedfabricarray = NULL;
    wp::indexedfabricarray_t<void>* dst_indexedfabricarray = NULL;

    const int* null_indices[wp::ARRAY_MAX_DIMS] = { NULL };

    if (src_type == wp::ARRAY_TYPE_REGULAR) {
        const wp::array_t<void>& src_arr = *static_cast<const wp::array_t<void>*>(src);
        src_data = src_arr.data;
        src_ndim = src_arr.ndim;
        src_shape = src_arr.shape.dims;
        src_strides = src_arr.strides;
        src_indices = null_indices;
    } else if (src_type == wp::ARRAY_TYPE_INDEXED) {
        const wp::indexedarray_t<void>& src_arr = *static_cast<const wp::indexedarray_t<void>*>(src);
        src_data = src_arr.arr.data;
        src_ndim = src_arr.arr.ndim;
        src_shape = src_arr.shape.dims;
        src_strides = src_arr.arr.strides;
        src_indices = src_arr.indices;
    } else if (src_type == wp::ARRAY_TYPE_FABRIC) {
        src_fabricarray = static_cast<const wp::fabricarray_t<void>*>(src);
        src_ndim = 1;
    } else if (src_type == wp::ARRAY_TYPE_FABRIC_INDEXED) {
        src_indexedfabricarray = static_cast<const wp::indexedfabricarray_t<void>*>(src);
        src_ndim = 1;
    } else {
        fprintf(stderr, "Warp copy error: Invalid array type (%d)\n", src_type);
        return false;
    }

    if (dst_type == wp::ARRAY_TYPE_REGULAR) {
        const wp::array_t<void>& dst_arr = *static_cast<const wp::array_t<void>*>(dst);
        dst_data = dst_arr.data;
        dst_ndim = dst_arr.ndim;
        dst_shape = dst_arr.shape.dims;
        dst_strides = dst_arr.strides;
        dst_indices = null_indices;
    } else if (dst_type == wp::ARRAY_TYPE_INDEXED) {
        const wp::indexedarray_t<void>& dst_arr = *static_cast<const wp::indexedarray_t<void>*>(dst);
        dst_data = dst_arr.arr.data;
        dst_ndim = dst_arr.arr.ndim;
        dst_shape = dst_arr.shape.dims;
        dst_strides = dst_arr.arr.strides;
        dst_indices = dst_arr.indices;
    } else if (dst_type == wp::ARRAY_TYPE_FABRIC) {
        dst_fabricarray = static_cast<wp::fabricarray_t<void>*>(dst);
        dst_ndim = 1;
    } else if (dst_type == wp::ARRAY_TYPE_FABRIC_INDEXED) {
        dst_indexedfabricarray = static_cast<wp::indexedfabricarray_t<void>*>(dst);
        dst_ndim = 1;
    } else {
        fprintf(stderr, "Warp copy error: Invalid array type (%d)\n", dst_type);
        return false;
    }

    if (src_ndim != dst_ndim) {
        fprintf(stderr, "Warp copy error: Incompatible array dimensionalities (%d and %d)\n", src_ndim, dst_ndim);
        return false;
    }

    ContextGuard guard(context);

    // handle fabric arrays
    if (dst_fabricarray) {
        size_t n = dst_fabricarray->size;
        if (src_fabricarray) {
            // copy from fabric to fabric
            if (src_fabricarray->size != n) {
                fprintf(stderr, "Warp copy error: Incompatible array sizes\n");
                return false;
            }
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_copy_fabric_to_fabric_kernel, n,
                (*dst_fabricarray, *src_fabricarray, elem_size)
            );
            return true;
        } else if (src_indexedfabricarray) {
            // copy from fabric indexed to fabric
            if (src_indexedfabricarray->size != n) {
                fprintf(stderr, "Warp copy error: Incompatible array sizes\n");
                return false;
            }
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_copy_fabric_indexed_to_fabric_kernel, n,
                (*dst_fabricarray, *src_indexedfabricarray, elem_size)
            );
            return true;
        } else {
            // copy to fabric
            if (size_t(src_shape[0]) != n) {
                fprintf(stderr, "Warp copy error: Incompatible array sizes\n");
                return false;
            }
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_copy_to_fabric_kernel, n,
                (*dst_fabricarray, src_data, src_strides[0], src_indices[0], elem_size)
            );
            return true;
        }
    }
    if (dst_indexedfabricarray) {
        size_t n = dst_indexedfabricarray->size;
        if (src_fabricarray) {
            // copy from fabric to fabric indexed
            if (src_fabricarray->size != n) {
                fprintf(stderr, "Warp copy error: Incompatible array sizes\n");
                return false;
            }
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_copy_fabric_to_fabric_indexed_kernel, n,
                (*dst_indexedfabricarray, *src_fabricarray, elem_size)
            );
            return true;
        } else if (src_indexedfabricarray) {
            // copy from fabric indexed to fabric indexed
            if (src_indexedfabricarray->size != n) {
                fprintf(stderr, "Warp copy error: Incompatible array sizes\n");
                return false;
            }
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_copy_fabric_indexed_to_fabric_indexed_kernel, n,
                (*dst_indexedfabricarray, *src_indexedfabricarray, elem_size)
            );
            return true;
        } else {
            // copy to fabric indexed
            if (size_t(src_shape[0]) != n) {
                fprintf(stderr, "Warp copy error: Incompatible array sizes\n");
                return false;
            }
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_copy_to_fabric_indexed_kernel, n,
                (*dst_indexedfabricarray, src_data, src_strides[0], src_indices[0], elem_size)
            );
            return true;
        }
    } else if (src_fabricarray) {
        // copy from fabric
        size_t n = src_fabricarray->size;
        if (size_t(dst_shape[0]) != n) {
            fprintf(stderr, "Warp copy error: Incompatible array sizes\n");
            return false;
        }
        wp_launch_device(
            WP_CURRENT_CONTEXT, array_copy_from_fabric_kernel, n,
            (*src_fabricarray, dst_data, dst_strides[0], dst_indices[0], elem_size)
        );
        return true;
    } else if (src_indexedfabricarray) {
        // copy from fabric indexed
        size_t n = src_indexedfabricarray->size;
        if (size_t(dst_shape[0]) != n) {
            fprintf(stderr, "Warp copy error: Incompatible array sizes\n");
            return false;
        }
        wp_launch_device(
            WP_CURRENT_CONTEXT, array_copy_from_fabric_indexed_kernel, n,
            (*src_indexedfabricarray, dst_data, dst_strides[0], dst_indices[0], elem_size)
        );
        return true;
    }

    size_t n = 1;
    for (int i = 0; i < src_ndim; i++) {
        if (src_shape[i] != dst_shape[i]) {
            fprintf(stderr, "Warp copy error: Incompatible array shapes\n");
            return false;
        }
        n *= src_shape[i];
    }

    switch (src_ndim) {
    case 1: {
        wp_launch_device(
            WP_CURRENT_CONTEXT, array_copy_1d_kernel, n,
            (dst_data, src_data, dst_strides[0], src_strides[0], dst_indices[0], src_indices[0], src_shape[0],
             elem_size)
        );
        break;
    }
    case 2: {
        wp::vec_t<2, size_t> shape_v(src_shape[0], src_shape[1]);
        wp::vec_t<2, size_t> src_strides_v(src_strides[0], src_strides[1]);
        wp::vec_t<2, size_t> dst_strides_v(dst_strides[0], dst_strides[1]);
        wp::vec_t<2, const int*> src_indices_v(src_indices[0], src_indices[1]);
        wp::vec_t<2, const int*> dst_indices_v(dst_indices[0], dst_indices[1]);

        wp_launch_device(
            WP_CURRENT_CONTEXT, array_copy_2d_kernel, n,
            (dst_data, src_data, dst_strides_v, src_strides_v, dst_indices_v, src_indices_v, shape_v, elem_size)
        );
        break;
    }
    case 3: {
        wp::vec_t<3, size_t> shape_v(src_shape[0], src_shape[1], src_shape[2]);
        wp::vec_t<3, size_t> src_strides_v(src_strides[0], src_strides[1], src_strides[2]);
        wp::vec_t<3, size_t> dst_strides_v(dst_strides[0], dst_strides[1], dst_strides[2]);
        wp::vec_t<3, const int*> src_indices_v(src_indices[0], src_indices[1], src_indices[2]);
        wp::vec_t<3, const int*> dst_indices_v(dst_indices[0], dst_indices[1], dst_indices[2]);

        wp_launch_device(
            WP_CURRENT_CONTEXT, array_copy_3d_kernel, n,
            (dst_data, src_data, dst_strides_v, src_strides_v, dst_indices_v, src_indices_v, shape_v, elem_size)
        );
        break;
    }
    case 4: {
        wp::vec_t<4, size_t> shape_v(src_shape[0], src_shape[1], src_shape[2], src_shape[3]);
        wp::vec_t<4, size_t> src_strides_v(src_strides[0], src_strides[1], src_strides[2], src_strides[3]);
        wp::vec_t<4, size_t> dst_strides_v(dst_strides[0], dst_strides[1], dst_strides[2], dst_strides[3]);
        wp::vec_t<4, const int*> src_indices_v(src_indices[0], src_indices[1], src_indices[2], src_indices[3]);
        wp::vec_t<4, const int*> dst_indices_v(dst_indices[0], dst_indices[1], dst_indices[2], dst_indices[3]);

        wp_launch_device(
            WP_CURRENT_CONTEXT, array_copy_4d_kernel, n,
            (dst_data, src_data, dst_strides_v, src_strides_v, dst_indices_v, src_indices_v, shape_v, elem_size)
        );
        break;
    }
    default:
        fprintf(stderr, "Warp copy error: invalid array dimensionality (%d)\n", src_ndim);
        return false;
    }

    return check_cuda(cudaGetLastError());
}


// "by_value" variants take the fill bytes inline through the kernel-arg buffer
// using a bucketed ``FillValue<N>`` POD. They are graph-capturable on any stream
// (no host->device staging). The ``const void*`` originals below are kept for the
// fallback case when the fill value is too large for kernel args.
template <size_t N>
static __global__ void array_fill_1d_kernel_by_value(
    void* data, size_t n, size_t stride, const int* indices, FillValue<N> value, size_t value_size
)
{
    size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (i < n) {
        size_t idx = indices ? indices[i] : i;
        char* p = (char*)data + idx * stride;
        memcpy(p, value.bytes, value_size);
    }
}

template <size_t N>
static __global__ void array_fill_2d_kernel_by_value(
    void* data,
    wp::vec_t<2, size_t> shape,
    wp::vec_t<2, size_t> strides,
    wp::vec_t<2, const int*> indices,
    FillValue<N> value,
    size_t value_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t i = tid / n;
    size_t j = tid % n;
    if (i < shape[0] /*&& j < shape[1]*/) {
        size_t idx0 = indices[0] ? indices[0][i] : i;
        size_t idx1 = indices[1] ? indices[1][j] : j;
        char* p = (char*)data + idx0 * strides[0] + idx1 * strides[1];
        memcpy(p, value.bytes, value_size);
    }
}

template <size_t N>
static __global__ void array_fill_3d_kernel_by_value(
    void* data,
    wp::vec_t<3, size_t> shape,
    wp::vec_t<3, size_t> strides,
    wp::vec_t<3, const int*> indices,
    FillValue<N> value,
    size_t value_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t o = shape[2];
    size_t i = tid / (n * o);
    size_t j = tid % (n * o) / o;
    size_t k = tid % o;
    if (i < shape[0] && j < shape[1] /*&& k < shape[2]*/) {
        size_t idx0 = indices[0] ? indices[0][i] : i;
        size_t idx1 = indices[1] ? indices[1][j] : j;
        size_t idx2 = indices[2] ? indices[2][k] : k;
        char* p = (char*)data + idx0 * strides[0] + idx1 * strides[1] + idx2 * strides[2];
        memcpy(p, value.bytes, value_size);
    }
}

template <size_t N>
static __global__ void array_fill_4d_kernel_by_value(
    void* data,
    wp::vec_t<4, size_t> shape,
    wp::vec_t<4, size_t> strides,
    wp::vec_t<4, const int*> indices,
    FillValue<N> value,
    size_t value_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t o = shape[2];
    size_t p = shape[3];
    size_t i = tid / (n * o * p);
    size_t j = tid % (n * o * p) / (o * p);
    size_t k = tid % (o * p) / p;
    size_t l = tid % p;
    if (i < shape[0] && j < shape[1] && k < shape[2] /*&& l < shape[3]*/) {
        size_t idx0 = indices[0] ? indices[0][i] : i;
        size_t idx1 = indices[1] ? indices[1][j] : j;
        size_t idx2 = indices[2] ? indices[2][k] : k;
        size_t idx3 = indices[3] ? indices[3][l] : l;
        char* p = (char*)data + idx0 * strides[0] + idx1 * strides[1] + idx2 * strides[2] + idx3 * strides[3];
        memcpy(p, value.bytes, value_size);
    }
}

template <size_t N>
static __global__ void
array_fill_fabric_kernel_by_value(wp::fabricarray_t<void> fa, FillValue<N> value, size_t value_size)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (tid < fa.size) {
        void* dst_ptr = fabricarray_element_ptr(fa, tid, value_size);
        memcpy(dst_ptr, value.bytes, value_size);
    }
}

template <size_t N>
static __global__ void
array_fill_fabric_indexed_kernel_by_value(wp::indexedfabricarray_t<void> ifa, FillValue<N> value, size_t value_size)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (tid < ifa.size) {
        size_t idx = size_t(ifa.indices[tid]);
        if (idx < ifa.fa.size) {
            void* dst_ptr = fabricarray_element_ptr(ifa.fa, idx, value_size);
            memcpy(dst_ptr, value.bytes, value_size);
        }
    }
}

template <size_t N>
static void launch_array_fill_by_value(
    void* data,
    int ndim,
    const int* shape,
    const int* strides,
    const int* const* indices,
    wp::fabricarray_t<void>* fa,
    wp::indexedfabricarray_t<void>* ifa,
    size_t n,
    const void* value_ptr,
    size_t value_size
)
{
    FillValue<N> value = make_fill_value<N>(value_ptr, value_size);

    if (fa) {
        wp_launch_device(WP_CURRENT_CONTEXT, (array_fill_fabric_kernel_by_value<N>), n, (*fa, value, value_size));
    } else if (ifa) {
        wp_launch_device(
            WP_CURRENT_CONTEXT, (array_fill_fabric_indexed_kernel_by_value<N>), n, (*ifa, value, value_size)
        );
    } else {
        switch (ndim) {
        case 1: {
            wp_launch_device(
                WP_CURRENT_CONTEXT, (array_fill_1d_kernel_by_value<N>), n,
                (data, shape[0], strides[0], indices[0], value, value_size)
            );
            break;
        }
        case 2: {
            wp::vec_t<2, size_t> shape_v(shape[0], shape[1]);
            wp::vec_t<2, size_t> strides_v(strides[0], strides[1]);
            wp::vec_t<2, const int*> indices_v(indices[0], indices[1]);
            wp_launch_device(
                WP_CURRENT_CONTEXT, (array_fill_2d_kernel_by_value<N>), n,
                (data, shape_v, strides_v, indices_v, value, value_size)
            );
            break;
        }
        case 3: {
            wp::vec_t<3, size_t> shape_v(shape[0], shape[1], shape[2]);
            wp::vec_t<3, size_t> strides_v(strides[0], strides[1], strides[2]);
            wp::vec_t<3, const int*> indices_v(indices[0], indices[1], indices[2]);
            wp_launch_device(
                WP_CURRENT_CONTEXT, (array_fill_3d_kernel_by_value<N>), n,
                (data, shape_v, strides_v, indices_v, value, value_size)
            );
            break;
        }
        case 4: {
            wp::vec_t<4, size_t> shape_v(shape[0], shape[1], shape[2], shape[3]);
            wp::vec_t<4, size_t> strides_v(strides[0], strides[1], strides[2], strides[3]);
            wp::vec_t<4, const int*> indices_v(indices[0], indices[1], indices[2], indices[3]);
            wp_launch_device(
                WP_CURRENT_CONTEXT, (array_fill_4d_kernel_by_value<N>), n,
                (data, shape_v, strides_v, indices_v, value, value_size)
            );
            break;
        }
        default:
            fprintf(stderr, "Warp fill error: invalid array dimensionality (%d)\n", ndim);
            break;
        }
    }
}

static bool launch_array_fill_by_value(
    void* data,
    int ndim,
    const int* shape,
    const int* strides,
    const int* const* indices,
    wp::fabricarray_t<void>* fa,
    wp::indexedfabricarray_t<void>* ifa,
    size_t n,
    const void* value_ptr,
    size_t value_size
)
{
    if (value_size <= WP_FILL_VALUE_INLINE_BYTES_0) {
        launch_array_fill_by_value<WP_FILL_VALUE_INLINE_BYTES_0>(
            data, ndim, shape, strides, indices, fa, ifa, n, value_ptr, value_size
        );
        return true;
    }
    if (value_size <= WP_FILL_VALUE_INLINE_BYTES_1) {
        launch_array_fill_by_value<WP_FILL_VALUE_INLINE_BYTES_1>(
            data, ndim, shape, strides, indices, fa, ifa, n, value_ptr, value_size
        );
        return true;
    }
    if (value_size <= WP_FILL_VALUE_INLINE_BYTES_2) {
        launch_array_fill_by_value<WP_FILL_VALUE_INLINE_BYTES_2>(
            data, ndim, shape, strides, indices, fa, ifa, n, value_ptr, value_size
        );
        return true;
    }
    return false;
}


// Original ``const void*`` kernels: read the fill bytes from a device pointer
// staged via ``capturable_tmp_alloc``. Used as a fallback for fill values too
// large to fit in the inline kernel-arg buffers.
// This path is graph-capturable only on the begin stream of a capture.

static __global__ void
array_fill_1d_kernel(void* data, size_t n, size_t stride, const int* indices, const void* value, size_t value_size)
{
    size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (i < n) {
        size_t idx = indices ? indices[i] : i;
        char* p = (char*)data + idx * stride;
        memcpy(p, value, value_size);
    }
}

static __global__ void array_fill_2d_kernel(
    void* data,
    wp::vec_t<2, size_t> shape,
    wp::vec_t<2, size_t> strides,
    wp::vec_t<2, const int*> indices,
    const void* value,
    size_t value_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t i = tid / n;
    size_t j = tid % n;
    if (i < shape[0] /*&& j < shape[1]*/) {
        size_t idx0 = indices[0] ? indices[0][i] : i;
        size_t idx1 = indices[1] ? indices[1][j] : j;
        char* p = (char*)data + idx0 * strides[0] + idx1 * strides[1];
        memcpy(p, value, value_size);
    }
}

static __global__ void array_fill_3d_kernel(
    void* data,
    wp::vec_t<3, size_t> shape,
    wp::vec_t<3, size_t> strides,
    wp::vec_t<3, const int*> indices,
    const void* value,
    size_t value_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t o = shape[2];
    size_t i = tid / (n * o);
    size_t j = tid % (n * o) / o;
    size_t k = tid % o;
    if (i < shape[0] && j < shape[1] /*&& k < shape[2]*/) {
        size_t idx0 = indices[0] ? indices[0][i] : i;
        size_t idx1 = indices[1] ? indices[1][j] : j;
        size_t idx2 = indices[2] ? indices[2][k] : k;
        char* p = (char*)data + idx0 * strides[0] + idx1 * strides[1] + idx2 * strides[2];
        memcpy(p, value, value_size);
    }
}

static __global__ void array_fill_4d_kernel(
    void* data,
    wp::vec_t<4, size_t> shape,
    wp::vec_t<4, size_t> strides,
    wp::vec_t<4, const int*> indices,
    const void* value,
    size_t value_size
)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    size_t n = shape[1];
    size_t o = shape[2];
    size_t p = shape[3];
    size_t i = tid / (n * o * p);
    size_t j = tid % (n * o * p) / (o * p);
    size_t k = tid % (o * p) / p;
    size_t l = tid % p;
    if (i < shape[0] && j < shape[1] && k < shape[2] /*&& l < shape[3]*/) {
        size_t idx0 = indices[0] ? indices[0][i] : i;
        size_t idx1 = indices[1] ? indices[1][j] : j;
        size_t idx2 = indices[2] ? indices[2][k] : k;
        size_t idx3 = indices[3] ? indices[3][l] : l;
        char* p = (char*)data + idx0 * strides[0] + idx1 * strides[1] + idx2 * strides[2] + idx3 * strides[3];
        memcpy(p, value, value_size);
    }
}

static __global__ void array_fill_fabric_kernel(wp::fabricarray_t<void> fa, const void* value, size_t value_size)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (tid < fa.size) {
        void* dst_ptr = fabricarray_element_ptr(fa, tid, value_size);
        memcpy(dst_ptr, value, value_size);
    }
}

static __global__ void
array_fill_fabric_indexed_kernel(wp::indexedfabricarray_t<void> ifa, const void* value, size_t value_size)
{
    size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (tid < ifa.size) {
        size_t idx = size_t(ifa.indices[tid]);
        if (idx < ifa.fa.size) {
            void* dst_ptr = fabricarray_element_ptr(ifa.fa, idx, value_size);
            memcpy(dst_ptr, value, value_size);
        }
    }
}


WP_API void wp_array_fill_device(void* context, void* arr_ptr, int arr_type, const void* value_ptr, int value_size)
{
    if (!arr_ptr || !value_ptr)
        return;

    void* data = NULL;
    int ndim = 0;
    const int* shape = NULL;
    const int* strides = NULL;
    const int* const* indices = NULL;

    wp::fabricarray_t<void>* fa = NULL;
    wp::indexedfabricarray_t<void>* ifa = NULL;

    const int* null_indices[wp::ARRAY_MAX_DIMS] = { NULL };

    if (arr_type == wp::ARRAY_TYPE_REGULAR) {
        wp::array_t<void>& arr = *static_cast<wp::array_t<void>*>(arr_ptr);
        data = arr.data;
        ndim = arr.ndim;
        shape = arr.shape.dims;
        strides = arr.strides;
        indices = null_indices;
    } else if (arr_type == wp::ARRAY_TYPE_INDEXED) {
        wp::indexedarray_t<void>& ia = *static_cast<wp::indexedarray_t<void>*>(arr_ptr);
        data = ia.arr.data;
        ndim = ia.arr.ndim;
        shape = ia.shape.dims;
        strides = ia.arr.strides;
        indices = ia.indices;
    } else if (arr_type == wp::ARRAY_TYPE_FABRIC) {
        fa = static_cast<wp::fabricarray_t<void>*>(arr_ptr);
    } else if (arr_type == wp::ARRAY_TYPE_FABRIC_INDEXED) {
        ifa = static_cast<wp::indexedfabricarray_t<void>*>(arr_ptr);
    } else {
        fprintf(stderr, "Warp fill error: Invalid array type id %d\n", arr_type);
        return;
    }

    size_t n = 1;
    for (int i = 0; i < ndim; i++)
        n *= shape[i];

    ContextGuard guard(context);

    // Record-and-execute a strided or indexed fill under CUDA APIC capture: record the
    // layout and value into the byte stream, then fall through so the live fill issues
    // onto the captured stream. Only values the by-value kernels take are recordable;
    // the Python fill_() path rejects larger ones under CUDA APIC capture. Recording
    // runs under the fill's context, so a fill on another device is not recorded.
    APICState* apic_state = wp_apic_get_cuda_recording_state();
    if (apic_state && (arr_type == wp::ARRAY_TYPE_REGULAR || arr_type == wp::ARRAY_TYPE_INDEXED) && value_size > 0
        && static_cast<size_t>(value_size) <= WP_FILL_VALUE_INLINE_BYTES_2) {
        apic_record_array_fill(
            apic_state, /*live=*/true, arr_ptr, arr_type, value_ptr, static_cast<uint32_t>(value_size)
        );
    }

    void* value_devptr = NULL;
    bool free_devptr = true;

    // Prefer inline-by-value kernels so graph capture does not need temporary
    // device storage. Oversized values fall back to the staged pointer kernels.
    if (launch_array_fill_by_value(
            data, ndim, shape, strides, indices, fa, ifa, n, value_ptr, static_cast<size_t>(value_size)
        )) {
        return;
    }

    if (!capturable_tmp_alloc(WP_CURRENT_CONTEXT, value_ptr, value_size, &value_devptr, &free_devptr)) {
        fprintf(stderr, "Warp fill error: failed to copy value to device memory\n");
        return;
    }

    if (fa) {
        // handle fabric arrays
        wp_launch_device(WP_CURRENT_CONTEXT, array_fill_fabric_kernel, n, (*fa, value_devptr, value_size));
    } else if (ifa) {
        // handle indexed fabric arrays
        wp_launch_device(WP_CURRENT_CONTEXT, array_fill_fabric_indexed_kernel, n, (*ifa, value_devptr, value_size));
    } else {
        // handle regular or indexed arrays
        switch (ndim) {
        case 1: {
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_fill_1d_kernel, n,
                (data, shape[0], strides[0], indices[0], value_devptr, value_size)
            );
            break;
        }
        case 2: {
            wp::vec_t<2, size_t> shape_v(shape[0], shape[1]);
            wp::vec_t<2, size_t> strides_v(strides[0], strides[1]);
            wp::vec_t<2, const int*> indices_v(indices[0], indices[1]);
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_fill_2d_kernel, n,
                (data, shape_v, strides_v, indices_v, value_devptr, value_size)
            );
            break;
        }
        case 3: {
            wp::vec_t<3, size_t> shape_v(shape[0], shape[1], shape[2]);
            wp::vec_t<3, size_t> strides_v(strides[0], strides[1], strides[2]);
            wp::vec_t<3, const int*> indices_v(indices[0], indices[1], indices[2]);
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_fill_3d_kernel, n,
                (data, shape_v, strides_v, indices_v, value_devptr, value_size)
            );
            break;
        }
        case 4: {
            wp::vec_t<4, size_t> shape_v(shape[0], shape[1], shape[2], shape[3]);
            wp::vec_t<4, size_t> strides_v(strides[0], strides[1], strides[2], strides[3]);
            wp::vec_t<4, const int*> indices_v(indices[0], indices[1], indices[2], indices[3]);
            wp_launch_device(
                WP_CURRENT_CONTEXT, array_fill_4d_kernel, n,
                (data, shape_v, strides_v, indices_v, value_devptr, value_size)
            );
            break;
        }
        default:
            fprintf(stderr, "Warp fill error: invalid array dimensionality (%d)\n", ndim);
            break;
        }
    }

    if (free_devptr) {
        free_device_on_stream(WP_CURRENT_CONTEXT, value_devptr, get_current_stream());
    }
}

// Record an array_scan into the APIC byte stream during a CUDA capture, then
// fall through so the live device scan still issues onto the captured stream
// (record-and-execute). Unlike the CPU host path (record-only), the CUDA op
// must execute so the driver captures it into the native graph; the byte
// stream additionally carries it for persistent .wrp save/load. No-op outside
// a CUDA APIC capture (wp_apic_get_cuda_recording_state returns null, including
// during a CPU-targeted capture and during graph rebuild).
static void apic_capture_array_scan_device(
    uint64_t in, uint64_t out, int len, int in_stride, int out_stride, int type_len, uint8_t dtype, bool inclusive
)
{
    APICState* state = wp_apic_get_cuda_recording_state();
    if (!state || len <= 0)
        return;
    uint64_t scalar_size = apic_type_size(dtype);
    uint64_t src_bytes = apic_strided_access_bytes(len, in_stride, type_len, scalar_size);
    uint64_t dst_bytes = apic_strided_access_bytes(len, out_stride, type_len, scalar_size);
    if (src_bytes == 0 || dst_bytes == 0)
        return;
    APICAddress dst_addr = apic_resolve_live_ptr(state, out, dst_bytes);
    APICAddress src_addr = apic_resolve_live_ptr(state, in, src_bytes);
    apic_record_scan(
        state, dst_addr.region_id, dst_addr.offset, src_addr.region_id, src_addr.offset, static_cast<uint32_t>(len),
        in_stride, out_stride, type_len, dtype, inclusive ? uint8_t(1) : uint8_t(0)
    );
}

bool wp_array_scan_int_device(
    uint64_t in,
    uint64_t out,
    int len,
    int in_stride,
    int out_stride,
    int type_len,
    bool inclusive,
    uint64_t temp_storage,
    size_t temp_storage_bytes
)
{
    apic_capture_array_scan_device(in, out, len, in_stride, out_stride, type_len, APIC_TYPE_INT32, inclusive);
    return scan_device(
        (const int*)in, (int*)out, len, in_stride, out_stride, type_len, inclusive, (void*)temp_storage,
        temp_storage_bytes
    );
}

bool wp_array_scan_int_device_temp_storage_size(void* context, int len, size_t* temp_storage_bytes)
{
    return scan_device_temp_storage_size<int>(context, len, temp_storage_bytes);
}

bool wp_array_scan_int64_device(
    uint64_t in,
    uint64_t out,
    int len,
    int in_stride,
    int out_stride,
    int type_len,
    bool inclusive,
    uint64_t temp_storage,
    size_t temp_storage_bytes
)
{
    apic_capture_array_scan_device(in, out, len, in_stride, out_stride, type_len, APIC_TYPE_INT64, inclusive);
    return scan_device(
        (const int64_t*)in, (int64_t*)out, len, in_stride, out_stride, type_len, inclusive, (void*)temp_storage,
        temp_storage_bytes
    );
}

bool wp_array_scan_int64_device_temp_storage_size(void* context, int len, size_t* temp_storage_bytes)
{
    return scan_device_temp_storage_size<int64_t>(context, len, temp_storage_bytes);
}

bool wp_array_scan_float_device(
    uint64_t in,
    uint64_t out,
    int len,
    int in_stride,
    int out_stride,
    int type_len,
    bool inclusive,
    uint64_t temp_storage,
    size_t temp_storage_bytes
)
{
    apic_capture_array_scan_device(in, out, len, in_stride, out_stride, type_len, APIC_TYPE_FLOAT32, inclusive);
    return scan_device(
        (const float*)in, (float*)out, len, in_stride, out_stride, type_len, inclusive, (void*)temp_storage,
        temp_storage_bytes
    );
}

bool wp_array_scan_float_device_temp_storage_size(void* context, int len, size_t* temp_storage_bytes)
{
    return scan_device_temp_storage_size<float>(context, len, temp_storage_bytes);
}

bool wp_array_scan_double_device(
    uint64_t in,
    uint64_t out,
    int len,
    int in_stride,
    int out_stride,
    int type_len,
    bool inclusive,
    uint64_t temp_storage,
    size_t temp_storage_bytes
)
{
    apic_capture_array_scan_device(in, out, len, in_stride, out_stride, type_len, APIC_TYPE_FLOAT64, inclusive);
    return scan_device(
        (const double*)in, (double*)out, len, in_stride, out_stride, type_len, inclusive, (void*)temp_storage,
        temp_storage_bytes
    );
}

bool wp_array_scan_double_device_temp_storage_size(void* context, int len, size_t* temp_storage_bytes)
{
    return scan_device_temp_storage_size<double>(context, len, temp_storage_bytes);
}

int wp_cuda_driver_version()
{
    int version;
    if (check_cu(cuDriverGetVersion_f(&version)))
        return version;
    else
        return 0;
}

int wp_cuda_toolkit_version() { return CUDA_VERSION; }

int wp_nvrtc_version()
{
#if defined(__HIP_PLATFORM_AMD__)
    // hipRTC doesn't expose a version function with the same signature; report toolkit version
    return HIP_VERSION;
#else
    int major = 0, minor = 0;
    nvrtcVersion(&major, &minor);
    return major * 1000 + minor * 10;
#endif
}

const char* wp_libmathdx_version()
{
#if WP_ENABLE_MATHDX && !defined(__HIP_PLATFORM_AMD__)
    static char version[64];
    snprintf(version, sizeof(version), "%d.%d.%d", LIBMATHDX_VER_MAJOR, LIBMATHDX_VER_MINOR, LIBMATHDX_VER_PATCH);
    return version;
#else
    return "";
#endif
}

bool wp_cuda_driver_is_initialized() { return is_cuda_driver_initialized(); }

int wp_nvrtc_supported_arch_count()
{
    int count;
    if (check_nvrtc(nvrtcGetNumSupportedArchs(&count)))
        return count;
    else
        return 0;
}

void wp_nvrtc_supported_archs(int* archs)
{
    if (archs) {
        check_nvrtc(nvrtcGetSupportedArchs(archs));
    }
}

int wp_cuda_device_get_count()
{
    int count = 0;
    check_cu(cuDeviceGetCount_f(&count));
    return count;
}

void* wp_cuda_device_get_primary_context(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size())) {
        DeviceInfo& device_info = g_devices[ordinal];

        // acquire the primary context if we haven't already
        if (!device_info.primary_context)
            check_cu(cuDevicePrimaryCtxRetain_f(&device_info.primary_context, device_info.device));

        return device_info.primary_context;
    }

    return NULL;
}

const char* wp_cuda_device_get_name(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].name;
    return NULL;
}

const char* wp_cuda_device_get_arch(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].arch_str;
    return NULL;
}

int wp_cuda_device_get_sm_count(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].sm_count;
    return 0;
}

int wp_cuda_device_get_max_shared_memory(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].max_smem_bytes;
    return 0;
}

void wp_cuda_device_get_uuid(int ordinal, char uuid[16])
{
    memcpy(uuid, g_devices[ordinal].uuid.bytes, sizeof(char) * 16);
}

int wp_cuda_device_get_pci_domain_id(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].pci_domain_id;
    return -1;
}

int wp_cuda_device_get_pci_bus_id(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].pci_bus_id;
    return -1;
}

int wp_cuda_device_get_pci_device_id(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].pci_device_id;
    return -1;
}

int wp_cuda_device_is_uva(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].is_uva;
    return 0;
}

int wp_cuda_device_get_pageable_memory_access(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].pageable_memory_access;
    return 0;
}

int wp_cuda_device_get_direct_managed_mem_access_from_host(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].direct_managed_mem_access_from_host;
    return 0;
}

int wp_cuda_device_get_host_native_atomic_supported(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].host_native_atomic_supported;
    return 0;
}

int wp_cuda_device_get_managed_memory_supported(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].managed_memory;
    return 0;
}

int wp_cuda_device_get_concurrent_managed_access_supported(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].concurrent_managed_access;
    return 0;
}

int wp_cuda_pointer_get_memory_kind(void* context, void* ptr)
{
    if (!ptr)
        return WP_MEMORY_KIND_UNKNOWN;

    ContextGuard guard(context);

    unsigned int is_managed = 0;
    CUresult managed_result
        = cuPointerGetAttribute_f(&is_managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, reinterpret_cast<CUdeviceptr>(ptr));
    if (managed_result != CUDA_SUCCESS)
        return WP_MEMORY_KIND_UNKNOWN;
    if (is_managed)
        return WP_MEMORY_KIND_CUDA_MANAGED;

    unsigned int memory_type = 0;
    CUresult memory_type_result
        = cuPointerGetAttribute_f(&memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, reinterpret_cast<CUdeviceptr>(ptr));
    if (memory_type_result != CUDA_SUCCESS)
        return WP_MEMORY_KIND_UNKNOWN;

    if (memory_type == CU_MEMORYTYPE_HOST)
        return WP_MEMORY_KIND_PINNED;

    if (memory_type != CU_MEMORYTYPE_DEVICE)
        return WP_MEMORY_KIND_UNKNOWN;

    CUmemoryPool mempool = NULL;
    CUresult mempool_result
        = cuPointerGetAttribute_f(&mempool, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, reinterpret_cast<CUdeviceptr>(ptr));
    if (mempool_result != CUDA_SUCCESS)
        return WP_MEMORY_KIND_CUDA_DEVICE;

    if (mempool)
        return WP_MEMORY_KIND_CUDA_MEMPOOL;

    return WP_MEMORY_KIND_CUDA_DEVICE;
}

// Mark a managed range coarse-grained. Returns 1 on success, 0 otherwise.
//
// The hardware float atomic (global_atomic_add_f32) is executed in the GPU's L2
// cache. Host-coherent (fine-grained) pages are mapped so device accesses bypass
// L2, which leaves that instruction with nothing to execute on: it retires
// silently and discards every update, measurably losing 100% of a contended sum.
// Integer atomics are unaffected because the fabric implements them, and the
// compare-and-swap paths are unaffected because they are integer operations.
//
// Coarse-grained managed memory is cached in L2, so the float atomic works, and
// it stays host-readable at synchronization boundaries, which is all a readback
// needs. The trade is that it is no longer coherent with concurrent CPU access
// while a kernel runs.
int wp_cuda_set_memory_coarse_grain(void* context, void* ptr, size_t size)
{
#if defined(__HIP_PLATFORM_AMD__)
    if (!ptr || size == 0)
        return 0;

    ContextGuard guard(context);

    // Only managed ranges. hipMemAdvise will otherwise happily re-map ordinary
    // host memory, which is not this function's business and would change the
    // coherence of an allocation Warp does not own.
    unsigned int is_managed = 0;
    CUresult managed_result
        = cuPointerGetAttribute_f(&is_managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, reinterpret_cast<CUdeviceptr>(ptr));
    if (managed_result != CUDA_SUCCESS || !is_managed)
        return 0;

    int ordinal = wp_cuda_context_get_device_ordinal(context);
    return hip_call_ok(hipMemAdvise(ptr, size, hipMemAdviseSetCoarseGrain, ordinal)) ? 1 : 0;
#else
    (void)context;
    (void)ptr;
    (void)size;
    return 0;
#endif
}

int wp_cuda_device_is_uma(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].is_uma;
    return 0;
}

int wp_cuda_device_is_mempool_supported(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].is_mempool_supported;
    return 0;
}

int wp_cuda_device_is_ipc_supported(int ordinal)
{
    if (ordinal >= 0 && ordinal < int(g_devices.size()))
        return g_devices[ordinal].is_ipc_supported;
    return 0;
}

int wp_cuda_device_set_mempool_release_threshold(int ordinal, uint64_t threshold)
{
    if (ordinal < 0 || ordinal > int(g_devices.size())) {
        fprintf(stderr, "Invalid device ordinal %d\n", ordinal);
        return 0;
    }

    if (!g_devices[ordinal].is_mempool_supported)
        return 0;

    cudaMemPool_t pool;
    if (!check_cuda(cudaDeviceGetDefaultMemPool(&pool, ordinal))) {
        fprintf(stderr, "Warp error: Failed to get memory pool on device %d\n", ordinal);
        return 0;
    }

    if (!check_cuda(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold))) {
        fprintf(stderr, "Warp error: Failed to set memory pool attribute on device %d\n", ordinal);
        return 0;
    }

    return 1;  // success
}

uint64_t wp_cuda_device_get_mempool_release_threshold(int ordinal)
{
    if (ordinal < 0 || ordinal > int(g_devices.size())) {
        fprintf(stderr, "Invalid device ordinal %d\n", ordinal);
        return 0;
    }

    if (!g_devices[ordinal].is_mempool_supported)
        return 0;

    cudaMemPool_t pool;
    if (!check_cuda(cudaDeviceGetDefaultMemPool(&pool, ordinal))) {
        fprintf(stderr, "Warp error: Failed to get memory pool on device %d\n", ordinal);
        return 0;
    }

    uint64_t threshold = 0;
    if (!check_cuda(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold))) {
        fprintf(stderr, "Warp error: Failed to get memory pool release threshold on device %d\n", ordinal);
        return 0;
    }

    return threshold;
}

uint64_t wp_cuda_device_get_mempool_used_mem_current(int ordinal)
{
    if (ordinal < 0 || ordinal > int(g_devices.size())) {
        fprintf(stderr, "Invalid device ordinal %d\n", ordinal);
        return 0;
    }

    if (!g_devices[ordinal].is_mempool_supported)
        return 0;

    cudaMemPool_t pool;
    if (!check_cuda(cudaDeviceGetDefaultMemPool(&pool, ordinal))) {
        fprintf(stderr, "Warp error: Failed to get memory pool on device %d\n", ordinal);
        return 0;
    }

    uint64_t mem_used = 0;
    if (!check_cuda(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &mem_used))) {
        fprintf(
            stderr, "Warp error: Failed to get amount of currently used memory from the memory pool on device %d\n",
            ordinal
        );
        return 0;
    }

    return mem_used;
}

uint64_t wp_cuda_device_get_mempool_used_mem_high(int ordinal)
{
    if (ordinal < 0 || ordinal > int(g_devices.size())) {
        fprintf(stderr, "Invalid device ordinal %d\n", ordinal);
        return 0;
    }

    if (!g_devices[ordinal].is_mempool_supported)
        return 0;

    cudaMemPool_t pool;
    if (!check_cuda(cudaDeviceGetDefaultMemPool(&pool, ordinal))) {
        fprintf(stderr, "Warp error: Failed to get memory pool on device %d\n", ordinal);
        return 0;
    }

    uint64_t mem_high_water_mark = 0;
    if (!check_cuda(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &mem_high_water_mark))) {
        fprintf(
            stderr, "Warp error: Failed to get memory usage high water mark from the memory pool on device %d\n",
            ordinal
        );
        return 0;
    }

    return mem_high_water_mark;
}

uint64_t wp_cuda_device_get_graph_mem_current(int ordinal)
{
    if (ordinal < 0 || ordinal >= int(g_devices.size())) {
        fprintf(stderr, "Invalid device ordinal %d\n", ordinal);
        return 0;
    }

    uint64_t mem_used = 0;
    if (!check_cuda(cudaDeviceGetGraphMemAttribute(ordinal, cudaGraphMemAttrUsedMemCurrent, &mem_used))) {
        fprintf(stderr, "Warp error: Failed to get graph memory usage on device %d\n", ordinal);
        return 0;
    }

    return mem_used;
}

void wp_cuda_device_graph_mem_trim(int ordinal)
{
    if (ordinal < 0 || ordinal >= int(g_devices.size())) {
        fprintf(stderr, "Invalid device ordinal %d\n", ordinal);
        return;
    }

    if (!check_cuda(cudaDeviceGraphMemTrim(ordinal))) {
        fprintf(stderr, "Warp error: Failed to trim graph memory on device %d\n", ordinal);
    }
}

void wp_cuda_device_get_memory_info(int ordinal, size_t* free_mem, size_t* total_mem)
{
    // use temporary storage if user didn't specify pointers
    size_t tmp_free_mem, tmp_total_mem;

    if (free_mem)
        *free_mem = 0;
    else
        free_mem = &tmp_free_mem;

    if (total_mem)
        *total_mem = 0;
    else
        total_mem = &tmp_total_mem;

    if (ordinal >= 0 && ordinal < int(g_devices.size())) {
        if (g_devices[ordinal].primary_context) {
            ContextGuard guard(g_devices[ordinal].primary_context, true);
            check_cu(cuMemGetInfo_f(free_mem, total_mem));
        } else {
            // if we haven't acquired the primary context yet, acquire it temporarily
            CUcontext primary_context = NULL;
            check_cu(cuDevicePrimaryCtxRetain_f(&primary_context, g_devices[ordinal].device));
            {
                ContextGuard guard(primary_context, true);
                check_cu(cuMemGetInfo_f(free_mem, total_mem));
            }
            check_cu(cuDevicePrimaryCtxRelease_f(g_devices[ordinal].device));
        }
    }
}


void* wp_cuda_context_get_current() { return get_current_context(); }

void wp_cuda_context_set_current(void* context)
{
    CUcontext ctx = static_cast<CUcontext>(context);
    CUcontext prev_ctx = NULL;
    check_cu(cuCtxGetCurrent_f(&prev_ctx));
    if (ctx != prev_ctx) {
        check_cu(cuCtxSetCurrent_f(ctx));
    }
}

void wp_cuda_context_push_current(void* context) { check_cu(cuCtxPushCurrent_f(static_cast<CUcontext>(context))); }

void wp_cuda_context_pop_current()
{
    CUcontext context;
    check_cu(cuCtxPopCurrent_f(&context));
}

void* wp_cuda_context_create(int device_ordinal)
{
#if defined(__HIP_PLATFORM_AMD__)
    // HIP has one context per device: hipCtxCreate() hands back the device's primary context, so a "new"
    // context would alias the one Warp already uses for the device, and destroying it would destroy that.
    (void)device_ordinal;
    wp::set_error_string("Warp error: HIP has one context per device; a secondary context cannot be created");
    return NULL;
#else
    CUcontext ctx = NULL;
    CUdevice device;
    if (check_cu(cuDeviceGet_f(&device, device_ordinal)))
        check_cu(cuCtxCreate_f(&ctx, 0, device));
    return ctx;
#endif
}

void wp_cuda_context_destroy(void* context)
{
    if (context) {
        CUcontext ctx = static_cast<CUcontext>(context);

        // ensure this is not the current context
        if (ctx == wp_cuda_context_get_current())
            wp_cuda_context_set_current(NULL);

        // release the radix sort side stream associated with this context
        radix_sort_context_release(context);

        // release the cached info about this context
        ContextInfo* info = get_context_info(ctx);
        void* device_context = NULL;
        if (info) {
            if (info->device_info)
                device_context = wp_cuda_device_get_primary_context(info->device_info->ordinal);

            if (info->stream)
                check_cu(cuStreamDestroy_f(info->stream));

            if (info->conditional_module)
                check_cu(cuModuleUnload_f(info->conditional_module));

            g_contexts.erase(ctx);
        }

        discard_deferred_releases(context, device_context);
#if defined(__HIP_PLATFORM_AMD__)
        wp_descriptor_pool_release(ctx);
#endif

        check_cu(cuCtxDestroy_f(ctx));
    }
}

bool wp_cuda_context_synchronize(void* context)
{
    ContextGuard guard(context);

    // Report failures from earlier asynchronous work before running deferred actions,
    // which would replace the error string. Pending actions run after the next
    // successful synchronization or graph capture.
    if (!check_cu(cuCtxSynchronize_f()))
        return false;

    if (!context)
        context = get_current_context();

    if (run_deferred_actions(context) > 0) {
        // ensure deferred asynchronous operations complete
        return check_cu(cuCtxSynchronize_f());
    }

    // check_cuda(cudaDeviceGraphMemTrim(wp_cuda_context_get_device_ordinal(context)));

    return true;
}

bool wp_cuda_profiler_start(void* context)
{
    ContextGuard guard(context, true);
    return check_cu(cuProfilerStart_f());
}

bool wp_cuda_profiler_stop(void* context)
{
    ContextGuard guard(context, true);
    return check_cu(cuProfilerStop_f());
}

uint64_t wp_cuda_context_check(void* context)
{
    ContextGuard guard(context);

    // check errors before syncing
    cudaError_t e = cudaGetLastError();
    check_cuda(e);

    CUcontext current_context = get_current_context();

    // Device-wide synchronization is illegal while a Warp-known stream capture
    // is active in this context, even if the current stream itself is not capturing.
    if (!is_context_capturing(current_context)) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        check_cuda(cudaStreamIsCapturing(get_current_stream(), &status));

        // synchronize if the stream is not capturing
        if (status == cudaStreamCaptureStatusNone) {
#if defined(__HIP_PLATFORM_AMD__)
            // check_cuda() does not leave a failure pending on HIP (see hip_driver_result in
            // cuda_util.cpp), so take a synchronization failure from the call itself.
            cudaError_t sync_result = cudaDeviceSynchronize();
            check_cuda(sync_result);
            e = sync_result != cudaSuccess ? sync_result : cudaGetLastError();
#else
            check_cuda(cudaDeviceSynchronize());
            e = cudaGetLastError();
#endif  // defined(__HIP_PLATFORM_AMD__)
        }
    }

    return static_cast<uint64_t>(e);
}


int wp_cuda_context_get_device_ordinal(void* context)
{
    ContextInfo* info = get_context_info(static_cast<CUcontext>(context));
    return info && info->device_info ? info->device_info->ordinal : -1;
}

int wp_cuda_context_is_primary(void* context)
{
    CUcontext ctx = static_cast<CUcontext>(context);
    ContextInfo* context_info = get_context_info(ctx);
    if (!context_info) {
        fprintf(stderr, "Warp error: Failed to get context info\n");
        return 0;
    }

    // if the device primary context is known, check if it matches the given context
    DeviceInfo* device_info = context_info->device_info;
    if (device_info->primary_context)
        return int(ctx == device_info->primary_context);

    // there is no CUDA API to check if a context is primary, but we can temporarily
    // acquire the device's primary context to check the pointer
    CUcontext primary_ctx;
    if (check_cu(cuDevicePrimaryCtxRetain_f(&primary_ctx, device_info->device))) {
        check_cu(cuDevicePrimaryCtxRelease_f(device_info->device));
        return int(ctx == primary_ctx);
    }

    return 0;
}

void* wp_cuda_context_get_stream(void* context)
{
    ContextInfo* info = get_context_info(static_cast<CUcontext>(context));
    if (info) {
        return info->stream;
    }
    return NULL;
}

void wp_cuda_context_set_stream(void* context, void* stream, int sync)
{
    ContextInfo* context_info = get_context_info(static_cast<CUcontext>(context));
    if (context_info) {
        CUstream new_stream = static_cast<CUstream>(stream);

        // check whether we should sync with the previous stream on this device
        if (sync) {
            CUstream old_stream = context_info->stream;
            StreamInfo* old_stream_info = get_stream_info(old_stream);
            if (old_stream_info) {
                CUevent cached_event = old_stream_info->cached_event;
                check_cu(cuEventRecord_f(cached_event, old_stream));
                check_cu(cuStreamWaitEvent_f(new_stream, cached_event, CU_EVENT_WAIT_DEFAULT));
                note_forked_stream(new_stream);
            }
        }

        context_info->stream = new_stream;
    }
}

int wp_cuda_is_peer_access_supported(int target_ordinal, int peer_ordinal)
{
    int num_devices = int(g_devices.size());

    if (target_ordinal < 0 || target_ordinal > num_devices) {
        fprintf(stderr, "Warp error: Invalid target device ordinal %d\n", target_ordinal);
        return 0;
    }

    if (peer_ordinal < 0 || peer_ordinal > num_devices) {
        fprintf(stderr, "Warp error: Invalid peer device ordinal %d\n", peer_ordinal);
        return 0;
    }

    if (target_ordinal == peer_ordinal)
        return 1;

    int can_access = 0;
    check_cuda(cudaDeviceCanAccessPeer(&can_access, peer_ordinal, target_ordinal));

    return can_access;
}

int wp_cuda_is_peer_access_enabled(void* target_context, void* peer_context)
{
    if (!target_context || !peer_context) {
        fprintf(stderr, "Warp error: invalid CUDA context\n");
        return 0;
    }

    if (target_context == peer_context)
        return 1;

    int target_ordinal = wp_cuda_context_get_device_ordinal(target_context);
    int peer_ordinal = wp_cuda_context_get_device_ordinal(peer_context);

    // check if peer access is supported
    int can_access = 0;
    check_cuda(cudaDeviceCanAccessPeer(&can_access, peer_ordinal, target_ordinal));
    if (!can_access)
        return 0;

    // There is no CUDA API to query if peer access is enabled, but we can try to enable it and check the result.

    ContextGuard guard(peer_context, true);

    CUcontext target_ctx = static_cast<CUcontext>(target_context);

    CUresult result = cuCtxEnablePeerAccess_f(target_ctx, 0);
    if (result == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
        return 1;
    } else if (result == CUDA_SUCCESS) {
        // undo enablement
        check_cu(cuCtxDisablePeerAccess_f(target_ctx));
        return 0;
    } else {
        // report error
        check_cu(result);
        return 0;
    }
}

int wp_cuda_set_peer_access_enabled(void* target_context, void* peer_context, int enable)
{
    if (!target_context || !peer_context) {
        fprintf(stderr, "Warp error: invalid CUDA context\n");
        return 0;
    }

    if (target_context == peer_context)
        return 1;  // no-op

    int target_ordinal = wp_cuda_context_get_device_ordinal(target_context);
    int peer_ordinal = wp_cuda_context_get_device_ordinal(peer_context);

    // check if peer access is supported
    int can_access = 0;
    check_cuda(cudaDeviceCanAccessPeer(&can_access, peer_ordinal, target_ordinal));
    if (!can_access) {
        // failure if enabling, success if disabling
        if (enable) {
            fprintf(stderr, "Warp error: device %d cannot access device %d\n", peer_ordinal, target_ordinal);
            return 0;
        } else
            return 1;
    }

    ContextGuard guard(peer_context, true);

    CUcontext target_ctx = static_cast<CUcontext>(target_context);

    if (enable) {
        CUresult status = cuCtxEnablePeerAccess_f(target_ctx, 0);
        if (status != CUDA_SUCCESS && status != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
            check_cu(status);
            fprintf(
                stderr, "Warp error: failed to enable peer access from device %d to device %d\n", peer_ordinal,
                target_ordinal
            );
            return 0;
        }
    } else {
        CUresult status = cuCtxDisablePeerAccess_f(target_ctx);
        if (status != CUDA_SUCCESS && status != CUDA_ERROR_PEER_ACCESS_NOT_ENABLED) {
            check_cu(status);
            fprintf(
                stderr, "Warp error: failed to disable peer access from device %d to device %d\n", peer_ordinal,
                target_ordinal
            );
            return 0;
        }
    }

    return 1;  // success
}

int wp_cuda_is_mempool_access_enabled(int target_ordinal, int peer_ordinal)
{
    int num_devices = int(g_devices.size());

    if (target_ordinal < 0 || target_ordinal > num_devices) {
        fprintf(stderr, "Warp error: Invalid device ordinal %d\n", target_ordinal);
        return 0;
    }

    if (peer_ordinal < 0 || peer_ordinal > num_devices) {
        fprintf(stderr, "Warp error: Invalid peer device ordinal %d\n", peer_ordinal);
        return 0;
    }

    if (target_ordinal == peer_ordinal)
        return 1;

    cudaMemPool_t pool;
    if (!check_cuda(cudaDeviceGetDefaultMemPool(&pool, target_ordinal))) {
        fprintf(stderr, "Warp error: Failed to get memory pool of device %d\n", target_ordinal);
        return 0;
    }

    cudaMemAccessFlags flags = cudaMemAccessFlagsProtNone;
    cudaMemLocation location;
    location.id = peer_ordinal;
    location.type = cudaMemLocationTypeDevice;
    if (check_cuda(cudaMemPoolGetAccess(&flags, pool, &location)))
        return int(flags != cudaMemAccessFlagsProtNone);

    return 0;
}

int wp_cuda_set_mempool_access_enabled(int target_ordinal, int peer_ordinal, int enable)
{
    int num_devices = int(g_devices.size());

    if (target_ordinal < 0 || target_ordinal > num_devices) {
        fprintf(stderr, "Warp error: Invalid device ordinal %d\n", target_ordinal);
        return 0;
    }

    if (peer_ordinal < 0 || peer_ordinal > num_devices) {
        fprintf(stderr, "Warp error: Invalid peer device ordinal %d\n", peer_ordinal);
        return 0;
    }

    if (target_ordinal == peer_ordinal)
        return 1;  // no-op

    // get the memory pool
    cudaMemPool_t pool;
    if (!check_cuda(cudaDeviceGetDefaultMemPool(&pool, target_ordinal))) {
        fprintf(stderr, "Warp error: Failed to get memory pool of device %d\n", target_ordinal);
        return 0;
    }

    cudaMemAccessDesc desc;
    desc.location.type = cudaMemLocationTypeDevice;
    desc.location.id = peer_ordinal;

    // only cudaMemAccessFlagsProtReadWrite and cudaMemAccessFlagsProtNone are supported
    if (enable)
        desc.flags = cudaMemAccessFlagsProtReadWrite;
    else
        desc.flags = cudaMemAccessFlagsProtNone;

    if (!check_cuda(cudaMemPoolSetAccess(pool, &desc, 1))) {
        fprintf(
            stderr, "Warp error: Failed to set mempool access from device %d to device %d\n", peer_ordinal,
            target_ordinal
        );
        return 0;
    }

    return 1;  // success
}

void wp_cuda_ipc_get_mem_handle(void* ptr, char* out_buffer)
{
    CUipcMemHandle memHandle;
    check_cu(cuIpcGetMemHandle_f(&memHandle, (CUdeviceptr)ptr));
    memcpy(out_buffer, memHandle.reserved, CU_IPC_HANDLE_SIZE);
}

void* wp_cuda_ipc_open_mem_handle(void* context, char* handle)
{
    ContextGuard guard(context);

    CUipcMemHandle memHandle;
    memcpy(memHandle.reserved, handle, CU_IPC_HANDLE_SIZE);

    CUdeviceptr device_ptr;

    // Strangely, the CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS flag is required
    if check_cu (cuIpcOpenMemHandle_f(&device_ptr, memHandle, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS))
        return (void*)device_ptr;
    else
        return NULL;
}

void wp_cuda_ipc_close_mem_handle(void* ptr) { check_cu(cuIpcCloseMemHandle_f((CUdeviceptr)ptr)); }

void wp_cuda_ipc_get_event_handle(void* context, void* event, char* out_buffer)
{
    ContextGuard guard(context);

    CUipcEventHandle eventHandle;
    check_cu(cuIpcGetEventHandle_f(&eventHandle, static_cast<CUevent>(event)));
    memcpy(out_buffer, eventHandle.reserved, CU_IPC_HANDLE_SIZE);
}

void* wp_cuda_ipc_open_event_handle(void* context, char* handle)
{
    ContextGuard guard(context);

    CUipcEventHandle eventHandle;
    memcpy(eventHandle.reserved, handle, CU_IPC_HANDLE_SIZE);

    CUevent event;

    if (check_cu(cuIpcOpenEventHandle_f(&event, eventHandle)))
        return event;
    else
        return NULL;
}

void* wp_cuda_stream_create(void* context, int priority)
{
    ContextGuard guard(context, true);

    CUstream stream;
    if (check_cu(cuStreamCreateWithPriority_f(&stream, CU_STREAM_DEFAULT, priority))) {
        wp_cuda_stream_register(WP_CURRENT_CONTEXT, stream);
        return stream;
    } else
        return NULL;
}

void wp_cuda_stream_destroy(void* context, void* stream)
{
    if (!stream)
        return;

    wp_cuda_stream_unregister(context, stream);

    check_cu(cuStreamDestroy_f(static_cast<CUstream>(stream)));
}

int wp_cuda_stream_query(void* stream)
{
    CUresult res = cuStreamQuery_f(static_cast<CUstream>(stream));

    if ((res != CUDA_SUCCESS) && (res != CUDA_ERROR_NOT_READY)) {
        // Abnormal, print out error
        check_cu(res);
    }

    return res;
}

void wp_cuda_stream_register(void* context, void* stream)
{
    if (!stream)
        return;

    ContextGuard guard(context);

    // populate stream info
    StreamInfo& stream_info = g_streams[static_cast<CUstream>(stream)];
    check_cu(cuEventCreate_f(&stream_info.cached_event, CU_EVENT_DISABLE_TIMING));
}

void wp_cuda_stream_unregister(void* context, void* stream)
{
    if (!stream)
        return;

    CUstream cuda_stream = static_cast<CUstream>(stream);

    StreamInfo* stream_info = get_stream_info(cuda_stream);
    if (stream_info) {
        // release stream info
        check_cu(cuEventDestroy_f(stream_info->cached_event));
        g_streams.erase(cuda_stream);
    }

    // make sure we don't leave dangling references to this stream
    ContextInfo* context_info = get_context_info(context);
    if (context_info) {
        if (cuda_stream == context_info->stream)
            context_info->stream = NULL;
    }

    // release temporary radix sort scratch space associated with this stream
    radix_sort_stream_release(context, stream);
}

void* wp_cuda_stream_get_current() { return get_current_stream(); }

bool wp_cuda_stream_synchronize(void* stream) { return check_cu(cuStreamSynchronize_f(static_cast<CUstream>(stream))); }

#if defined(__HIP_PLATFORM_AMD__)
// The stream and capture of each event's last record made during a capture. ROCm faults on an
// external wait on the stream that recorded the event in the same capture. That wait adds no
// ordering beyond the stream's own, so it is skipped.
struct HipCaptureRecord {
    CUstream stream;
    uint64_t capture_id;
};
static std::unordered_map<CUevent, HipCaptureRecord>& g_hip_capture_records
    = *new std::unordered_map<CUevent, HipCaptureRecord>();
static std::mutex& g_hip_capture_records_mutex = *new std::mutex();
// Events Warp created. Only these are tracked: an event created elsewhere can be recorded
// through another API that Warp does not see, so its last record cannot be known.
static std::unordered_set<CUevent>& g_hip_owned_events = *new std::unordered_set<CUevent>();

// Remember where an event was just recorded, or forget it when recorded outside a capture.
static void hip_note_event_record(void* event, void* stream)
{
    std::lock_guard<std::mutex> lock(g_hip_capture_records_mutex);
    if (g_hip_owned_events.count(static_cast<CUevent>(event)) && !g_captures.empty()
        && wp_cuda_stream_is_capturing(stream))
        g_hip_capture_records[static_cast<CUevent>(event)]
            = { static_cast<CUstream>(stream), wp_cuda_stream_get_capture_id(stream) };
    else
        g_hip_capture_records.erase(static_cast<CUevent>(event));
}

// Whether an external wait on stream for event adds nothing to the stream's own order.
static bool hip_wait_is_redundant(void* event, void* stream)
{
    std::lock_guard<std::mutex> lock(g_hip_capture_records_mutex);
    auto record = g_hip_capture_records.find(static_cast<CUevent>(event));
    return record != g_hip_capture_records.end() && record->second.stream == static_cast<CUstream>(stream)
        && record->second.capture_id == wp_cuda_stream_get_capture_id(stream);
}
#endif  // defined(__HIP_PLATFORM_AMD__)

void wp_cuda_stream_wait_event(void* stream, void* event, bool external)
{
    // the external flag can only be used during graph capture
    if (external && !g_captures.empty() && wp_cuda_stream_is_capturing(stream)) {
#if defined(__HIP_PLATFORM_AMD__)
        if (hip_wait_is_redundant(event, stream))
            return;
#endif  // defined(__HIP_PLATFORM_AMD__)
        // wait for an external event during graph capture
        check_cu(
            cuStreamWaitEvent_f(static_cast<CUstream>(stream), static_cast<CUevent>(event), CU_EVENT_WAIT_EXTERNAL)
        );
    } else {
        check_cu(
            cuStreamWaitEvent_f(static_cast<CUstream>(stream), static_cast<CUevent>(event), CU_EVENT_WAIT_DEFAULT)
        );
    }
    note_forked_stream(static_cast<CUstream>(stream));
}

void wp_cuda_stream_wait_stream(void* stream, void* other_stream, void* event, bool external)
{
    unsigned record_flags = CU_EVENT_RECORD_DEFAULT;
    unsigned wait_flags = CU_EVENT_WAIT_DEFAULT;

    // the external flag can only be used during graph capture
    if (external && !g_captures.empty()) {
        if (wp_cuda_stream_is_capturing(other_stream))
            record_flags = CU_EVENT_RECORD_EXTERNAL;
        if (wp_cuda_stream_is_capturing(stream))
            wait_flags = CU_EVENT_WAIT_EXTERNAL;
    }

    check_cu(cuEventRecordWithFlags_f(static_cast<CUevent>(event), static_cast<CUstream>(other_stream), record_flags));
#if defined(__HIP_PLATFORM_AMD__)
    hip_note_event_record(event, other_stream);
    if (wait_flags == CU_EVENT_WAIT_EXTERNAL && hip_wait_is_redundant(event, stream))
        return;
#endif  // defined(__HIP_PLATFORM_AMD__)
    check_cu(cuStreamWaitEvent_f(static_cast<CUstream>(stream), static_cast<CUevent>(event), wait_flags));
    note_forked_stream(static_cast<CUstream>(stream));
}

int wp_cuda_stream_is_capturing(void* stream)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    check_cuda(cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &status));

    return int(status != cudaStreamCaptureStatusNone);
}

int wp_cuda_stream_is_blocking(void* stream)
{
    unsigned int flags = 0;
    check_cuda(cudaStreamGetFlags(static_cast<cudaStream_t>(stream), &flags));
    return !(flags & cudaStreamNonBlocking);
}

int wp_cuda_thread_exchange_capture_mode(int mode)
{
    // Swap this thread's stream capture mode and return the previous mode.
    // Passing cudaStreamCaptureModeRelaxed allows otherwise-forbidden
    // operations (e.g. legacy allocations on non-capturing streams) while a
    // thread-local capture is active on another stream. Callers must restore
    // the returned mode afterwards.
    cudaStreamCaptureMode capture_mode = static_cast<cudaStreamCaptureMode>(mode);
    if (!check_cuda(cudaThreadExchangeStreamCaptureMode(&capture_mode)))
        return -1;

    return int(capture_mode);
}

bool wp_cuda_any_capture_active() { return !g_captures.empty(); }

uint64_t wp_cuda_stream_get_capture_id(void* stream)
{
    uint64_t id = get_capture_id(static_cast<CUstream>(stream));
#if defined(__HIP_PLATFORM_AMD__)
    // ROCm gives a resumed capture a new id (see wp_cuda_graph_resume_capture), and stable
    // capture allocations pause and resume the capture. Report the id the capture began
    // with: Python keys its capture registry by it, and a miss there skips module retention.
    auto capture_iter = g_captures.find(id);
    if (capture_iter != g_captures.end())
        return capture_iter->second->begin_id;
#endif
    return id;
}

int wp_cuda_stream_get_priority(void* stream)
{
    int priority = 0;
    check_cuda(cuStreamGetPriority_f(static_cast<CUstream>(stream), &priority));

    return priority;
}

void* wp_cuda_event_create(void* context, unsigned flags)
{
    ContextGuard guard(context, true);

    CUevent event;
    if (check_cu(cuEventCreate_f(&event, flags))) {
#if defined(__HIP_PLATFORM_AMD__)
        std::lock_guard<std::mutex> lock(g_hip_capture_records_mutex);
        g_hip_owned_events.insert(event);
#endif  // defined(__HIP_PLATFORM_AMD__)
        return event;
    } else
        return NULL;
}

#if defined(__HIP_PLATFORM_AMD__)
// Events recorded with the external flag during graph capture. On ROCm, a
// replayed external event-record node updates the event only when the node
// executes; the host-visible state is not marked pending at graph launch the
// way CUDA does it, so hipEventSynchronize can return before the replayed
// record and the caller reads data the graph has not written yet. Host
// synchronization on such an event falls back to a device synchronize.
// Leaked deliberately: an event destroyed during interpreter teardown must
// not race static destruction of this bookkeeping.
static std::unordered_set<CUevent>& g_hip_external_capture_events = *new std::unordered_set<CUevent>();
static std::mutex& g_hip_external_capture_events_mutex = *new std::mutex();
#endif  // defined(__HIP_PLATFORM_AMD__)

void wp_cuda_event_destroy(void* event)
{
#if defined(__HIP_PLATFORM_AMD__)
    {
        std::lock_guard<std::mutex> lock(g_hip_external_capture_events_mutex);
        g_hip_external_capture_events.erase(static_cast<CUevent>(event));
    }
    {
        std::lock_guard<std::mutex> lock(g_hip_capture_records_mutex);
        g_hip_capture_records.erase(static_cast<CUevent>(event));
        g_hip_owned_events.erase(static_cast<CUevent>(event));
    }
#endif  // defined(__HIP_PLATFORM_AMD__)
    check_cu(cuEventDestroy_f(static_cast<CUevent>(event)));
}

int wp_cuda_event_query(void* event)
{
    CUresult res = cuEventQuery_f(static_cast<CUevent>(event));

    if ((res != CUDA_SUCCESS) && (res != CUDA_ERROR_NOT_READY)) {
        // Abnormal, print out error
        check_cu(res);
    }

    return res;
}

void wp_cuda_event_record(void* event, void* stream, bool external)
{
    // the external flag can only be used during graph capture
    if (external && !g_captures.empty() && wp_cuda_stream_is_capturing(stream)) {
        // record external event during graph capture (e.g., for timing or when explicitly specified by the user)
        check_cu(cuEventRecordWithFlags_f(
            static_cast<CUevent>(event), static_cast<CUstream>(stream), CU_EVENT_RECORD_EXTERNAL
        ));
#if defined(__HIP_PLATFORM_AMD__)
        std::lock_guard<std::mutex> lock(g_hip_external_capture_events_mutex);
        g_hip_external_capture_events.insert(static_cast<CUevent>(event));
#endif  // defined(__HIP_PLATFORM_AMD__)
    } else {
        check_cu(cuEventRecord_f(static_cast<CUevent>(event), static_cast<CUstream>(stream)));
    }
#if defined(__HIP_PLATFORM_AMD__)
    hip_note_event_record(event, stream);
#endif  // defined(__HIP_PLATFORM_AMD__)
}

bool wp_cuda_event_synchronize(void* event)
{
#if defined(__HIP_PLATFORM_AMD__)
    // See g_hip_external_capture_events: a replayed external record does not
    // gate hipEventSynchronize until its node executes, so waiting on the
    // event alone can return stale results. A device synchronize is stronger
    // than CUDA's per-event wait but is the only correct host-side wait
    // available here.
    bool recorded_in_graph;
    {
        std::lock_guard<std::mutex> lock(g_hip_external_capture_events_mutex);
        recorded_in_graph = g_hip_external_capture_events.count(static_cast<CUevent>(event)) != 0;
    }
    if (recorded_in_graph)
        return check_cuda(hipDeviceSynchronize());
#endif  // defined(__HIP_PLATFORM_AMD__)
    return check_cu(cuEventSynchronize_f(static_cast<CUevent>(event)));
}

float wp_cuda_event_elapsed_time(void* start_event, void* end_event)
{
    float elapsed = 0.0f;
    cudaEvent_t start = static_cast<cudaEvent_t>(start_event);
    cudaEvent_t end = static_cast<cudaEvent_t>(end_event);
    check_cuda(cudaEventElapsedTime(&elapsed, start, end));
    return elapsed;
}

bool wp_cuda_graph_begin_capture(void* context, void* stream, int external, int mode)
{
    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);
    StreamInfo* stream_info = get_stream_info(cuda_stream);
    if (!stream_info) {
        wp::set_error_string("Warp error: unknown stream");
        return false;
    }

    cudaStreamCaptureMode capture_mode;
    switch (mode) {
    case WP_CUDA_GRAPH_CAPTURE_MODE_GLOBAL:
        capture_mode = cudaStreamCaptureModeGlobal;
        break;
    case WP_CUDA_GRAPH_CAPTURE_MODE_THREAD_LOCAL:
        capture_mode = cudaStreamCaptureModeThreadLocal;
        break;
    case WP_CUDA_GRAPH_CAPTURE_MODE_RELAXED:
        capture_mode = cudaStreamCaptureModeRelaxed;
        break;
    default:
        wp::set_error_string("Warp error: invalid capture mode");
        return false;
    }

    if (external) {
        // if it's an external capture, make sure it's already active so we can get the capture id
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (!check_cuda(cudaStreamIsCapturing(cuda_stream, &status)))
            return false;
        if (status != cudaStreamCaptureStatusActive) {
            wp::set_error_string("Warp error: stream is not capturing");
            return false;
        }
    } else {
        // Lazily registering a context warms up CUDA mempool state with default-stream
        // cudaMallocAsync/cudaFreeAsync calls; do that before capture starts.
        if (!get_context_info(static_cast<CUcontext>(context))) {
            wp::set_error_string("Warp error: failed to initialize CUDA context info");
            return false;
        }
        if (!check_cuda(cudaStreamBeginCapture(cuda_stream, capture_mode)))
            return false;
    }

    uint64_t capture_id = get_capture_id(cuda_stream);

    CaptureInfo* capture = new CaptureInfo();
    capture->stream = cuda_stream;
    capture->context = context ? static_cast<CUcontext>(context) : get_current_context();
    capture->id = capture_id;
    capture->begin_id = capture_id;
    capture->external = bool(external);
    capture->mode = capture_mode;

    // update stream info
    stream_info->capture = capture;

    // add to known captures
    g_captures[capture_id] = capture;

    return true;
}

// The root-kernel workaround targets NVIDIA drivers before R580 and uses CUDA-only graph calls.
#if !defined(__HIP_PLATFORM_AMD__)
static __global__ void graph_root_kernel() { }

// Pre-R580 drivers can run a graph's first non-kernel node (e.g., a memset) before
// earlier work in the launch stream has finished.
static bool insert_graph_root_kernel(cudaGraph_t cuda_graph)
{
    size_t num_roots = 0;
    if (!check_cuda(cudaGraphGetRootNodes(cuda_graph, NULL, &num_roots)))
        return false;
    std::vector<cudaGraphNode_t> roots(num_roots);
    if (!check_cuda(cudaGraphGetRootNodes(cuda_graph, roots.data(), &num_roots)))
        return false;

    bool all_kernels = true;
    for (cudaGraphNode_t root : roots) {
        CUgraphNodeType node_type;
        if (!check_cu(cuGraphNodeGetType_f(root, &node_type)))
            return false;
        if (node_type != CU_GRAPH_NODE_TYPE_KERNEL) {
            all_kernels = false;
            break;
        }
    }
    if (all_kernels)
        return true;

    cudaKernelNodeParams params = {};
    params.func = (void*)graph_root_kernel;
    params.gridDim = dim3(1);
    params.blockDim = dim3(1);

    cudaGraphNode_t kernel_node = NULL;
    if (!check_cuda(cudaGraphAddKernelNode(&kernel_node, cuda_graph, NULL, 0, &params)))
        return false;

    std::vector<cudaGraphNode_t> from(num_roots, kernel_node);
#if CUDA_VERSION >= 13000
    return check_cuda(cudaGraphAddDependencies(cuda_graph, from.data(), roots.data(), NULL, num_roots));
#else
    return check_cuda(cudaGraphAddDependencies(cuda_graph, from.data(), roots.data(), num_roots));
#endif
}
#endif  // !defined(__HIP_PLATFORM_AMD__)

bool wp_cuda_graph_end_capture(void* context, void* stream, void** graph_ret)
{
    ContextGuard guard(context);

    // check if this is a known stream
    CUstream cuda_stream = static_cast<CUstream>(stream);
    StreamInfo* stream_info = get_stream_info(cuda_stream);
    if (!stream_info) {
        wp::set_error_string("Warp error: unknown capture stream");
        return false;
    }

    // check if this stream was used to start a capture
    CaptureInfo* capture = stream_info->capture;
    if (!capture) {
        wp::set_error_string("Warp error: stream has no capture started");
        return false;
    }

    // clean up any capture-specific radix sort buffers
    radix_sort_end_capture(capture->id);

    // get capture info
    bool external = capture->external;
    uint64_t capture_id = capture->id;
    std::vector<FreeInfo> tmp_allocs = capture->tmp_allocs;
    std::vector<CUstream> forked_streams = capture->forked_streams;
    std::vector<CUevent> pause_events = capture->pause_events;

    // clear capture info
    stream_info->capture = NULL;
    g_captures.erase(capture_id);
    delete capture;

    // HIP counts a forked stream as unjoined until the capture stream waits on an event recorded on
    // it, whatever the dependency set below says, and hipStreamEndCapture then fails with
    // hipErrorStreamCaptureUnjoined. Join every stream that an event wait pulled into this capture.
    std::vector<CUevent> join_events = pause_events;  // the stable-allocation pauses' events go with the capture
#if defined(__HIP_PLATFORM_AMD__)
    for (CUstream forked : forked_streams) {
        if (!wp_cuda_stream_is_capturing(forked))
            continue;
        CUevent join_event = NULL;
        if (!check_cu(cuEventCreate_f(&join_event, CU_EVENT_DISABLE_TIMING)))
            continue;
        check_cu(cuEventRecordWithFlags_f(join_event, forked, CU_EVENT_RECORD_DEFAULT));
        check_cu(cuStreamWaitEvent_f(cuda_stream, join_event, CU_EVENT_WAIT_DEFAULT));
        join_events.push_back(join_event);
    }
#else
    (void)forked_streams;
#endif
    auto destroy_join_events = [&join_events]() {
        for (CUevent join_event : join_events)
            check_cu(cuEventDestroy_f(join_event));
        join_events.clear();
    };

    // a lambda to clean up on exit in case of error
    auto clean_up = [cuda_stream, capture_id, external, &destroy_join_events]() {
        destroy_join_events();
        // unreference outstanding graph allocs so that they will be released with the user reference
        for (auto it = g_graph_allocs.begin(); it != g_graph_allocs.end(); /*noop*/) {
            GraphAllocInfo& alloc_info = it->second;
            if (alloc_info.capture_id == capture_id) {
                if (!alloc_info.ref_exists) {
                    // The user reference was already dropped (e.g., freed during conditional
                    // body capture). No graph instance will exist to own the allocation, so
                    // free it once graph captures complete. Stable allocations came from the
                    // plain allocator and must be freed the matching way.
                    defer_release(
                        alloc_info.stable ? ReleaseKind::DeviceFree : ReleaseKind::DeviceFreeAsyncUnmapped,
                        alloc_info.context, (uint64_t)it->first
                    );
                    it = g_graph_allocs.erase(it);
                    continue;
                }
                alloc_info.graph_destroyed = true;
            }
            ++it;
        }

        // make sure we terminate the capture
        if (!external) {
            cudaGraph_t graph = NULL;
            ignore_cuda_error(cudaStreamEndCapture(cuda_stream, &graph));
            ignore_cuda_error(cudaGetLastError());
        }
    };

    // get captured graph without ending the capture in case it is external
    cudaGraph_t graph = get_capture_graph(cuda_stream);
    if (!graph) {
        clean_up();
        return false;
    }

    // ensure that all forked streams are joined to the main capture stream by manually
    // adding outstanding capture dependencies gathered from the graph leaf nodes
    std::vector<cudaGraphNode_t> stream_dependencies;
    std::vector<cudaGraphNode_t> leaf_nodes;
    if (get_capture_dependencies(cuda_stream, stream_dependencies) && get_graph_leaf_nodes(graph, leaf_nodes)) {
        // compute set difference to get unjoined dependencies
        std::vector<cudaGraphNode_t> unjoined_dependencies;
        std::sort(stream_dependencies.begin(), stream_dependencies.end());
        std::sort(leaf_nodes.begin(), leaf_nodes.end());
        std::set_difference(
            leaf_nodes.begin(), leaf_nodes.end(), stream_dependencies.begin(), stream_dependencies.end(),
            std::back_inserter(unjoined_dependencies)
        );
        if (!unjoined_dependencies.empty()) {
            check_cu(cuStreamUpdateCaptureDependencies_f(
                cuda_stream, unjoined_dependencies.data(), unjoined_dependencies.size(),
                CU_STREAM_ADD_CAPTURE_DEPENDENCIES
            ));
            // ensure graph is still valid
            if (get_capture_graph(cuda_stream) != graph) {
                clean_up();
                return false;
            }
        }
    }

    // check if this graph has unfreed allocations, which require special handling
    std::vector<void*> unfreed_allocs;
    for (auto it = g_graph_allocs.begin(); it != g_graph_allocs.end(); ++it) {
        GraphAllocInfo& alloc_info = it->second;
        if (alloc_info.capture_id == capture_id)
            unfreed_allocs.push_back(it->first);
    }

    if (!unfreed_allocs.empty() || !tmp_allocs.empty()) {
        // Create a user object that will notify us when the instantiated graph is destroyed.
        // This works for external captures also, since we wouldn't otherwise know when
        // the externally-created graph instance gets deleted.
        // This callback is guaranteed to arrive after the graph has finished executing on the device,
        // not necessarily when cudaGraphExecDestroy() is called.
        GraphDestroyCallbackInfo* graph_info = new GraphDestroyCallbackInfo;
        graph_info->context = context ? context : get_current_context();
        graph_info->unfreed_allocs = unfreed_allocs;
        graph_info->tmp_allocs = tmp_allocs;
        cudaUserObject_t user_object;
        check_cuda(cudaUserObjectCreate(&user_object, graph_info, on_graph_destroy, 1, cudaUserObjectNoDestructorSync));
        check_cuda(cudaGraphRetainUserObject(graph, user_object, 1, cudaGraphUserObjectMove));

        // ensure graph is still valid
        if (get_capture_graph(cuda_stream) != graph) {
            clean_up();
            return false;
        }
    }

    // for external captures, we don't instantiate the graph ourselves, so we're done
    if (external) {
        destroy_join_events();
        return true;
    }

    // end the capture
    bool ended = check_cuda(cudaStreamEndCapture(cuda_stream, &graph));
    destroy_join_events();
    if (!ended)
        return false;

    // process deferred free list if no more captures are ongoing
    if (g_captures.empty()) {
        run_deferred_actions();
    }

#if !defined(__HIP_PLATFORM_AMD__)
    if (wp_cuda_driver_version() < 13000 && !insert_graph_root_kernel(graph)) {
        cudaGraphDestroy(graph);
        return false;
    }
#endif

    if (graph_ret)
        *graph_ret = graph;

    return true;
}

bool wp_capture_debug_dot_print(void* graph, const char* path, uint32_t flags)
{
    if (!check_cuda(cudaGraphDebugDotPrint((cudaGraph_t)graph, path, flags)))
        return false;
    return true;
}

#if defined(__HIP_PLATFORM_AMD__)
// gfx1151 / ROCm 7.2.x workaround: hip::Graph::ScheduleOneNode is implemented
// recursively in libamdhip64.so. Long dependency chains (e.g. Newton's
// differentiable simulation with many sim_substeps) overflow the default 8 MB
// thread stack. Run hipGraphInstantiateWithFlags on a worker thread with a
// 64 MB stack to dodge the recursion limit. graph_exec is cached after first
// instantiation, so the ~100 us thread overhead is paid once per graph.
struct WpHipGraphInstantiateArgs {
    void* context;
    cudaGraph_t graph;
    cudaGraphExec_t* exec_out;
    bool* success_out;
};

static void* wp_hip_graph_instantiate_worker(void* p)
{
    auto* a = static_cast<WpHipGraphInstantiateArgs*>(p);
    ContextGuard guard(a->context);
    // Freeing on the capturing stream records a free in the graph, so the graph
    // already reclaims its own allocations; leaving AutoFreeOnLaunch on as well
    // reclaims them twice and crashes inside hipGraphLaunch.
    const unsigned int flags
        = wp_hip_graph_free_nodes_enabled() ? 0u : (unsigned int)cudaGraphInstantiateFlagAutoFreeOnLaunch;
    *a->success_out = check_cuda(cudaGraphInstantiateWithFlags(a->exec_out, a->graph, flags));
    // WP_DEBUG_GRAPH_DOT: on instantiate failure, dump the graph topology for triage.
    if (!*a->success_out && getenv("WP_DEBUG_GRAPH_DOT")) {
        hipGraphDebugDotPrint((hipGraph_t)a->graph, getenv("WP_DEBUG_GRAPH_DOT"), 0);
        ignore_cuda_error(cudaGetLastError());
    }
    return nullptr;
}
#endif

bool wp_cuda_graph_create_exec(void* context, void* stream, void* graph, void** graph_exec_ret)
{
    cudaGraphExec_t graph_exec = NULL;

#if defined(__HIP_PLATFORM_AMD__)
    bool inst_ok = false;
    WpHipGraphInstantiateArgs args = { context, (cudaGraph_t)graph, &graph_exec, &inst_ok };

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64u * 1024u * 1024u);

    pthread_t tid;
    int rc = pthread_create(&tid, &attr, wp_hip_graph_instantiate_worker, &args);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        wp::set_error_string("pthread_create failed during graph instantiation");
        return false;
    }
    pthread_join(tid, nullptr);
    if (!inst_ok)
        return false;
#else
    ContextGuard guard_inst(context);
    if (!check_cuda(
            cudaGraphInstantiateWithFlags(&graph_exec, (cudaGraph_t)graph, cudaGraphInstantiateFlagAutoFreeOnLaunch)
        ))
        return false;
#endif

    // Upload runs on the calling thread to preserve stream affinity. Upload is
    // not recursive in HIP so the calling thread's stack is sufficient.
    ContextGuard guard_upload(context);
    CUstream cuda_stream = static_cast<CUstream>(stream);
    if (!check_cuda(cudaGraphUpload(graph_exec, cuda_stream)))
        return false;

    if (graph_exec_ret)
        *graph_exec_ret = graph_exec;

    return true;
}

void* wp_cuda_graph_insert_memcpy(void* context, void* stream, void* dst, void* src, size_t size, int kind)
{
    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);
    cudaMemcpyKind memcpy_kind = static_cast<cudaMemcpyKind>(kind);

    // Get the current stream capturing graph
    CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
    cudaGraph_t graph = NULL;
    const cudaGraphNode_t* capture_deps = NULL;
    size_t dep_count = 0;
    if (!check_cu(cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &graph, &capture_deps, &dep_count)))
        return NULL;

    // abort if not capturing
    if (!graph || capture_status != CU_STREAM_CAPTURE_STATUS_ACTIVE) {
        wp::set_error_string("Stream is not capturing");
        return NULL;
    }

    cudaGraphNode_t node = NULL;
    if (!check_cuda(cudaGraphAddMemcpyNode1D(&node, graph, capture_deps, dep_count, dst, src, size, memcpy_kind)))
        return NULL;

    if (!check_cu(cuStreamUpdateCaptureDependencies_f(cuda_stream, &node, 1, cudaStreamSetCaptureDependencies)))
        return NULL;

    return node;
}

bool wp_cuda_graph_insert_memcpy_batch(
    void* context, void* stream, void** dsts, void** srcs, size_t* sizes, int* kinds, int count, void** nodes_ret
)
{
    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);

    // Get the current stream capturing graph
    CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
    cudaGraph_t graph = NULL;
    const cudaGraphNode_t* capture_deps = NULL;
    size_t dep_count = 0;
    if (!check_cu(cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &graph, &capture_deps, &dep_count)))
        return false;

    // abort if not capturing
    if (!graph || capture_status != CU_STREAM_CAPTURE_STATUS_ACTIVE) {
        wp::set_error_string("Stream is not capturing");
        return false;
    }

#if 1
    // sequential version (copies executed on the same stream)
    //
    // TODO:
    // - figure out why sequential is faster
    // - overhead due to graph launch on multiple streams?
    //

    for (int i = 0; i < count; i++) {
        if (!check_cu(
                cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &graph, &capture_deps, &dep_count)
            ))
            return false;

        cudaMemcpyKind memcpy_kind = static_cast<cudaMemcpyKind>(kinds[i]);
        cudaGraphNode_t node = NULL;
        if (!check_cuda(
                cudaGraphAddMemcpyNode1D(&node, graph, capture_deps, dep_count, dsts[i], srcs[i], sizes[i], memcpy_kind)
            ))
            return false;
        nodes_ret[i] = node;

        if (!check_cu(cuStreamUpdateCaptureDependencies_f(cuda_stream, &node, 1, cudaStreamSetCaptureDependencies)))
            return false;
    }
#else
    // parallel version (copies can execute on multiple streams)
    for (int i = 0; i < count; i++) {
        cudaMemcpyKind memcpy_kind = static_cast<cudaMemcpyKind>(kinds[i]);
        cudaGraphNode_t node = NULL;
        if (!check_cuda(
                cudaGraphAddMemcpyNode1D(&node, graph, capture_deps, dep_count, dsts[i], srcs[i], sizes[i], memcpy_kind)
            ))
            return false;
        nodes_ret[i] = node;
    }

    if (!check_cu(cuStreamUpdateCaptureDependencies_f(
            cuda_stream, (cudaGraphNode_t*)nodes_ret, count, cudaStreamSetCaptureDependencies
        )))
        return false;
#endif

    return true;
}

bool wp_cuda_graph_update_memcpy(void* graph_exec, void* node, void* dst, void* src, size_t size, int kind)
{
    cudaGraphExec_t cuda_graph_exec = static_cast<cudaGraphExec_t>(graph_exec);
    cudaGraphNode_t cuda_node = static_cast<cudaGraphNode_t>(node);
    cudaMemcpyKind memcpy_kind = static_cast<cudaMemcpyKind>(kind);

    if (!check_cuda(cudaGraphExecMemcpyNodeSetParams1D(cuda_graph_exec, cuda_node, dst, src, size, memcpy_kind)))
        return false;

    return true;
}

bool wp_cuda_graph_update_memcpy_batch(
    void* graph_exec, void** nodes, void** dsts, void** srcs, size_t* sizes, int* kinds, int count
)
{
    cudaGraphExec_t cuda_graph_exec = static_cast<cudaGraphExec_t>(graph_exec);

    for (int i = 0; i < count; i++) {
        cudaGraphNode_t cuda_node = static_cast<cudaGraphNode_t>(nodes[i]);
        cudaMemcpyKind memcpy_kind = static_cast<cudaMemcpyKind>(kinds[i]);

        if (!check_cuda(
                cudaGraphExecMemcpyNodeSetParams1D(cuda_graph_exec, cuda_node, dsts[i], srcs[i], sizes[i], memcpy_kind)
            ))
            return false;
    }

    return true;
}

void* wp_cuda_graph_insert_alloc_node(void* context, size_t size)
{
    // This function is used to exercise wp_alloc_device_async() during graph capture
    // and return the newly created alloc node. It is primarily a testing/debugging tool
    // and modifications are discouraged unless critical flaws are found.

    void* ptr = wp_alloc_device_async(context, size);

    // get the resulting alloc node
    if (ptr) {
        auto alloc_iter = g_graph_allocs.find(ptr);
        if (alloc_iter != g_graph_allocs.end()) {
            // NOTE: Set ``ref_exists`` to false for this allocation. This ensures that
            // the allocation is freed when the graph is destroyed.
            // Use wp_cuda_graph_insert_free_node() to explicitly free this allocation
            // during capture, but that can't free allocations that leak out of the capture.
            alloc_iter->second.ref_exists = false;
            return alloc_iter->second.node;
        }
    }

    wp::set_error_string("Warp error: failed to get MemAllocNode");
    return NULL;
}

void* wp_cuda_graph_insert_free_node(void* context, void* alloc_node_)
{
    // This function is used to exercise wp_free_device_async() during graph capture
    // and return the newly created free node. It is primarily a testing/debugging tool
    // and modifications are discouraged unless critical flaws are found.

    cudaGraphNode_t alloc_node = static_cast<cudaGraphNode_t>(alloc_node_);

    // verify input is an alloc node
    CUgraphNodeType alloc_node_type;
    if (!check_cu(cuGraphNodeGetType_f(alloc_node, &alloc_node_type)))
        return NULL;
    if (alloc_node_type != CU_GRAPH_NODE_TYPE_MEM_ALLOC) {
        wp::set_error_string("Warp error: invalid node type, expected MemAllocNode");
        return NULL;
    }

    // get the allocation pointer
    cudaMemAllocNodeParams alloc_params;
    if (!check_cuda(cudaGraphMemAllocNodeGetParams(alloc_node, &alloc_params)))
        return NULL;
    void* ptr = alloc_params.dptr;

    // use wp_free_device_async() and get the free node it added
    void* free_node = NULL;
    wp_free_device_async(context, ptr, &free_node);

    return free_node;
}

void* wp_cuda_graph_insert_empty_node(void* context)
{
    CUstream cuda_stream = get_current_stream(context);

    // get capture info
    CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
    cudaGraph_t graph = NULL;
    const cudaGraphNode_t* capture_deps = NULL;
    size_t dep_count = 0;
    if (!check_cu(cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &graph, &capture_deps, &dep_count))) {
        wp::append_error_string("Failed to get capture info");
        return NULL;
    }

    // abort if not capturing
    if (!graph || capture_status != CU_STREAM_CAPTURE_STATUS_ACTIVE) {
        wp::set_error_string("Stream is not capturing");
        return NULL;
    }

    // add empty node
    cudaGraphNode_t empty_node = NULL;
    if (!check_cuda(cudaGraphAddEmptyNode(&empty_node, graph, capture_deps, dep_count))) {
        wp::append_error_string("Failed to add empty node");
        return NULL;
    }

    // update capture dependencies
    if (!check_cu(
            cuStreamUpdateCaptureDependencies_f(cuda_stream, &empty_node, 1, CU_STREAM_SET_CAPTURE_DEPENDENCIES)
        )) {
        wp::append_error_string("Failed to update capture dependencies");
        return NULL;
    }

    return empty_node;
}

int wp_cuda_graph_node_depends_on(void* argument, void* referent)
{
    return static_cast<int>(
        graph_node_depends_on(static_cast<cudaGraphNode_t>(argument), static_cast<cudaGraphNode_t>(referent))
    );
}

int wp_cuda_graph_alloc_query(void* alloc_node, void* query_node)
{
    return static_cast<int>(
        graph_alloc_query(static_cast<cudaGraphNode_t>(alloc_node), static_cast<cudaGraphNode_t>(query_node))
    );
}

// Support for conditional graph nodes available with CUDA 12.4+.
// Pause/resume of an in-progress capture needs BeginCaptureToGraph
// (CUDA 12.3+, always present on HIP); it does not need the
// conditional-node machinery below, which requires 12.4.
#if defined(__HIP_PLATFORM_AMD__) || CUDA_VERSION >= 12030
bool wp_cuda_graph_pause_capture(void* context, void* stream, void** graph_ret)
{
    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);
    if (!check_cuda(cudaStreamEndCapture(cuda_stream, (cudaGraph_t*)graph_ret)))
        return false;
    return true;
}

bool wp_cuda_graph_resume_capture(void* context, void* stream, void* graph)
{
    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);
    cudaGraph_t cuda_graph = static_cast<cudaGraph_t>(graph);

    std::vector<cudaGraphNode_t> leaf_nodes;
    if (!get_graph_leaf_nodes_always(cuda_graph, leaf_nodes))
        return false;

    // Resume with the same capture mode the user picked at begin time so a
    // pause/resume cycle (driven by conditional/while graph nodes) does not
    // silently downgrade Global/Relaxed captures to ThreadLocal. The stream
    // must already be known to Warp with an active CaptureInfo at this
    // point because the resume path is only reached after a matching pause
    // on a Warp-managed capture; if either is missing something is badly
    // out of sync, fail fast rather than guess a mode.
    StreamInfo* stream_info = get_stream_info(cuda_stream);
    if (!stream_info) {
        wp::set_error_string("Warp error: resume_capture called on unknown stream");
        return false;
    }
    CaptureInfo* capture = stream_info->capture;
    if (!capture) {
        wp::set_error_string("Warp error: resume_capture called on stream with no active capture");
        return false;
    }
    cudaStreamCaptureMode resume_mode = capture->mode;

    if (!check_cuda(cudaStreamBeginCaptureToGraph(
            cuda_stream, cuda_graph, leaf_nodes.data(), nullptr, leaf_nodes.size(), resume_mode
        )))
        return false;

#if defined(__HIP_PLATFORM_AMD__)
    // On ROCm, BeginCaptureToGraph assigns a NEW capture id to the stream
    // (CUDA keeps the original). Every structure keyed by the id — the
    // capture registry and per-allocation records — must be re-keyed, or
    // subsequent lookups silently miss and the capture machinery
    // desynchronizes mid-capture.
    uint64_t resumed_id = get_capture_id(cuda_stream);
    if (resumed_id != capture->id) {
        uint64_t old_id = capture->id;
        g_captures.erase(old_id);
        capture->id = resumed_id;
        g_captures[resumed_id] = capture;
        for (auto& alloc_kv : g_graph_allocs) {
            if (alloc_kv.second.capture_id == old_id)
                alloc_kv.second.capture_id = resumed_id;
        }
    }
#endif  // defined(__HIP_PLATFORM_AMD__)

    return true;
}

#else
// Stubs when the CUDA toolkit predates BeginCaptureToGraph.

bool wp_cuda_graph_pause_capture(void* context, void* stream, void** graph_ret)
{
    wp::set_error_string("Warp error: Warp must be built with CUDA Toolkit 12.3+ to pause graph capture");
    return false;
}

bool wp_cuda_graph_resume_capture(void* context, void* stream, void* graph)
{
    wp::set_error_string("Warp error: Warp must be built with CUDA Toolkit 12.3+ to resume graph capture");
    return false;
}
#endif  // defined(__HIP_PLATFORM_AMD__) || CUDA_VERSION >= 12030

#if !defined(__HIP_PLATFORM_AMD__) && CUDA_VERSION >= 12040

// CUBIN or PTX data for compiled conditional modules, loaded on demand, keyed on device architecture
using ModuleKey = std::pair<int, bool>;  // <arch, use_ptx>
static std::map<ModuleKey, void*> g_conditional_modules;

// Compile module with conditional helper kernels
static void* compile_conditional_module(int arch, bool use_ptx)
{
    static const char* kernel_source = R"(
        typedef __device_builtin__ unsigned long long cudaGraphConditionalHandle;
        extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned int value);

        extern "C" __global__ void set_conditional_if_handle_kernel(cudaGraphConditionalHandle handle, int* value)
        {
            if (threadIdx.x + blockIdx.x * blockDim.x == 0)
                cudaGraphSetConditional(handle, *value);
        }

        extern "C" __global__ void set_conditional_else_handle_kernel(cudaGraphConditionalHandle handle, int* value)
        {
            if (threadIdx.x + blockIdx.x * blockDim.x == 0)
                cudaGraphSetConditional(handle, !*value);
        }

        extern "C" __global__ void set_conditional_if_else_handles_kernel(cudaGraphConditionalHandle if_handle, cudaGraphConditionalHandle else_handle, int* value)
        {
            if (threadIdx.x + blockIdx.x * blockDim.x == 0)
            {
                cudaGraphSetConditional(if_handle, *value);
                cudaGraphSetConditional(else_handle, !*value);
            }
        }
    )";

    // avoid recompilation
    ModuleKey key = { arch, use_ptx };
    auto it = g_conditional_modules.find(key);
    if (it != g_conditional_modules.end())
        return it->second;

    nvrtcProgram prog;
    if (!check_nvrtc(nvrtcCreateProgram(&prog, kernel_source, "conditional_kernels", 0, NULL, NULL)))
        return NULL;

    char arch_opt[128];
    if (use_ptx)
        snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d", arch);
    else
        snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=sm_%d", arch);

    std::vector<const char*> opts;
    opts.push_back(arch_opt);

    const bool print_debug = (std::getenv("WARP_DEBUG") != nullptr);
    if (print_debug) {
        printf("NVRTC options (conditional module, arch=%d, use_ptx=%s):\n", arch, use_ptx ? "true" : "false");
        for (auto o : opts) {
            printf("%s\n", o);
        }
    }

    if (!check_nvrtc(nvrtcCompileProgram(prog, int(opts.size()), opts.data()))) {
        size_t log_size;
        if (check_nvrtc(nvrtcGetProgramLogSize(prog, &log_size))) {
            std::vector<char> log(log_size);
            if (check_nvrtc(nvrtcGetProgramLog(prog, log.data())))
                fprintf(stderr, "%s", log.data());
        }
        nvrtcDestroyProgram(&prog);
        return NULL;
    }

    // get output
    char* output = NULL;
    size_t output_size = 0;

    if (use_ptx) {
        check_nvrtc(nvrtcGetPTXSize(prog, &output_size));
        if (output_size > 0) {
            output = new char[output_size];
            if (check_nvrtc(nvrtcGetPTX(prog, output)))
                g_conditional_modules[key] = output;
        }
    } else {
        check_nvrtc(nvrtcGetCUBINSize(prog, &output_size));
        if (output_size > 0) {
            output = new char[output_size];
            if (check_nvrtc(nvrtcGetCUBIN(prog, output)))
                g_conditional_modules[key] = output;
        }
    }

    nvrtcDestroyProgram(&prog);

    // return CUBIN or PTX data
    return output;
}


// Load module with conditional helper kernels
static CUmodule load_conditional_module(void* context, int arch, bool use_ptx)
{
    ContextInfo* context_info = get_context_info(context);
    if (!context_info)
        return NULL;

    // check if already loaded
    if (context_info->conditional_module)
        return context_info->conditional_module;

    // compile if needed
    void* compiled_module = compile_conditional_module(arch, use_ptx);
    if (!compiled_module) {
        fprintf(stderr, "Warp error: Failed to compile conditional kernels\n");
        return NULL;
    }

    // load module (handles both PTX and CUBIN data automatically)
    CUmodule module = NULL;
    if (!check_cu(cuModuleLoadDataEx_f(&module, compiled_module, 0, NULL, NULL))) {
        fprintf(stderr, "Warp error: Failed to load conditional kernels module\n");
        return NULL;
    }

    context_info->conditional_module = module;

    return module;
}

static CUfunction get_conditional_kernel(void* context, int arch, bool use_ptx, const char* name)
{
    // load module if needed
    CUmodule module = load_conditional_module(context, arch, use_ptx);
    if (!module)
        return NULL;

    CUfunction kernel;
    if (!check_cu(cuModuleGetFunction_f(&kernel, module, name))) {
        fprintf(stderr, "Warp error: Failed to get kernel %s\n", name);
        return NULL;
    }

    return kernel;
}

// https://developer.nvidia.com/blog/constructing-cuda-graphs-with-dynamic-parameters/#combined_approach
// https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes/
// condition is a gpu pointer
// if_graph_ret and else_graph_ret should be NULL if not needed
bool wp_cuda_graph_insert_if_else(
    void* context, void* stream, int arch, bool use_ptx, int* condition, void** if_graph_ret, void** else_graph_ret
)
{
    bool has_if = if_graph_ret != NULL;
    bool has_else = else_graph_ret != NULL;
    int num_branches = int(has_if) + int(has_else);

    // if neither the IF nor ELSE branches are required, it's a no-op
    if (num_branches == 0)
        return true;

    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);

    // Get the current stream capturing graph
    CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
    cudaGraph_t cuda_graph = NULL;
    const cudaGraphNode_t* capture_deps = NULL;
    size_t dep_count = 0;
    if (!check_cu(
            cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &cuda_graph, &capture_deps, &dep_count)
        ))
        return false;

    // abort if not capturing
    if (!cuda_graph || capture_status != CU_STREAM_CAPTURE_STATUS_ACTIVE) {
        wp::set_error_string("Stream is not capturing");
        return false;
    }

    // Multi-graph IF-ELSE nodes are supported starting with CUDA 12.8, but CUDA 12.8 and 12.9 drivers
    // can reparent nodes from child graphs incorrectly during instantiation. Use two single-body conditional nodes
    // until CUDA 12.x is no longer supported; the driver issue was fixed in CUDA 13.0.
    if (num_branches == 1) {
        cudaGraphConditionalHandle handle;
        check_cuda(cudaGraphConditionalHandleCreate(&handle, cuda_graph));

        // run a kernel to set the condition handle from the condition pointer
        // (need to negate the condition if only the else branch is used)
        CUfunction kernel;
        if (has_if)
            kernel = get_conditional_kernel(context, arch, use_ptx, "set_conditional_if_handle_kernel");
        else
            kernel = get_conditional_kernel(context, arch, use_ptx, "set_conditional_else_handle_kernel");

        if (!kernel) {
            wp::set_error_string("Failed to get built-in conditional kernel");
            return false;
        }

        void* kernel_args[2];
        kernel_args[0] = &handle;
        kernel_args[1] = &condition;

        if (!check_cu(cuLaunchKernel_f(kernel, 1, 1, 1, 1, 1, 1, 0, cuda_stream, kernel_args, NULL)))
            return false;

        if (!check_cu(
                cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &cuda_graph, &capture_deps, &dep_count)
            ))
            return false;

        // create conditional node
        CUgraphNode condition_node;
        CUgraphNodeParams condition_params = { CU_GRAPH_NODE_TYPE_CONDITIONAL };
        condition_params.conditional.handle = handle;
        condition_params.conditional.type = CU_GRAPH_COND_TYPE_IF;
        condition_params.conditional.size = num_branches;
        condition_params.conditional.ctx = get_current_context();
        if (!check_cu(cuGraphAddNode_f(&condition_node, cuda_graph, capture_deps, NULL, dep_count, &condition_params)))
            return false;

        if (!check_cu(
                cuStreamUpdateCaptureDependencies_f(cuda_stream, &condition_node, 1, cudaStreamSetCaptureDependencies)
            ))
            return false;

        if (num_branches == 1) {
            if (has_if)
                *if_graph_ret = condition_params.conditional.phGraph_out[0];
            else
                *else_graph_ret = condition_params.conditional.phGraph_out[0];
        } else {
            *if_graph_ret = condition_params.conditional.phGraph_out[0];
            *else_graph_ret = condition_params.conditional.phGraph_out[1];
        }
    } else {
        // Create IF node followed by an additional IF node with negated condition
        cudaGraphConditionalHandle if_handle, else_handle;
        check_cuda(cudaGraphConditionalHandleCreate(&if_handle, cuda_graph));
        check_cuda(cudaGraphConditionalHandleCreate(&else_handle, cuda_graph));

        CUfunction kernel = get_conditional_kernel(context, arch, use_ptx, "set_conditional_if_else_handles_kernel");
        if (!kernel) {
            wp::set_error_string("Failed to get built-in conditional kernel");
            return false;
        }

        void* kernel_args[3];
        kernel_args[0] = &if_handle;
        kernel_args[1] = &else_handle;
        kernel_args[2] = &condition;

        if (!check_cu(cuLaunchKernel_f(kernel, 1, 1, 1, 1, 1, 1, 0, cuda_stream, kernel_args, NULL)))
            return false;

        if (!check_cu(
                cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &cuda_graph, &capture_deps, &dep_count)
            ))
            return false;

        CUgraphNode if_node;
        CUgraphNodeParams if_params = { CU_GRAPH_NODE_TYPE_CONDITIONAL };
        if_params.conditional.handle = if_handle;
        if_params.conditional.type = CU_GRAPH_COND_TYPE_IF;
        if_params.conditional.size = 1;
        if_params.conditional.ctx = get_current_context();
        if (!check_cu(cuGraphAddNode_f(&if_node, cuda_graph, capture_deps, NULL, dep_count, &if_params)))
            return false;

        CUgraphNode else_node;
        CUgraphNodeParams else_params = { CU_GRAPH_NODE_TYPE_CONDITIONAL };
        else_params.conditional.handle = else_handle;
        else_params.conditional.type = CU_GRAPH_COND_TYPE_IF;
        else_params.conditional.size = 1;
        else_params.conditional.ctx = get_current_context();
        if (!check_cu(cuGraphAddNode_f(&else_node, cuda_graph, &if_node, NULL, 1, &else_params)))
            return false;

        if (!check_cu(
                cuStreamUpdateCaptureDependencies_f(cuda_stream, &else_node, 1, cudaStreamSetCaptureDependencies)
            ))
            return false;

        *if_graph_ret = if_params.conditional.phGraph_out[0];
        *else_graph_ret = else_params.conditional.phGraph_out[0];
    }

    return true;
}

// graph node type names for intelligible error reporting
static const char* get_graph_node_type_name(CUgraphNodeType type)
{
    static const std::unordered_map<CUgraphNodeType, const char*> names {
        { CU_GRAPH_NODE_TYPE_KERNEL, "kernel launch" },
        { CU_GRAPH_NODE_TYPE_MEMCPY, "memcpy" },
        { CU_GRAPH_NODE_TYPE_MEMSET, "memset" },
        { CU_GRAPH_NODE_TYPE_HOST, "host execution" },
        { CU_GRAPH_NODE_TYPE_GRAPH, "graph launch" },
        { CU_GRAPH_NODE_TYPE_EMPTY, "empty node" },
        { CU_GRAPH_NODE_TYPE_WAIT_EVENT, "event wait" },
        { CU_GRAPH_NODE_TYPE_EVENT_RECORD, "event record" },
        { CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL, "semaphore signal" },
        { CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT, "semaphore wait" },
        { CU_GRAPH_NODE_TYPE_MEM_ALLOC, "memory allocation" },
        { CU_GRAPH_NODE_TYPE_MEM_FREE, "memory deallocation" },
        { CU_GRAPH_NODE_TYPE_BATCH_MEM_OP, "batched mem op" },
        { CU_GRAPH_NODE_TYPE_CONDITIONAL, "conditional node" },
    };

    auto it = names.find(type);
    if (it != names.end())
        return it->second;
    else
        return "unknown node";
}

// check if a graph can be launched as a child graph
static bool is_valid_child_graph(void* child_graph)
{
    // Node types that cudaGraphAddChildGraphNode() rejects because it clones the
    // child graph. CUDA 12.9+ accepts alloc/free nodes if the child is moved into
    // the parent instead, but moving consumes the caller's graph. Conditional
    // nodes are rejected either way.
    static const std::unordered_set<CUgraphNodeType> disallowed_nodes {
        CU_GRAPH_NODE_TYPE_MEM_ALLOC,
        CU_GRAPH_NODE_TYPE_MEM_FREE,
        CU_GRAPH_NODE_TYPE_CONDITIONAL,
    };

    if (!child_graph) {
        wp::set_error_string("Child graph is null");
        return false;
    }

    size_t num_nodes = 0;
    if (!check_cuda(cudaGraphGetNodes((cudaGraph_t)child_graph, NULL, &num_nodes)))
        return false;
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    if (!check_cuda(cudaGraphGetNodes((cudaGraph_t)child_graph, nodes.data(), &num_nodes)))
        return false;

    for (size_t i = 0; i < num_nodes; i++) {
        // note: we use the driver API to get the node type, otherwise some nodes are not recognized correctly
        CUgraphNodeType node_type;
        check_cu(cuGraphNodeGetType_f(nodes[i], &node_type));
        auto it = disallowed_nodes.find(node_type);
        if (it != disallowed_nodes.end()) {
            wp::set_error_string(
                "Child graph contains an unsupported operation (%s)", get_graph_node_type_name(node_type)
            );
            return false;
        }
    }

    return true;
}

// check if a graph can be used as a conditional body graph
// https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-node-body-graph-requirements
bool wp_cuda_graph_check_conditional_body(void* body_graph)
{
    static const std::unordered_set<CUgraphNodeType> allowed_nodes {
        CU_GRAPH_NODE_TYPE_MEMCPY, CU_GRAPH_NODE_TYPE_MEMSET, CU_GRAPH_NODE_TYPE_KERNEL,
        CU_GRAPH_NODE_TYPE_GRAPH,  CU_GRAPH_NODE_TYPE_EMPTY,  CU_GRAPH_NODE_TYPE_CONDITIONAL,
    };

    if (!body_graph) {
        wp::set_error_string("Conditional body graph is null");
        return false;
    }

    size_t num_nodes = 0;
    if (!check_cuda(cudaGraphGetNodes((cudaGraph_t)body_graph, NULL, &num_nodes)))
        return false;
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    if (!check_cuda(cudaGraphGetNodes((cudaGraph_t)body_graph, nodes.data(), &num_nodes)))
        return false;

    for (size_t i = 0; i < num_nodes; i++) {
        // note: we use the driver API to get the node type, otherwise some nodes are not recognized correctly
        CUgraphNodeType node_type;
        check_cu(cuGraphNodeGetType_f(nodes[i], &node_type));
        if (allowed_nodes.find(node_type) == allowed_nodes.end()) {
            wp::set_error_string(
                "Conditional body graph contains an unsupported operation (%s)", get_graph_node_type_name(node_type)
            );
            return false;
        } else if (node_type == CU_GRAPH_NODE_TYPE_GRAPH) {
            // check nested child graphs recursively
            cudaGraph_t child_graph = NULL;
            if (!check_cuda(cudaGraphChildGraphNodeGetGraph(nodes[i], &child_graph)))
                return false;
            if (!wp_cuda_graph_check_conditional_body(child_graph))
                return false;
        }
    }

    return true;
}

bool wp_cuda_graph_insert_child_graph(void* context, void* stream, void* child_graph)
{
    if (!is_valid_child_graph(child_graph))
        return false;

    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);

    // Get the current stream capturing graph
    CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
    void* cuda_graph = NULL;
    const CUgraphNode* capture_deps = NULL;
    size_t dep_count = 0;
    if (!check_cu(cuStreamGetCaptureInfo_f(
            cuda_stream, &capture_status, nullptr, (cudaGraph_t*)&cuda_graph, &capture_deps, &dep_count
        )))
        return false;

    if (!wp_cuda_graph_pause_capture(context, cuda_stream, &cuda_graph))
        return false;

    cudaGraphNode_t body_node;
    if (!check_cuda(cudaGraphAddChildGraphNode(
            &body_node, static_cast<cudaGraph_t>(cuda_graph), capture_deps, dep_count,
            static_cast<cudaGraph_t>(child_graph)
        )))
        return false;

    if (!wp_cuda_graph_resume_capture(context, cuda_stream, cuda_graph))
        return false;

    if (!check_cu(cuStreamUpdateCaptureDependencies_f(cuda_stream, &body_node, 1, cudaStreamSetCaptureDependencies)))
        return false;

    return true;
}

bool wp_cuda_graph_insert_while(
    void* context, void* stream, int arch, bool use_ptx, int* condition, void** body_graph_ret, uint64_t* handle_ret
)
{
    // if there's no body, it's a no-op
    if (!body_graph_ret)
        return true;

    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);

    // Get the current stream capturing graph
    CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
    cudaGraph_t cuda_graph = NULL;
    const cudaGraphNode_t* capture_deps = NULL;
    size_t dep_count = 0;
    if (!check_cu(
            cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &cuda_graph, &capture_deps, &dep_count)
        ))
        return false;

    // abort if not capturing
    if (!cuda_graph || capture_status != CU_STREAM_CAPTURE_STATUS_ACTIVE) {
        wp::set_error_string("Stream is not capturing");
        return false;
    }

    cudaGraphConditionalHandle handle;
    if (!check_cuda(cudaGraphConditionalHandleCreate(&handle, cuda_graph)))
        return false;

    // launch a kernel to set the condition handle from condition pointer
    CUfunction kernel = get_conditional_kernel(context, arch, use_ptx, "set_conditional_if_handle_kernel");
    if (!kernel) {
        wp::set_error_string("Failed to get built-in conditional kernel");
        return false;
    }

    void* kernel_args[2];
    kernel_args[0] = &handle;
    kernel_args[1] = &condition;

    if (!check_cu(cuLaunchKernel_f(kernel, 1, 1, 1, 1, 1, 1, 0, cuda_stream, kernel_args, NULL)))
        return false;

    if (!check_cu(
            cuStreamGetCaptureInfo_f(cuda_stream, &capture_status, nullptr, &cuda_graph, &capture_deps, &dep_count)
        ))
        return false;

    // insert conditional graph node
    CUgraphNode while_node;
    CUgraphNodeParams while_params = { CU_GRAPH_NODE_TYPE_CONDITIONAL };
    while_params.conditional.handle = handle;
    while_params.conditional.type = CU_GRAPH_COND_TYPE_WHILE;
    while_params.conditional.size = 1;
    while_params.conditional.ctx = get_current_context();
    if (!check_cu(cuGraphAddNode_f(&while_node, cuda_graph, capture_deps, NULL, dep_count, &while_params)))
        return false;

    if (!check_cu(cuStreamUpdateCaptureDependencies_f(cuda_stream, &while_node, 1, cudaStreamSetCaptureDependencies)))
        return false;

    *body_graph_ret = while_params.conditional.phGraph_out[0];
    *handle_ret = handle;

    return true;
}

bool wp_cuda_graph_set_condition(void* context, void* stream, int arch, bool use_ptx, int* condition, uint64_t handle)
{
    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);

    // launch a kernel to set the condition handle from condition pointer
    CUfunction kernel = get_conditional_kernel(context, arch, use_ptx, "set_conditional_if_handle_kernel");
    if (!kernel) {
        wp::set_error_string("Failed to get built-in conditional kernel");
        return false;
    }

    void* kernel_args[2];
    kernel_args[0] = &handle;
    kernel_args[1] = &condition;

    if (!check_cu(cuLaunchKernel_f(kernel, 1, 1, 1, 1, 1, 1, 0, cuda_stream, kernel_args, NULL)))
        return false;

    return true;
}

#else
// stubs for conditional graph node API if CUDA toolkit is too old.

bool wp_cuda_graph_insert_if_else(
    void* context, void* stream, int arch, bool use_ptx, int* condition, void** if_graph_ret, void** else_graph_ret
)
{
    wp::set_error_string("Warp error: Warp must be built with CUDA Toolkit 12.4+ to enable conditional graph nodes");
    return false;
}

bool wp_cuda_graph_insert_while(
    void* context, void* stream, int arch, bool use_ptx, int* condition, void** body_graph_ret, uint64_t* handle_ret
)
{
    wp::set_error_string("Warp error: Warp must be built with CUDA Toolkit 12.4+ to enable conditional graph nodes");
    return false;
}

bool wp_cuda_graph_set_condition(void* context, void* stream, int arch, bool use_ptx, int* condition, uint64_t handle)
{
    wp::set_error_string("Warp error: Warp must be built with CUDA Toolkit 12.4+ to enable conditional graph nodes");
    return false;
}

bool wp_cuda_graph_insert_child_graph(void* context, void* stream, void* child_graph)
{
    wp::set_error_string("Warp error: Warp must be built with CUDA Toolkit 12.4+ to enable conditional graph nodes");
    return false;
}

bool wp_cuda_graph_check_conditional_body(void* body_graph)
{
    wp::set_error_string("Warp error: Warp must be built with CUDA Toolkit 12.4+ to enable conditional graph nodes");
    return false;
}

#endif  // support for conditional graph nodes


bool wp_cuda_graph_launch(void* graph_exec, void* stream)
{
    // TODO: allow naming graphs?
    begin_cuda_range(WP_TIMING_GRAPH, stream, get_stream_context(stream), "graph");

    bool result = check_cuda(cudaGraphLaunch((cudaGraphExec_t)graph_exec, (cudaStream_t)stream));

    end_cuda_range(WP_TIMING_GRAPH, stream);

    return result;
}

bool wp_cuda_graph_destroy(void* context, void* graph)
{
    return release_or_defer(ReleaseKind::Graph, context, (uint64_t)graph);
}

bool wp_cuda_graph_exec_destroy(void* context, void* graph_exec)
{
    return release_or_defer(ReleaseKind::GraphExec, context, (uint64_t)graph_exec);
}

bool write_file(const char* data, size_t size, std::string filename, const char* mode)
{
    const bool print_debug = (std::getenv("WARP_DEBUG") != nullptr);
    if (print_debug) {
        printf("Writing %zu B to %s (%s)\n", size, filename.c_str(), mode);
    }
    FILE* file = fopen(filename.c_str(), mode);
    if (file) {
        if (fwrite(data, 1, size, file) != size) {
            fprintf(stderr, "Warp error: Failed to write to output file '%s'\n", filename.c_str());
            return false;
        }
        fclose(file);
        return true;
    } else {
        fprintf(stderr, "Warp error: Failed to open file '%s'\n", filename.c_str());
        return false;
    }
}

// NVRTC and nvJitLink count the PTX string's NUL terminator in its size.
// Leaving it out keeps the PTX files Warp writes plain text; the module
// loaders append their own terminator.
static size_t ptx_size_without_nul(const char* ptx, size_t size)
{
    return (size > 0 && ptx[size - 1] == '\0') ? size - 1 : size;
}

#if WP_ENABLE_MATHDX && !defined(__HIP_PLATFORM_AMD__)
bool check_nvjitlink_result(nvJitLinkHandle handle, nvJitLinkResult result, const char* file, int line)
{
    if (result != NVJITLINK_SUCCESS) {
        fprintf(stderr, "nvJitLink error: %d on %s:%d\n", (int)result, file, line);
        size_t lsize;
        result = nvJitLinkGetErrorLogSize(handle, &lsize);
        if (result == NVJITLINK_SUCCESS && lsize > 0) {
            std::vector<char> log(lsize);
            result = nvJitLinkGetErrorLog(handle, log.data());
            if (result == NVJITLINK_SUCCESS) {
                fprintf(stderr, "%s\n", log.data());
            }
        }
        return false;
    } else {
        return true;
    }
}

// Link Warp's NVRTC LTO-IR with the MathDx inputs. On success, `output` holds
// the linked PTX or CUBIN instead of the LTO-IR. With `quiet_nvvm_error`, an
// NVVM failure in nvJitLinkComplete() is returned without printing its log, so
// the caller can retry with other options.
static nvJitLinkResult link_ltoirs(
    std::vector<char>& output,
    std::vector<const char*>& lopts,
    bool use_ptx,
    size_t num_ltoirs,
    char** ltoirs,
    size_t* ltoir_sizes,
    int* ltoir_input_types,
    bool quiet_nvvm_error
)
{
    nvJitLinkHandle handle = nullptr;
    nvJitLinkResult result = nvJitLinkCreate(&handle, lopts.size(), lopts.data());
    if (!check_nvjitlink(handle, result))
        return result;

    result = nvJitLinkAddData(handle, NVJITLINK_INPUT_LTOIR, output.data(), output.size(), "nvrtc_output");
    check_nvjitlink(handle, result);

    for (size_t ltoidx = 0; ltoidx < num_ltoirs && result == NVJITLINK_SUCCESS; ltoidx++) {
        nvJitLinkInputType input_type = static_cast<nvJitLinkInputType>(ltoir_input_types[ltoidx]);
        result = nvJitLinkAddData(handle, input_type, ltoirs[ltoidx], ltoir_sizes[ltoidx], "lto_online");
        check_nvjitlink(handle, result);
    }

    if (result == NVJITLINK_SUCCESS) {
        result = nvJitLinkComplete(handle);
        if (!(quiet_nvvm_error && result == NVJITLINK_ERROR_NVVM_COMPILE))
            check_nvjitlink(handle, result);
    }

    if (result == NVJITLINK_SUCCESS) {
        size_t linked_size = 0;
        std::vector<char> linked;
        if (use_ptx) {
            check_nvjitlink(handle, nvJitLinkGetLinkedPtxSize(handle, &linked_size));
            linked.resize(linked_size);
            check_nvjitlink(handle, nvJitLinkGetLinkedPtx(handle, linked.data()));
        } else {
            check_nvjitlink(handle, nvJitLinkGetLinkedCubinSize(handle, &linked_size));
            linked.resize(linked_size);
            check_nvjitlink(handle, nvJitLinkGetLinkedCubin(handle, linked.data()));
        }
        output.swap(linked);
    }

    check_nvjitlink(handle, nvJitLinkDestroy(&handle));
    return result;
}
#endif

// Whether a debug-mode NVRTC build compiles device-debug code (-G). Windows
// debug builds keep assertions and line info only.
static bool nvrtc_device_debug(bool debug)
{
#ifdef _WIN32
    (void)debug;
    return false;
#else
    return debug;
#endif
}

// Append every NVRTC option shared by Warp's normal module compiler and APIC's
// portable source-recompile path. Keep path-specific options (include paths,
// precompiled headers, link inputs, and compile-time tracing) in the callers.
// In particular, CUDA-version workarounds belong here so a source-recompiled
// APIC module cannot silently drift from the module used during capture.
static void append_common_nvrtc_compile_options(
    std::vector<const char*>& options,
    bool use_ptx,
    int arch,
    bool debug,
    int optimization_level,
    bool verify_fp,
    bool fast_math,
    bool fuse_fp,
    bool lineinfo
)
{
    options.push_back("--std=c++17");

#if CUDA_VERSION >= 12080 && CUDA_VERSION < 13000
    // CUDA 12 miscompiles optimized CUBIN texture sampling when texture handles
    // vary across lanes on sm_90 and newer targets. CUDA 12.8 is covered as a
    // precaution because it is not exercised in CI.
    const bool is_affected_texture_cubin_target = arch >= 90;
#else
    // CUDA 13 CUBIN has not reproduced the miscompile on any target tested so far.
    const bool is_affected_texture_cubin_target = false;
#endif

#if CUDA_VERSION >= 12080 && CUDA_VERSION < 12090
    // Precaution, untested: CUDA 12.8 is not expected to honor optimization
    // levels here, so even level 0 may trigger the miscompile.
    const bool optimizations_may_trigger_texture_bug = true;
#else
    const bool optimizations_may_trigger_texture_bug = optimization_level > 0;
#endif

    if (!use_ptx && is_affected_texture_cubin_target && optimizations_may_trigger_texture_bug)
        options.push_back("--define-macro=WP_WORKAROUND_CUDA_TEXTURE_CUBIN");

    // CUDA 12.9+ supports --Ofast-compile, which works inversely to normal -O
    // optimization levels.
#if CUDA_VERSION >= 12090
    switch (optimization_level) {
    case 0:
#if CUDA_VERSION >= 13010
        // CUDA 13.1+ corrupts process-wide NVRTC compiler state after a
        // --Ofast-compile=max build. Later builds can then emit invalid parameter
        // addressing, so use the next-fastest setting until NVIDIA fixes NVRTC.
        options.push_back("--Ofast-compile=mid");
#else
        options.push_back("--Ofast-compile=max");
#endif
        break;
    case 1:
        options.push_back("--Ofast-compile=mid");
        break;
    case 2:
        options.push_back("--Ofast-compile=min");
        break;
    default:
        options.push_back("--Ofast-compile=0");
        break;  // 3 and up
    }
#endif

    if (debug) {
        options.push_back("--define-macro=_DEBUG");
        options.push_back("--generate-line-info");
        if (nvrtc_device_debug(debug))
            options.push_back("--device-debug");  // -G
    } else {
        options.push_back("--define-macro=NDEBUG");

        if (lineinfo)
            options.push_back("--generate-line-info");
    }

    if (verify_fp)
        options.push_back("--define-macro=WP_VERIFY_FP");
    else
        options.push_back("--undefine-macro=WP_VERIFY_FP");

#if WP_ENABLE_MATHDX
    options.push_back("--define-macro=WP_ENABLE_MATHDX=1");
#else
    options.push_back("--define-macro=WP_ENABLE_MATHDX=0");
#endif

    if (fast_math)
        options.push_back("--use_fast_math");

    if (fuse_fp)
        options.push_back("--fmad=true");
    else
        options.push_back("--fmad=false");

    options.push_back("--device-as-default-execution-space");
    options.push_back("--extra-device-vectorization");
    options.push_back("--restrict");
    options.push_back("--diag-suppress=177,550");  // "was declared but never referenced", "was set but never used"
}

#if defined(__HIP_PLATFORM_AMD__)
// The HIPRTC options shared by every HIP module compile: wp_cuda_compile_program() and the API-capture
// replay fallback. Architecture and include options are added by the caller.
static void append_hiprtc_compile_options(
    std::vector<std::string>& stored_options,
    bool debug,
    int optimization_level,
    bool verify_fp,
    bool fast_math,
    bool fuse_fp,
    bool lineinfo
)
{
    stored_options.push_back("--std=c++17");

    // HIP: prevent hipRTC optimizer from hanging on deeply-nested template
    // instantiations (e.g. hipcub::DeviceReduce, Newton VBD solver kernels).
    // Without these flags, hipRTC can stall for 30+ minutes on a single kernel.
    // Matches the flags used in the AOT build path (build_dll.py hip_fp_flags).
    stored_options.push_back("-fno-finite-math-only");
    stored_options.push_back("-fno-associative-math");
    stored_options.push_back("-fno-reciprocal-math");
    stored_options.push_back("-fno-strict-aliasing");

    // Disable RDNA3.5 "true16" 16-bit register mode. ROCm 7.2's AMDGPU backend
    // misallocates the _hi16/_lo16 subregisters it produces for packed
    // float16/bfloat16 code, failing at -O2/-O3 with "Illegal instruction:
    // Operand has incorrect register class" on kernels that mix half-precision
    // vector/matrix ops (e.g. test_vec_scalar_ops). Forcing 16-bit ops through
    // 32-bit registers avoids the buggy allocation; the AOT build passes the
    // same flag (build_dll.py).
    stored_options.push_back("-Xclang");
    stored_options.push_back("-target-feature");
    stored_options.push_back("-Xclang");
    stored_options.push_back("-real-true16");

    if (debug) {
        stored_options.push_back("-O0");
        stored_options.push_back("-g");
    } else if (optimization_level >= 0) {
        stored_options.push_back(std::string("-O") + std::to_string(optimization_level));
    }

    if (!debug) {
        // Match NVRTC (and the warp_rocm port): define NDEBUG in release mode.
        // Without it, device-side assert() in array.h/builtin.h stays live in
        // every JIT kernel: ~3.3x larger code objects and ~2x slower simulation
        // kernels measured on gfx1151 (mujoco-warp humanoid at 1024 worlds).
        stored_options.push_back("-DNDEBUG");
    }

    // Enable the floating-point verification checks (array.h/builtin.h FP_CHECK)
    // when requested, matching the NVRTC path (--define-macro=WP_VERIFY_FP). The
    // checks printf on non-finite values; their assert(0) is a no-op under NDEBUG.
    if (verify_fp)
        stored_options.push_back("-DWP_VERIFY_FP");

    // -ffast-math leaves fp32 denormals on, unlike --use_fast_math on CUDA, so a guard such as
    // `if (l > 0)` passes for a denormal `l` that the approximate rcp/rsq then treat as zero.
    // It also lets the compiler reassociate, which --use_fast_math does not, so sums that must
    // cancel, such as equal and opposite forces, no longer do. And it implies -ffinite-math-only,
    // which --use_fast_math does not: isinf/isnan fold to false and comparisons with infinity
    // are dropped, so a kernel that treats an infinite stiffness as a hard constraint takes the
    // finite branch. The -fno-finite-math-only pushed above is overridden by order, so it is
    // repeated after -ffast-math.
    if (fast_math) {
        stored_options.push_back("-ffast-math");
        stored_options.push_back("-fno-finite-math-only");
        stored_options.push_back("-fno-associative-math");
        stored_options.push_back("-fgpu-flush-denormals-to-zero");
    }

    // clang's HIP default already contracts (fast-honor-pragmas), so fuse_fp=false has to say so
    // explicitly to match --fmad=false on CUDA.
    if (fuse_fp)
        stored_options.push_back("-ffp-contract=fast");
    else
        stored_options.push_back("-ffp-contract=off");

    if (lineinfo)
        stored_options.push_back("-gline-tables-only");
}

// The system include directories the Python build passes to every HIPRTC compile (warp/_src/build.py):
// the ROCm headers and the GCC headers (<stddef.h>, <float.h>, ...), which HIPRTC does not bundle.
static void append_hiprtc_system_include_options(std::vector<std::string>& stored_options)
{
    const char* rocm_path = getenv("ROCM_PATH");
    stored_options.push_back(std::string("-I") + ((rocm_path && rocm_path[0]) ? rocm_path : "/opt/rocm") + "/include");
    // the newest GCC version directory (numeric, so 13 ranks above 9)
    std::string gcc_include = "/usr/lib/gcc/x86_64-linux-gnu/13/include";
    long newest_version = -1;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator("/usr/lib/gcc/x86_64-linux-gnu", ec)) {
        const std::string name = entry.path().filename().string();
        char* end = nullptr;
        const long version = strtol(name.c_str(), &end, 10);
        if (end == name.c_str() || *end != '\0')
            continue;
        const std::string candidate = entry.path().string() + "/include";
        if (version > newest_version && std::filesystem::is_directory(candidate, ec)) {
            newest_version = version;
            gcc_include = candidate;
        }
    }
    stored_options.push_back("-I" + gcc_include);
}
#endif  // defined(__HIP_PLATFORM_AMD__)

size_t wp_cuda_compile_program(
    const char* cuda_src,
    const char* program_name,
    int arch,
    const char* arch_suffix,
    const char* include_dir,
    int num_cuda_include_dirs,
    const char** cuda_include_dirs,
    bool debug,
    int optimization_level,
    bool verbose,
    bool verify_fp,
    bool fast_math,
    bool fuse_fp,
    bool lineinfo,
    bool compile_time_trace,
    bool precompiled_headers,
    const char* output_path,
    const char* pch_dir,
    size_t num_ltoirs,
    char** ltoirs,
    size_t* ltoir_sizes,
    int* ltoir_input_types
)
{
#if defined(__HIP_PLATFORM_AMD__)
    (void)verify_fp;
    (void)ltoirs;
    (void)ltoir_sizes;
    (void)ltoir_input_types;
    // HIPRTC has no precompiled headers. The request is ignored without a message, as the CUDA
    // path ignores it on toolkits before 12.8: a warning on every compile would reach every
    // caller that checks stderr, for a default setting the user did not choose.
    (void)precompiled_headers;
    (void)pch_dir;

    if (!cuda_src || !program_name || !output_path) {
        fprintf(stderr, "Warp HIP error: Invalid arguments to wp_cuda_compile_program\n");
        return size_t(-1);
    }

    if (num_ltoirs > 0) {
        fprintf(stderr, "Warp warning: HIPRTC LTO inputs are not supported, ignoring %zu inputs\n", num_ltoirs);
    }

    nvrtcProgram prog;
    nvrtcResult res = nvrtcCreateProgram(&prog, cuda_src, program_name, 0, nullptr, nullptr);
    if (!check_nvrtc(res))
        return size_t(res);

    std::vector<std::string> stored_options;
    std::vector<const char*> opts;

    if (arch_suffix && arch_suffix[0])
        stored_options.push_back(std::string("--gpu-architecture=") + arch_suffix);

    if (include_dir && include_dir[0])
        stored_options.push_back(std::string("-I") + include_dir);

    for (int i = 0; i < num_cuda_include_dirs; ++i) {
        if (cuda_include_dirs && cuda_include_dirs[i])
            stored_options.push_back(std::string("-I") + cuda_include_dirs[i]);
    }

    append_hiprtc_compile_options(stored_options, debug, optimization_level, verify_fp, fast_math, fuse_fp, lineinfo);
    // the option strings are complete now, so their c_str() pointers stay valid
    for (const std::string& option : stored_options)
        opts.push_back(option.c_str());

    if (verbose) {
        fprintf(stdout, "HIPRTC options:\n");
        for (auto option : opts)
            fprintf(stdout, "%s\n", option);
    }

    std::chrono::steady_clock::time_point compile_start;
    if (compile_time_trace)
        compile_start = std::chrono::steady_clock::now();

    res = nvrtcCompileProgram(prog, int(opts.size()), opts.data());

    if (compile_time_trace) {
        const auto compile_end = std::chrono::steady_clock::now();
        const double compile_ms = std::chrono::duration<double, std::milli>(compile_end - compile_start).count();
        const std::string trace_path = std::string(output_path) + "_compile-time-trace.json";
        const std::string trace = std::string("{\n") + "  \"tool\": \"hiprtc\",\n"
            + "  \"compile_ms\": " + std::to_string(compile_ms) + ",\n"
            + "  \"result\": " + std::to_string(static_cast<int>(res)) + "\n" + "}\n";
        if (!write_file(trace.data(), trace.size(), trace_path, "wb")) {
            fprintf(stderr, "Warp warning: Failed to write HIPRTC compile_time_trace to '%s'\n", trace_path.c_str());
        }
    }

    if (res != NVRTC_SUCCESS || verbose) {
        size_t log_size = 0;
        if (check_nvrtc(nvrtcGetProgramLogSize(prog, &log_size)) && log_size > 0) {
            std::vector<char> log(log_size);
            if (check_nvrtc(nvrtcGetProgramLog(prog, log.data()))) {
                if (res != NVRTC_SUCCESS)
                    fprintf(stderr, "%s", log.data());
                else
                    fprintf(stdout, "%s", log.data());
            }
        }

        if (res != NVRTC_SUCCESS) {
            nvrtcDestroyProgram(&prog);
            return size_t(res);
        }
    }

    size_t code_size = 0;
    if (!check_nvrtc(nvrtcGetPTXSize(prog, &code_size))) {
        nvrtcDestroyProgram(&prog);
        return size_t(-1);
    }

    std::vector<char> code(code_size);
    if (!check_nvrtc(nvrtcGetPTX(prog, code.data()))) {
        nvrtcDestroyProgram(&prog);
        return size_t(-1);
    }

    if (!write_file(code.data(), code.size(), output_path, "wb")) {
        nvrtcDestroyProgram(&prog);
        return size_t(-1);
    }

    check_nvrtc(nvrtcDestroyProgram(&prog));
    return res;
#else
    // use file extension to determine whether to output PTX, raw LTOIR, or CUBIN
    const char* output_ext = strrchr(output_path, '.');
    bool use_ptx = output_ext && strcmp(output_ext + 1, "ptx") == 0;
    bool use_ltoir = output_ext && strcmp(output_ext + 1, "ltoir") == 0;

    if (use_ltoir && num_ltoirs > 0) {
        fprintf(stderr, "Warp error: raw LTOIR output cannot be combined with external link inputs\n");
        return size_t(-1);
    }
    const bool print_debug = (std::getenv("WARP_DEBUG") != nullptr);

    // check include dir path len (path + option)
    const int max_path = 4096 + 16;
    if (strlen(include_dir) > max_path) {
        fprintf(stderr, "Warp error: Include path too long\n");
        return size_t(-1);
    }

    if (print_debug) {
        // Not available in all nvJitLink versions
        // unsigned major = 0;
        // unsigned minor = 0;
        // nvJitLinkVersion(&major, &minor);
        // printf("nvJitLink version %d.%d\n", major, minor);
        int major = 0;
        int minor = 0;
        nvrtcVersion(&major, &minor);
        printf("NVRTC version %d.%d\n", major, minor);
        printf("Kernel cache directory: %s\n", pch_dir);
    }

    char include_opt[max_path];
    strcpy(include_opt, "--include-path=");
    strcat(include_opt, include_dir);

    const int max_arch = 128;
    char arch_opt[max_arch];
    char arch_opt_lto[max_arch];

    // arch_suffix is "" (no suffix), "a" (arch-specific), or "f" (family-specific)
    const char* suffix = (arch_suffix != nullptr) ? arch_suffix : "";

    if (use_ptx) {
        snprintf(arch_opt, max_arch, "--gpu-architecture=compute_%d%s", arch, suffix);
        snprintf(arch_opt_lto, max_arch, "-arch=compute_%d%s", arch, suffix);
    } else {
        snprintf(arch_opt, max_arch, "--gpu-architecture=sm_%d%s", arch, suffix);
        snprintf(arch_opt_lto, max_arch, "-arch=sm_%d%s", arch, suffix);
    }

    std::vector<const char*> opts;
    opts.push_back(arch_opt);
    opts.push_back(include_opt);

    // Vector to store dynamically created option strings
    std::vector<std::string> stored_options;
    stored_options.reserve(static_cast<size_t>(num_cuda_include_dirs) + 2);

    if (precompiled_headers) {
        // CUDA 12.8+ supports precompiled headers
#if CUDA_VERSION >= 12080
        opts.push_back("-pch");
#if CUDA_VERSION < 13000
        // CUDA 12.x series puts .pch files in the current working directory unless explicitly set
        if (pch_dir != nullptr) {
            if (print_debug) {
                printf("PCH directory: %s\n", pch_dir);
            }
            std::string pch_dir_opt = std::string("--pch-dir=") + pch_dir;
            stored_options.push_back(pch_dir_opt);
            opts.push_back(stored_options.back().c_str());
        }
#endif
#endif
    }

    append_common_nvrtc_compile_options(
        opts, use_ptx, arch, debug, optimization_level, verify_fp, fast_math, fuse_fp, lineinfo
    );

    for (int i = 0; i < num_cuda_include_dirs; i++) {
        stored_options.push_back(std::string("--include-path=") + cuda_include_dirs[i]);
        opts.push_back(stored_options.back().c_str());
    }

    if (num_ltoirs > 0 || use_ltoir) {
        opts.push_back("-dlto");
        opts.push_back("--relocatable-device-code=true");
    }

    if (compile_time_trace) {
#if CUDA_VERSION >= 12080
        stored_options.push_back(
            std::string("--fdevice-time-trace=") + std::string(output_path).append("_compile-time-trace.json")
        );
        opts.push_back(stored_options.back().c_str());
#else
        fprintf(stderr, "Warp warning: CUDA version is less than 12.8, compile_time_trace is not supported\n");
#endif
    }

    nvrtcProgram prog;
    nvrtcResult res;

    res = nvrtcCreateProgram(
        &prog,  // prog
        cuda_src,  // buffer
        program_name,  // name
        0,  // numHeaders
        NULL,  // headers
        NULL
    );  // includeNames

    if (!check_nvrtc(res))
        return size_t(res);

    if (print_debug) {
        printf("NVRTC options:\n");
        for (auto o : opts) {
            printf("%s\n", o);
        }
    }
    res = nvrtcCompileProgram(prog, int(opts.size()), opts.data());

    if (!check_nvrtc(res) || verbose) {
        // get program log
        size_t log_size;
        if (check_nvrtc(nvrtcGetProgramLogSize(prog, &log_size))) {
            std::vector<char> log(log_size);
            if (check_nvrtc(nvrtcGetProgramLog(prog, log.data()))) {
                // todo: figure out better way to return this to python
                if (res != NVRTC_SUCCESS)
                    fprintf(stderr, "%s", log.data());
                else
                    fprintf(stdout, "%s", log.data());
            }
        }

        if (res != NVRTC_SUCCESS) {
            nvrtcDestroyProgram(&prog);
            return size_t(res);
        }
    }

    nvrtcResult (*get_output_size)(nvrtcProgram, size_t*);
    nvrtcResult (*get_output_data)(nvrtcProgram, char*);
    const char* output_mode;
    if (use_ltoir) {
        // Raw LTOIR artifact (e.g. a link object for an external device linker
        // such as tileiras); plain NVRTC, no nvJitLink step.
        get_output_size = nvrtcGetLTOIRSize;
        get_output_data = nvrtcGetLTOIR;
        output_mode = "wb";
    } else if (num_ltoirs > 0) {
#if WP_ENABLE_MATHDX
        get_output_size = nvrtcGetLTOIRSize;
        get_output_data = nvrtcGetLTOIR;
        output_mode = "wb";
#else
        fprintf(stderr, "Warp error: num_ltoirs > 0 but Warp was not built with MathDx support\n");
        return size_t(-1);
#endif
    } else if (use_ptx) {
        get_output_size = nvrtcGetPTXSize;
        get_output_data = nvrtcGetPTX;
        output_mode = "wt";
    } else {
        get_output_size = nvrtcGetCUBINSize;
        get_output_data = nvrtcGetCUBIN;
        output_mode = "wb";
    }

    // save output
    size_t output_size;
    res = get_output_size(prog, &output_size);
    if (check_nvrtc(res)) {
        std::vector<char> output(output_size);
        res = get_output_data(prog, output.data());
        if (check_nvrtc(res)) {

            // LTOIR case - need an extra step
            if (num_ltoirs > 0) {
#if WP_ENABLE_MATHDX
                if (ltoir_input_types == nullptr || ltoirs == nullptr || ltoir_sizes == nullptr) {
                    fprintf(
                        stderr, "Warp error: num_ltoirs > 0 but ltoir_input_types, ltoirs or ltoir_sizes are NULL\n"
                    );
                    return size_t(-1);
                }
                std::vector<const char*> lopts = { "-dlto", arch_opt_lto };
                if (use_ptx) {
                    lopts.push_back("-ptx");
                }
                if (print_debug) {
                    printf("nvJitLink options:\n");
                    for (auto o : lopts) {
                        printf("%s\n", o);
                    }
                }
                if (std::getenv("WARP_DUMP_LTOIR")) {
                    write_file(output.data(), output.size(), "nvrtc_output.ltoir", "wb");
                    for (size_t ltoidx = 0; ltoidx < num_ltoirs; ltoidx++) {
                        const char* ext = ".unknown";
                        switch (static_cast<nvJitLinkInputType>(ltoir_input_types[ltoidx])) {
                        case NVJITLINK_INPUT_CUBIN:
                            ext = ".cubin";
                            break;
                        case NVJITLINK_INPUT_LTOIR:
                            ext = ".ltoir";
                            break;
                        case NVJITLINK_INPUT_FATBIN:
                            ext = ".fatbin";
                            break;
                        default:
                            break;
                        }
                        write_file(
                            ltoirs[ltoidx], ltoir_sizes[ltoidx],
                            std::string("lto_online_") + std::to_string(ltoidx) + ext, "wb"
                        );
                    }
                }

                // nvJitLink's default optimizing link can fail on device-debug
                // LTO-IR for targets older than sm_100 with "Symbol name with
                // unsupported characters" (GH-2249). Linking without
                // optimization works but is much slower, so only fall back
                // to it after a failure. The retry passes -g with -O0 so that
                // nvJitLink generates debug information for the linked code
                // instead of relying on what the -G input carries.
                const bool retry_without_optimization = nvrtc_device_debug(debug);
                nvJitLinkResult link_result = link_ltoirs(
                    output, lopts, use_ptx, num_ltoirs, ltoirs, ltoir_sizes, ltoir_input_types,
                    retry_without_optimization && !print_debug
                );
                if (retry_without_optimization && link_result == NVJITLINK_ERROR_NVVM_COMPILE) {
                    fprintf(
                        stderr,
                        "Warp warning: nvJitLink failed to link device-debug code, retrying without "
                        "optimization (-O0). This can take several minutes for large modules.\n"
                    );
                    lopts.push_back("-g");
                    lopts.push_back("-O0");
                    if (print_debug) {
                        printf("nvJitLink retry options:\n");
                        for (auto o : lopts) {
                            printf("%s\n", o);
                        }
                    }
                    link_result = link_ltoirs(
                        output, lopts, use_ptx, num_ltoirs, ltoirs, ltoir_sizes, ltoir_input_types, false
                    );
                }
                if (link_result != NVJITLINK_SUCCESS) {
                    res = nvrtcResult(-1);
                }
#else
                fprintf(stderr, "Warp error: num_ltoirs > 0 but Warp was not built with MathDx support\n");
                return size_t(-1);
#endif
            }

            const size_t write_size = use_ptx ? ptx_size_without_nul(output.data(), output.size()) : output.size();
            if (!write_file(output.data(), write_size, output_path, output_mode)) {
                res = nvrtcResult(-1);
            }
        }
    }

    check_nvrtc(nvrtcDestroyProgram(&prog));

    return res;
#endif
}

#if WP_ENABLE_MATHDX
bool check_cufftdx_result(commondxStatusType result, const char* file, int line)
{
    if (result != commondxStatusType::COMMONDX_SUCCESS) {
        fprintf(stderr, "libmathdx cuFFTDx error: %d on %s:%d\n", (int)result, file, line);
        return false;
    } else {
        return true;
    }
}

bool check_cublasdx_result(commondxStatusType result, const char* file, int line)
{
    if (result != commondxStatusType::COMMONDX_SUCCESS) {
        fprintf(stderr, "libmathdx cuBLASDx error: %d on %s:%d\n", (int)result, file, line);
        return false;
    } else {
        return true;
    }
}

bool check_cusolver_result(commondxStatusType result, const char* file, int line)
{
    if (result != commondxStatusType::COMMONDX_SUCCESS) {
        fprintf(stderr, "libmathdx cuSOLVER error: %d on %s:%d\n", (int)result, file, line);
        return false;
    } else {
        return true;
    }
}

bool wp_cuda_compile_fft(
    const char* ltoir_output_path,
    const char* symbol_name,
    int num_include_dirs,
    const char** include_dirs,
    const char* mathdx_include_dir,
    int arch,
    int size,
    int elements_per_thread,
    int direction,
    int precision,
    int* shared_memory_size
)
{

    CHECK_ANY(ltoir_output_path != nullptr);
    CHECK_ANY(symbol_name != nullptr);
    CHECK_ANY(shared_memory_size != nullptr);
    // Includes currently unused
    CHECK_ANY(include_dirs == nullptr);
    CHECK_ANY(mathdx_include_dir == nullptr);
    CHECK_ANY(num_include_dirs == 0);

    bool res = true;
    cufftdxDescriptor h;
    CHECK_CUFFTDX(cufftdxCreateDescriptor(&h));

    // CUFFTDX_API_LMEM means each thread starts with a subset of the data
    CHECK_CUFFTDX(cufftdxSetOperatorInt64(h, cufftdxOperatorType::CUFFTDX_OPERATOR_API, cufftdxApi::CUFFTDX_API_LMEM));
    CHECK_CUFFTDX(cufftdxSetOperatorInt64(
        h, cufftdxOperatorType::CUFFTDX_OPERATOR_EXECUTION, commondxExecution::COMMONDX_EXECUTION_BLOCK
    ));
    CHECK_CUFFTDX(cufftdxSetOperatorInt64(h, cufftdxOperatorType::CUFFTDX_OPERATOR_SIZE, (long long)size));
    CHECK_CUFFTDX(
        cufftdxSetOperatorInt64(h, cufftdxOperatorType::CUFFTDX_OPERATOR_DIRECTION, (cufftdxDirection)direction)
    );
    CHECK_CUFFTDX(
        cufftdxSetOperatorInt64(h, cufftdxOperatorType::CUFFTDX_OPERATOR_PRECISION, (commondxPrecision)precision)
    );
    CHECK_CUFFTDX(cufftdxSetOperatorInt64(h, cufftdxOperatorType::CUFFTDX_OPERATOR_SM, (long long)(arch * 10)));
    CHECK_CUFFTDX(cufftdxSetOperatorInt64(
        h, cufftdxOperatorType::CUFFTDX_OPERATOR_ELEMENTS_PER_THREAD, (long long)(elements_per_thread)
    ));
    CHECK_CUFFTDX(cufftdxSetOperatorInt64(h, cufftdxOperatorType::CUFFTDX_OPERATOR_FFTS_PER_BLOCK, 1));

    CHECK_CUFFTDX(cufftdxSetOptionStr(h, commondxOption::COMMONDX_OPTION_SYMBOL_NAME, symbol_name));

    size_t lto_size = 0;
    CHECK_CUFFTDX(cufftdxGetLTOIRSize(h, &lto_size));

    std::vector<char> lto(lto_size);
    CHECK_CUFFTDX(cufftdxGetLTOIR(h, lto.size(), lto.data()));

    long long int smem = 0;
    CHECK_CUFFTDX(cufftdxGetTraitInt64(h, cufftdxTraitType::CUFFTDX_TRAIT_SHARED_MEMORY_SIZE, &smem));
    *shared_memory_size = (int)smem;

    if (!write_file(lto.data(), lto.size(), ltoir_output_path, "wb")) {
        res = false;
    }

    CHECK_CUFFTDX(cufftdxDestroyDescriptor(h));

    return res;
}

bool wp_cuda_compile_dot(
    const char* ltoir_output_path,
    const char* symbol_name,
    int num_include_dirs,
    const char** include_dirs,
    const char* mathdx_include_dir,
    int arch,
    int M,
    int N,
    int K,
    int precision_A,
    int precision_B,
    int precision_C,
    int type,
    int arrangement_A,
    int arrangement_B,
    int arrangement_C,
    int num_threads,
    int lda,
    int ldb,
    int ldc,
    int alignment_A,
    int alignment_B,
    int alignment_C,
    int enable_static_block_dim,
    int suppress_errors
)
{

    CHECK_ANY(ltoir_output_path != nullptr);
    CHECK_ANY(symbol_name != nullptr);
    // Includes currently unused
    CHECK_ANY(include_dirs == nullptr);
    CHECK_ANY(mathdx_include_dir == nullptr);
    CHECK_ANY(num_include_dirs == 0);

    bool res = true;
    cublasdxDescriptor h;
    CHECK_CUBLASDX(cublasdxCreateDescriptor(&h));

    CHECK_CUBLASDX(cublasdxSetOperatorInt64(
        h, cublasdxOperatorType::CUBLASDX_OPERATOR_FUNCTION, cublasdxFunction::CUBLASDX_FUNCTION_MM
    ));
    CHECK_CUBLASDX(cublasdxSetOperatorInt64(
        h, cublasdxOperatorType::CUBLASDX_OPERATOR_EXECUTION, commondxExecution::COMMONDX_EXECUTION_BLOCK
    ));
    CHECK_CUBLASDX(
        cublasdxSetOperatorInt64(h, cublasdxOperatorType::CUBLASDX_OPERATOR_API, cublasdxApi::CUBLASDX_API_SMEM)
    );
    std::array<long long int, 3> precisions = { precision_A, precision_B, precision_C };
    CHECK_CUBLASDX(
        cublasdxSetOperatorInt64s(h, cublasdxOperatorType::CUBLASDX_OPERATOR_PRECISION, 3, precisions.data())
    );
    CHECK_CUBLASDX(cublasdxSetOperatorInt64(h, cublasdxOperatorType::CUBLASDX_OPERATOR_SM, (long long)(arch * 10)));
    CHECK_CUBLASDX(cublasdxSetOperatorInt64(h, cublasdxOperatorType::CUBLASDX_OPERATOR_TYPE, (cublasdxType)type));
    std::array<long long int, 3> block_dim = { num_threads, 1, 1 };
    CHECK_CUBLASDX(cublasdxSetOperatorInt64s(
        h, cublasdxOperatorType::CUBLASDX_OPERATOR_BLOCK_DIM, block_dim.size(), block_dim.data()
    ));
    std::array<long long int, 3> size = { M, N, K };
    CHECK_CUBLASDX(
        cublasdxSetOperatorInt64s(h, cublasdxOperatorType::CUBLASDX_OPERATOR_SIZE, size.size(), size.data())
    );
    std::array<long long int, 3> arrangement = { arrangement_A, arrangement_B, arrangement_C };
    CHECK_CUBLASDX(cublasdxSetOperatorInt64s(
        h, cublasdxOperatorType::CUBLASDX_OPERATOR_ARRANGEMENT, arrangement.size(), arrangement.data()
    ));

    // non-positive values leave the leading dimensions at their dense defaults
    if (lda > 0 && ldb > 0 && ldc > 0) {
        std::array<long long int, 3> ld = { lda, ldb, ldc };
        CHECK_CUBLASDX(cublasdxSetOperatorInt64s(
            h, cublasdxOperatorType::CUBLASDX_OPERATOR_LEADING_DIMENSION, ld.size(), ld.data()
        ));
    }

    // any non-positive value leaves cuBLASDx at its default (each value type's natural alignment)
    if (alignment_A > 0 && alignment_B > 0 && alignment_C > 0) {
        std::array<long long int, 3> align = { alignment_A, alignment_B, alignment_C };
        CHECK_CUBLASDX(
            cublasdxSetOperatorInt64s(h, cublasdxOperatorType::CUBLASDX_OPERATOR_ALIGNMENT, align.size(), align.data())
        );
    }

    if (enable_static_block_dim) {
        CHECK_CUBLASDX(cublasdxSetOperatorInt64(h, cublasdxOperatorType::CUBLASDX_OPERATOR_STATIC_BLOCK_DIM, 1));
    }

    CHECK_CUBLASDX(cublasdxSetOptionStr(h, commondxOption::COMMONDX_OPTION_SYMBOL_NAME, symbol_name));

    // generating the LTO is where cuBLASDx compiles the GEMM; a rejected configuration is
    // expected when the caller probes an alignment it can fall back from, so do not report it then
    size_t lto_size = 0;
    commondxStatusType lto_status = cublasdxGetLTOIRSize(h, &lto_size);
    if (lto_status != commondxStatusType::COMMONDX_SUCCESS) {
        if (!suppress_errors) {
            check_cublasdx(lto_status);
        }
        cublasdxDestroyDescriptor(h);
        return false;
    }

    std::vector<char> lto(lto_size);
    CHECK_CUBLASDX(cublasdxGetLTOIR(h, lto.size(), lto.data()));

    if (!write_file(lto.data(), lto.size(), ltoir_output_path, "wb")) {
        res = false;
    }

    CHECK_CUBLASDX(cublasdxDestroyDescriptor(h));

    return res;
}

bool wp_cuda_compile_solver(
    const char* fatbin_output_path,
    const char* ltoir_output_path,
    const char* symbol_name,
    int num_include_dirs,
    const char** include_dirs,
    const char* mathdx_include_dir,
    int arch,
    int M,
    int N,
    int K,
    int function,
    int side,
    int diag,
    int precision,
    int arrangement_A,
    int arrangement_B,
    int fill_mode,
    int num_threads
)
{

    CHECK_ANY(ltoir_output_path != nullptr);
    CHECK_ANY(symbol_name != nullptr);
    CHECK_ANY(mathdx_include_dir == nullptr);
    CHECK_ANY(num_include_dirs == 0);
    CHECK_ANY(include_dirs == nullptr);

    bool res = true;

    cusolverdxDescriptor h { 0 };
    CHECK_CUSOLVER(cusolverdxCreateDescriptor(&h));
    std::array<long long int, 3> size = { M, N, K };
    CHECK_CUSOLVER(
        cusolverdxSetOperatorInt64s(h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_SIZE, size.size(), size.data())
    );
    std::array<long long int, 3> block_dim = { num_threads, 1, 1 };
    CHECK_CUSOLVER(cusolverdxSetOperatorInt64s(
        h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_BLOCK_DIM, block_dim.size(), block_dim.data()
    ));
    CHECK_CUSOLVER(cusolverdxSetOperatorInt64(
        h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_TYPE, cusolverdxType::CUSOLVERDX_TYPE_REAL
    ));
    CHECK_CUSOLVER(cusolverdxSetOperatorInt64(
        h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_API, cusolverdxApi::CUSOLVERDX_API_SMEM
    ));
    CHECK_CUSOLVER(cusolverdxSetOperatorInt64(
        h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_FUNCTION, (cusolverdxFunction)function
    ));
    if (side >= 0) {
        CHECK_CUSOLVER(
            cusolverdxSetOperatorInt64(h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_SIDE, (cusolverdxSide)side)
        );
    }
    if (diag >= 0) {
        CHECK_CUSOLVER(
            cusolverdxSetOperatorInt64(h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_DIAG, (cusolverdxDiag)diag)
        );
    }
    CHECK_CUSOLVER(cusolverdxSetOperatorInt64(
        h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_EXECUTION, commondxExecution::COMMONDX_EXECUTION_BLOCK
    ));
    CHECK_CUSOLVER(cusolverdxSetOperatorInt64(
        h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_PRECISION, (commondxPrecision)precision
    ));
    std::array<long long int, 2> arrangement = { arrangement_A, arrangement_B };
    CHECK_CUSOLVER(cusolverdxSetOperatorInt64s(
        h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_ARRANGEMENT, arrangement.size(), arrangement.data()
    ));
    if (fill_mode >= 0) {
        CHECK_CUSOLVER(cusolverdxSetOperatorInt64(
            h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_FILL_MODE, (cusolverdxFillMode)fill_mode
        ));
    }
    CHECK_CUSOLVER(
        cusolverdxSetOperatorInt64(h, cusolverdxOperatorType::CUSOLVERDX_OPERATOR_SM, (long long)(arch * 10))
    );

    CHECK_CUSOLVER(cusolverdxSetOptionStr(h, commondxOption::COMMONDX_OPTION_SYMBOL_NAME, symbol_name));

    size_t lto_size = 0;
    CHECK_CUSOLVER(cusolverdxGetLTOIRSize(h, &lto_size));

    std::vector<char> lto(lto_size);
    CHECK_CUSOLVER(cusolverdxGetLTOIR(h, lto.size(), lto.data()));

    // This fatbin is universal, ie it is the same for any instantiations of a cusolver device function
    size_t fatbin_size = 0;
    CHECK_CUSOLVER(cusolverdxGetUniversalFATBINSize(h, &fatbin_size));

    std::vector<char> fatbin(fatbin_size);
    CHECK_CUSOLVER(cusolverdxGetUniversalFATBIN(h, fatbin.size(), fatbin.data()));

    if (!write_file(lto.data(), lto.size(), ltoir_output_path, "wb")) {
        res = false;
    }

    if (!write_file(fatbin.data(), fatbin.size(), fatbin_output_path, "wb")) {
        res = false;
    }

    CHECK_CUSOLVER(cusolverdxDestroyDescriptor(h));

    return res;
}

#endif

#if !defined(__HIP_PLATFORM_AMD__)
static const char* apic_nvptx_error_string(nvPTXCompileResult result)
{
    switch (result) {
    case NVPTXCOMPILE_SUCCESS:
        return "success";
    case NVPTXCOMPILE_ERROR_INVALID_COMPILER_HANDLE:
        return "invalid compiler handle";
    case NVPTXCOMPILE_ERROR_INVALID_INPUT:
        return "invalid input";
    case NVPTXCOMPILE_ERROR_COMPILATION_FAILURE:
        return "compilation failure";
    case NVPTXCOMPILE_ERROR_INTERNAL:
        return "internal error";
    case NVPTXCOMPILE_ERROR_OUT_OF_MEMORY:
        return "out of memory";
    case NVPTXCOMPILE_ERROR_COMPILER_INVOCATION_INCOMPLETE:
        return "incomplete compiler invocation";
    case NVPTXCOMPILE_ERROR_UNSUPPORTED_PTX_VERSION:
        return "unsupported PTX version";
    default:
        return "unknown error";
    }
}
#endif  // !defined(__HIP_PLATFORM_AMD__)

static std::string apic_cuda_error_string(CUresult result)
{
    const char* name = nullptr;
    const char* description = nullptr;
    cuGetErrorName_f(result, &name);
    cuGetErrorString_f(result, &description);
    std::string message = name ? name : "CUDA_ERROR_UNKNOWN";
    if (description) {
        message += ": ";
        message += description;
    }
    return message;
}

// Load PTX or CUBIN bytes without printing. APIC uses this primitive to try
// packaged and cached candidates before reporting one combined diagnostic.
#if defined(__HIP_PLATFORM_AMD__)
// apic_internal.h declares APICModule::cuda_module as void* when __CUDACC__ is not defined, which is the case
// under hipcc; the loader takes that type so the call sites compile unchanged.
typedef void* APICCudaModuleHandle;
#else
typedef CUmodule APICCudaModuleHandle;
#endif

static bool apic_cuda_load_module_data(
    void* context,
    const uint8_t* data,
    size_t size,
    bool load_ptx,
    APICCudaModuleHandle* module,
    std::string& diagnostic
)
{
    if (!data || size == 0 || !module) {
        diagnostic = "module data is empty";
        return false;
    }

    ContextGuard guard(context);
    *module = nullptr;

#if defined(__HIP_PLATFORM_AMD__)
    // HIP loads code objects only; a PTX module recorded on a CUDA host cannot be loaded here.
    if (load_ptx) {
        diagnostic = "PTX modules cannot be loaded on HIP";
        return false;
    }
    CUresult result = cuModuleLoadDataEx_f(reinterpret_cast<CUmodule*>(module), data, 0, nullptr, nullptr);
    if (result != CUDA_SUCCESS) {
        diagnostic = apic_cuda_error_string(result);
        return false;
    }
    return true;
#else
    std::vector<uint8_t> terminated_input;
    const void* input = data;
    size_t input_size = size;
    if (load_ptx && data[size - 1] != 0) {
        terminated_input.assign(data, data + size);
        terminated_input.push_back(0);
        input = terminated_input.data();
        input_size = terminated_input.size();
    }

    if (load_ptx) {
        int driver_cuda_version = 0;
        CUresult driver_version_result = cuDriverGetVersion_f(&driver_cuda_version);
        if (driver_version_result == CUDA_SUCCESS && driver_cuda_version >= CUDA_VERSION) {
            CUjit_option options[2];
            void* option_values[2];
            char error_log[8192] = "";
            options[0] = CU_JIT_ERROR_LOG_BUFFER;
            option_values[0] = error_log;
            options[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
            option_values[1] = reinterpret_cast<void*>(sizeof(error_log));
            CUresult result = cuModuleLoadDataEx_f(module, input, 2, options, option_values);
            if (result != CUDA_SUCCESS) {
                diagnostic = apic_cuda_error_string(result);
                if (error_log[0]) {
                    diagnostic += "\n";
                    diagnostic += error_log;
                }
                return false;
            }
            return true;
        }

        ContextInfo* context_info = get_context_info(static_cast<CUcontext>(context));
        if (!context_info || !context_info->device_info) {
            diagnostic = "could not determine the CUDA device architecture";
            return false;
        }

        char arch_option[64];
        snprintf(arch_option, sizeof(arch_option), "--gpu-name=sm_%d", context_info->device_info->arch);
        const char* compiler_options[] = { arch_option };
        nvPTXCompilerHandle compiler = nullptr;
        nvPTXCompileResult result = nvPTXCompilerCreate(&compiler, input_size, reinterpret_cast<const char*>(input));
        if (result == NVPTXCOMPILE_SUCCESS) {
            result = nvPTXCompilerCompile(compiler, 1, compiler_options);
        }
        if (result != NVPTXCOMPILE_SUCCESS) {
            diagnostic = std::string("nvPTXCompiler: ") + apic_nvptx_error_string(result);
            if (compiler) {
                size_t log_size = 0;
                if (nvPTXCompilerGetErrorLogSize(compiler, &log_size) == NVPTXCOMPILE_SUCCESS && log_size > 1) {
                    std::vector<char> log(log_size);
                    if (nvPTXCompilerGetErrorLog(compiler, log.data()) == NVPTXCOMPILE_SUCCESS) {
                        diagnostic += "\n";
                        diagnostic += log.data();
                    }
                }
                nvPTXCompilerDestroy(&compiler);
            }
            return false;
        }

        size_t cubin_size = 0;
        result = nvPTXCompilerGetCompiledProgramSize(compiler, &cubin_size);
        std::vector<uint8_t> cubin(cubin_size);
        if (result == NVPTXCOMPILE_SUCCESS) {
            result = nvPTXCompilerGetCompiledProgram(compiler, reinterpret_cast<char*>(cubin.data()));
        }
        nvPTXCompilerDestroy(&compiler);
        if (result != NVPTXCOMPILE_SUCCESS) {
            diagnostic = std::string("nvPTXCompiler output: ") + apic_nvptx_error_string(result);
            return false;
        }

        CUresult load_result = cuModuleLoadDataEx_f(module, cubin.data(), 0, nullptr, nullptr);
        if (load_result != CUDA_SUCCESS) {
            diagnostic = apic_cuda_error_string(load_result);
            return false;
        }
        return true;
    }

    CUresult result = cuModuleLoadDataEx_f(module, input, 0, nullptr, nullptr);
    if (result != CUDA_SUCCESS) {
        diagnostic = apic_cuda_error_string(result);
        return false;
    }
    return true;
#endif  // defined(__HIP_PLATFORM_AMD__)
}

// Compile generated Warp CUDA source to memory with the semantic options
// captured in the .wrp. External includes, link inputs, PCH, and tracing are
// intentionally excluded from the portable fallback contract.
static bool apic_cuda_compile_program_to_memory(
    const std::string& cuda_source,
    const char* program_name,
    int arch,
    const char* arch_suffix,
    const char* include_dir,
    bool use_ptx,
    const APICCudaCompileRecipe& recipe,
    std::vector<uint8_t>& output,
    std::string& diagnostic
)
{
    if (!include_dir || !include_dir[0]) {
        diagnostic = "the Warp native include directory was not provided";
        return false;
    }
    if (strlen(include_dir) > 4096) {
        diagnostic = "the Warp native include path is too long";
        return false;
    }

#if defined(__HIP_PLATFORM_AMD__)
    // HIP has no PTX and no sm_ numbering: compile a code object for the current device's gfx target with
    // the options every HIP module compile uses.
    (void)arch;
    (void)arch_suffix;
    (void)use_ptx;
    ContextInfo* context_info = get_context_info(get_current_context());
    if (!context_info || !context_info->device_info || !context_info->device_info->arch_str[0]) {
        diagnostic = "could not determine the HIP device architecture";
        return false;
    }
    std::vector<std::string> stored_options;
    stored_options.push_back(std::string("--gpu-architecture=") + context_info->device_info->arch_str);
    stored_options.push_back(std::string("-I") + include_dir);
    append_hiprtc_system_include_options(stored_options);
    append_hiprtc_compile_options(
        stored_options, recipe.debug, recipe.optimization_level, recipe.verify_fp, recipe.fast_math, recipe.fuse_fp,
        recipe.lineinfo
    );
    std::vector<const char*> options;
    for (const std::string& option : stored_options)
        options.push_back(option.c_str());
#else
    std::string arch_option = std::string("--gpu-architecture=") + (use_ptx ? "compute_" : "sm_") + std::to_string(arch)
        + (arch_suffix ? arch_suffix : "");
    std::string include_option = std::string("--include-path=") + include_dir;
    std::vector<std::string> stored_options = { arch_option, include_option };
    std::vector<const char*> options;
    options.push_back(stored_options[0].c_str());
    options.push_back(stored_options[1].c_str());
    append_common_nvrtc_compile_options(
        options, use_ptx, arch, recipe.debug, recipe.optimization_level, recipe.verify_fp, recipe.fast_math,
        recipe.fuse_fp, recipe.lineinfo
    );
#endif  // defined(__HIP_PLATFORM_AMD__)

    nvrtcProgram program = nullptr;
    nvrtcResult result = nvrtcCreateProgram(
        &program, cuda_source.c_str(), program_name ? program_name : "apic_module.cu", 0, nullptr, nullptr
    );
    if (result == NVRTC_SUCCESS) {
        result = nvrtcCompileProgram(program, static_cast<int>(options.size()), options.data());
    }
    if (result != NVRTC_SUCCESS) {
        diagnostic = std::string("NVRTC: ") + nvrtcGetErrorString(result);
        if (program) {
            size_t log_size = 0;
            if (nvrtcGetProgramLogSize(program, &log_size) == NVRTC_SUCCESS && log_size > 1) {
                std::vector<char> log(log_size);
                if (nvrtcGetProgramLog(program, log.data()) == NVRTC_SUCCESS) {
                    diagnostic += "\n";
                    diagnostic += log.data();
                }
            }
            nvrtcDestroyProgram(&program);
        }
        return false;
    }

    size_t output_size = 0;
#if defined(__HIP_PLATFORM_AMD__)
    // the code object (nvrtcGetPTX maps to hiprtcGetCode)
    result = nvrtcGetPTXSize(program, &output_size);
    if (result == NVRTC_SUCCESS) {
        output.resize(output_size);
        result = nvrtcGetPTX(program, reinterpret_cast<char*>(output.data()));
    }
#else
    result = use_ptx ? nvrtcGetPTXSize(program, &output_size) : nvrtcGetCUBINSize(program, &output_size);
    if (result == NVRTC_SUCCESS) {
        output.resize(output_size);
        result = use_ptx ? nvrtcGetPTX(program, reinterpret_cast<char*>(output.data()))
                         : nvrtcGetCUBIN(program, reinterpret_cast<char*>(output.data()));
    }
#endif  // defined(__HIP_PLATFORM_AMD__)
    nvrtcDestroyProgram(&program);
    if (result != NVRTC_SUCCESS) {
        output.clear();
        diagnostic = std::string("NVRTC output: ") + nvrtcGetErrorString(result);
        return false;
    }
    if (use_ptx) {
        // The output is published to the guest cache as a .ptx file.
        output.resize(ptx_size_without_nul(reinterpret_cast<const char*>(output.data()), output.size()));
    }
    return true;
}

// Whether a module binary's path or recorded filename names a PTX module. The
// file extension decides, matching how Warp names its compiled modules.
static bool cuda_module_path_is_ptx(const char* path)
{
    const char* ext = strrchr(path, '.');
    return ext && strcmp(ext + 1, "ptx") == 0;
}

// Load a CUDA module from an in-memory image. A PTX image must end with a NUL
// byte, which `size` includes. The driver copies the image, so it only needs
// to stay valid for the call.
static void* cuda_load_module_image(void* context, const char* image, size_t size, bool is_ptx)
{
    ContextGuard guard(context);

    int driver_cuda_version = 0;
    CUmodule module = NULL;

    if (is_ptx) {
#if defined(__HIP_PLATFORM_AMD__)
        if (!check_cu(cuModuleLoadDataEx_f(&module, image, 0, NULL, NULL))) {
            fprintf(stderr, "Warp error: Failed to load HIP code object. PTX is not supported on HIP; use HSACO.\n");
            return NULL;
        }
#else
        if (check_cu(cuDriverGetVersion_f(&driver_cuda_version)) && driver_cuda_version >= CUDA_VERSION) {
            // let the driver compile the PTX

            CUjit_option options[2];
            void* option_vals[2];
            char error_log[8192] = "";
            unsigned int log_size = 8192;
            // Set up loader options
            // Pass a buffer for error message
            options[0] = CU_JIT_ERROR_LOG_BUFFER;
            option_vals[0] = (void*)error_log;
            // Pass the size of the error buffer
            options[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
            option_vals[1] = (void*)(size_t)log_size;

            if (!check_cu(cuModuleLoadDataEx_f(&module, image, 2, options, option_vals))) {
                fprintf(stderr, "Warp error: Loading PTX module failed\n");
                // print error log if not empty
                if (*error_log)
                    fprintf(stderr, "PTX loader error:\n%s\n", error_log);
                return NULL;
            }
        } else {
            // manually compile the PTX and load as CUBIN

            ContextInfo* context_info = get_context_info(static_cast<CUcontext>(context));
            if (!context_info || !context_info->device_info) {
                fprintf(stderr, "Warp error: Failed to determine target architecture\n");
                return NULL;
            }

            int arch = context_info->device_info->arch;

            char arch_opt[128];
            sprintf(arch_opt, "--gpu-name=sm_%d", arch);

            const char* compiler_options[] = { arch_opt };

            nvPTXCompilerHandle compiler = NULL;
            if (!check_nvptx(nvPTXCompilerCreate(&compiler, size, image)))
                return NULL;

            if (!check_nvptx(nvPTXCompilerCompile(
                    compiler, sizeof(compiler_options) / sizeof(*compiler_options), compiler_options
                )))
                return NULL;

            size_t cubin_size = 0;
            if (!check_nvptx(nvPTXCompilerGetCompiledProgramSize(compiler, &cubin_size)))
                return NULL;

            std::vector<char> cubin(cubin_size);
            if (!check_nvptx(nvPTXCompilerGetCompiledProgram(compiler, cubin.data())))
                return NULL;

            check_nvptx(nvPTXCompilerDestroy(&compiler));

            if (!check_cu(cuModuleLoadDataEx_f(&module, cubin.data(), 0, NULL, NULL))) {
                fprintf(stderr, "Warp CUDA error: Loading module failed\n");
                return NULL;
            }
        }
#endif
    } else {
        // load CUBIN
        if (!check_cu(cuModuleLoadDataEx_f(&module, image, 0, NULL, NULL))) {
            fprintf(stderr, "Warp CUDA error: Loading module failed\n");
            return NULL;
        }
    }

    return module;
}

void* wp_cuda_load_module(void* context, const char* path)
{
    std::vector<char> input;

    FILE* file = fopen(path, "rb");
    if (file) {
        fseek(file, 0, SEEK_END);
        size_t length = ftell(file);
        fseek(file, 0, SEEK_SET);

        input.resize(length + 1);
        if (fread(input.data(), 1, length, file) != length) {
            fprintf(stderr, "Warp error: Failed to read input file '%s'\n", path);
            fclose(file);
            return NULL;
        }
        fclose(file);

        input[length] = '\0';
    } else {
        fprintf(stderr, "Warp error: Failed to open input file '%s'\n", path);
        return NULL;
    }

    return cuda_load_module_image(context, input.data(), input.size(), cuda_module_path_is_ptx(path));
}

void wp_cuda_unload_module(void* context, void* module)
{
    release_or_defer(ReleaseKind::Module, context, (uint64_t)module);
}


int wp_cuda_get_max_shared_memory(void* context)
{
    ContextInfo* info = get_context_info(context);
    if (!info)
        return -1;

    int max_smem_bytes = info->device_info->max_smem_bytes;
    return max_smem_bytes;
}

bool wp_cuda_configure_kernel_shared_memory(void* kernel, int size)
{
    int requested_smem_bytes = size;

#if defined(__HIP_PLATFORM_AMD__)
    // hipFuncSetAttribute is a runtime-API entry point that expects a host
    // function symbol; handed a hipFunction_t it applies and validates
    // nothing and reports success, so an oversized request would sail
    // through here and fault at launch. Dynamic shared memory needs no
    // attribute on HIP (it is passed at launch), so validating the budget is
    // all this function must do: reject requests the device cannot satisfy,
    // matching the driver rejection CUDA produces.
    int static_smem_bytes = 0;
    if (!hip_call_ok(
            hipFuncGetAttribute(&static_smem_bytes, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, (hipFunction_t)kernel)
        ))
        return false;

    int device = -1;
    if (!hip_call_ok(hipGetDevice(&device)))
        return false;

    // Same attribute the device's max_shared_memory_per_block is populated
    // from, so this check and the Python-side shortfall clause agree.
    int max_smem_bytes = 0;
    if (!hip_call_ok(hipDeviceGetAttribute(&max_smem_bytes, hipDeviceAttributeSharedMemPerBlockOptin, device)))
        return false;

    return requested_smem_bytes <= max_smem_bytes - static_smem_bytes;
#else
    // configure shared memory
    CUresult res = cuFuncSetAttribute_f(
        (CUfunction)kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, requested_smem_bytes
    );
    if (res != CUDA_SUCCESS)
        return false;

    return true;
#endif  // defined(__HIP_PLATFORM_AMD__)
}

static int get_cuda_kernel_attribute(void* context, void* kernel, int attribute)
{
    if (!kernel)
        return -1;

    ContextGuard guard(context);

#if defined(__HIP_PLATFORM_AMD__)
    // Call hipFuncGetAttribute directly rather than through cuFuncGetAttribute_f:
    // the wrapper is compiled in a plain C++ translation unit where
    // CUfunction_attribute resolves to a different type than it does in this HIP
    // translation unit, so a call from here compiles but does not link.
    int value = 0;
    if (!hip_call_ok(hipFuncGetAttribute(&value, (hipFunction_attribute)attribute, (hipFunction_t)kernel)))
        return -1;
#else
    int value = 0;
    if (!check_cu(cuFuncGetAttribute_f(&value, (CUfunction_attribute)attribute, (CUfunction)kernel)))
        return -1;
#endif  // defined(__HIP_PLATFORM_AMD__)

    return value;
}

int wp_cuda_get_kernel_static_shared_memory(void* context, void* kernel)
{
    return get_cuda_kernel_attribute(context, kernel, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES);
}

bool wp_cuda_get_kernel_properties(void* context, void* kernel, int* properties, int property_count)
{
    constexpr int kernel_property_count = 2;
    if (!kernel || !properties || property_count != kernel_property_count)
        return false;

    ContextGuard guard(context);
    int queried_properties[kernel_property_count] = {};

    queried_properties[0] = get_cuda_kernel_attribute(context, kernel, CU_FUNC_ATTRIBUTE_NUM_REGS);
    queried_properties[1] = get_cuda_kernel_attribute(context, kernel, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES);
    if (queried_properties[0] < 0 || queried_properties[1] < 0)
        return false;

    properties[0] = queried_properties[0];
    properties[1] = queried_properties[1];
    return true;
}

bool wp_cuda_set_kernel_cluster_attrs(void* kernel, int cx, int cy, int cz)
{
    if (!kernel)
        return false;

    int total = cx * cy * cz;
    if (total <= 1)
        return true;  // (1,1,1) and other unit shapes are pure no-ops.

    if (total > 8) {
        // CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED == 14
        // (defined in CUDA 12.0 headers; declared as a constant here to
        // decouple from any future header reorg).
        const CUfunction_attribute non_portable_attr = (CUfunction_attribute)14;
        CUresult res = cuFuncSetAttribute_f((CUfunction)kernel, non_portable_attr, 1);
        if (res != CUDA_SUCCESS)
            return false;
    }

    return true;
}

int wp_cuda_get_max_cluster_dim(void* context, void* kernel, int block_dim, int dynamic_smem_bytes)
{
    if (!kernel || !context)
        return 1;

#if defined(__HIP_PLATFORM_AMD__)
    // gfx1151 (and RDNA generally) has no thread-block clusters.
    (void)block_dim;
    (void)dynamic_smem_bytes;
    return 1;
#else

    ContextGuard guard(context);

    // Opt into non-portable cluster sizes so probes above 8 are valid on
    // hardware that supports them. The attribute is a no-op on cluster sizes
    // <= 8. CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED == 14.
    //
    // This is a query helper, so save and restore the attribute to avoid
    // permanently opting the caller's kernel into non-portable cluster sizes
    // as a side effect of probing. If the attribute can't be read back,
    // prior_non_portable stays 0 (disabled), which is the value we restore.
    const CUfunction_attribute non_portable_attr = (CUfunction_attribute)14;
    int prior_non_portable = 0;
    cuFuncGetAttribute_f(&prior_non_portable, non_portable_attr, (CUfunction)kernel);
    cuFuncSetAttribute_f((CUfunction)kernel, non_portable_attr, 1);

    // Descending probe via cuOccupancyMaxActiveClusters: return the largest
    // cluster_dim the driver reports as launchable. For plain kernels this
    // reveals the device's true cluster limit (8 on integrated Hopper+ SoCs
    // like Thor sm_110, formerly sm_101, and DGX Spark sm_121, up to 16 on
    // discrete Hopper/Blackwell GPUs). For kernels with __cluster_dims__
    // baked in, the driver only accepts the declared size, so we get the
    // declared value back (or 1 if the device can't support it).
    CUlaunchAttribute cluster_attr = {};
    cluster_attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    cluster_attr.value.clusterDim.y = 1;
    cluster_attr.value.clusterDim.z = 1;

    CUlaunchConfig config = {};
    config.gridDimY = 1;
    config.gridDimZ = 1;
    config.blockDimX = (unsigned int)block_dim;
    config.blockDimY = 1;
    config.blockDimZ = 1;
    config.sharedMemBytes = (unsigned int)dynamic_smem_bytes;
    config.hStream = 0;
    config.attrs = &cluster_attr;
    config.numAttrs = 1;

    int max_cluster_dim = 1;
    for (int cd = 16; cd >= 2; --cd) {
        cluster_attr.value.clusterDim.x = (unsigned int)cd;
        config.gridDimX = (unsigned int)cd;
        int num_clusters = 0;
        CUresult res = cuOccupancyMaxActiveClusters_f(&num_clusters, (CUfunction)kernel, &config);
        if (res == CUDA_SUCCESS && num_clusters >= 1) {
            max_cluster_dim = cd;
            break;
        }
    }

    // Restore the prior value (disabled when the read-back above failed) so
    // probing leaves no observable side effect on the caller's kernel.
    cuFuncSetAttribute_f((CUfunction)kernel, non_portable_attr, prior_non_portable);

    return max_cluster_dim;
#endif  // defined(__HIP_PLATFORM_AMD__)
}

void* wp_cuda_get_kernel(void* context, void* module, const char* name)
{
    ContextGuard guard(context);

    CUfunction kernel = NULL;
    if (!check_cu(cuModuleGetFunction_f(&kernel, (CUmodule)module, name))) {
        fprintf(stderr, "Warp CUDA error: Failed to lookup kernel function %s in module\n", name);
        return NULL;
    }

    g_kernel_names[kernel] = name;
    return kernel;
}

size_t wp_cuda_launch_kernel(
    void* context,
    void* kernel,
    size_t dim,
    int max_blocks,
    int block_dim,
    int grid_stride,
    int cluster_dim,
    int shared_memory_bytes,
    void** args,
    void* stream,
    const APICLaunchInfo* apic_info
)
{
    ContextGuard guard(context);

    if (block_dim <= 0) {
#if defined(_DEBUG)
        fprintf(stderr, "Warp warning: Launch got block_dim %d. Setting to 256.\n", block_dim);
#endif
        block_dim = 256;
    }

    if (cluster_dim <= 0) {
        cluster_dim = 1;
    }
    if (cluster_dim > 1) {
        ContextInfo* context_info = get_context_info(static_cast<CUcontext>(context));
        if (!context_info || !context_info->device_info || context_info->device_info->arch < 90) {
            cluster_dim = 1;
        }
    }

    unsigned int grid_x, grid_y = 1, grid_z = 1;

    if (grid_stride) {
        // Grid-stride loop kernel: a 1D grid suffices because the loop covers every work item.
        // max_blocks (when set) caps the block count; otherwise use the CUDA gridDim.x max (2**31-1).
        // A clustered kernel needs gridDim.x to be a multiple of cluster_dim: an untruncated grid must
        // already be aligned (pad dim), while a grid truncated by max_blocks rounds down to a whole
        // number of clusters (the loop still covers every work item).
        int natural_grid_dim = (dim + block_dim - 1) / block_dim;
        int grid_dim = natural_grid_dim;
#if defined(__HIP_PLATFORM_AMD__)
        // HSA sizes a dispatch grid in work items, not blocks, and caps each
        // dimension at 2**32-1. CUDA's gridDim.x limit of 2**31-1 counts blocks,
        // so using it here asks for a grid hundreds of times larger than the
        // hardware accepts and the launch fails with an invalid argument. The
        // grid-stride loop covers every work item whatever the grid size, so
        // capping lower costs nothing.
        const int device_cap = (int)(0xFFFFFFFFull / (unsigned int)block_dim);
        int cap = (max_blocks > 0 && max_blocks < device_cap) ? max_blocks : device_cap;
#else
        int cap = (max_blocks > 0) ? max_blocks : 2147483647;
#endif
        if (grid_dim < 0)
            grid_dim = cap;
        else if (grid_dim > cap)
            grid_dim = cap;
        if (cluster_dim > 1 && grid_dim > 0) {
            if (grid_dim == natural_grid_dim) {
                if (grid_dim % cluster_dim != 0) {
                    wp::set_error_string(
                        "Warp CUDA error: clustered kernel launch requires the block count to be a multiple of "
                        "cluster_dim (got %d blocks, cluster_dim=%d); pad dim to a whole number of clusters",
                        grid_dim, cluster_dim
                    );
                    return CUDA_ERROR_INVALID_VALUE;
                }
            } else {
                grid_dim = (grid_dim / cluster_dim) * cluster_dim;
                if (grid_dim == 0) {
                    wp::set_error_string(
                        "Warp CUDA error: clustered kernel launch requires max_blocks to be 0 or at least cluster_dim "
                        "(got max_blocks=%d, cluster_dim=%d)",
                        max_blocks, cluster_dim
                    );
                    return CUDA_ERROR_INVALID_VALUE;
                }
            }
        }
        grid_x = (unsigned int)(grid_dim <= 0 ? 1 : grid_dim);
    } else {
        // Lean 3D kernel (no loop): spread blocks across a 3D grid so the launch can exceed the
        // gridDim.x limit. Cap grid.x so gridDim.x*blockDim.x stays within uint32 (matching the
        // lean kernel template's index math on the IMAD.WIDE.U32 fast path), then spill the
        // remaining blocks into grid.y and grid.z (each capped at 65535).
        //
        // Clusters group cluster_dim blocks along x, but a lean block early-returns (before any
        // cluster barrier) when _idx >= dim.size. To keep every cluster all-run or all-return, require
        // the block count to be a whole number of clusters (pad dim) and keep grid.x a multiple of
        // cluster_dim, so the run/early-return boundary lands on a cluster boundary.
        size_t total_blocks = (dim + block_dim - 1) / block_dim;
        if (cluster_dim > 1 && (total_blocks % (size_t)cluster_dim) != 0) {
            wp::set_error_string(
                "Warp CUDA error: clustered kernel launch requires the block count to be a multiple of "
                "cluster_dim (got %zu blocks, cluster_dim=%d); pad dim to a whole number of clusters",
                total_blocks, cluster_dim
            );
            return CUDA_ERROR_INVALID_VALUE;
        }
        unsigned int max_grid_x = (1u << 24) / (unsigned int)block_dim;
        if (cluster_dim > 1) {
            max_grid_x = (max_grid_x / (unsigned int)cluster_dim) * (unsigned int)cluster_dim;
            if (max_grid_x == 0)
                max_grid_x = (unsigned int)cluster_dim;
        }
        unsigned int gx = (unsigned int)(total_blocks < (size_t)max_grid_x ? total_blocks : (size_t)max_grid_x);
        if (gx == 0)
            gx = 1;
        size_t remaining = (total_blocks + gx - 1) / gx;
        unsigned int gy = (unsigned int)(remaining < 65535u ? remaining : 65535u);
        if (gy == 0)
            gy = 1;
        unsigned int gz = (unsigned int)((remaining + gy - 1) / gy);
        if (gz == 0)
            gz = 1;
        if (gz > 65535u)
            gz = 65535u;
        grid_x = gx;
        grid_y = gy;
        grid_z = gz;
    }

    begin_cuda_range(WP_TIMING_KERNEL, stream, context, get_cuda_kernel_name(kernel));

    // Skip the launch for an empty grid (no work): the dummy gridDim.x=1 fallback is not a multiple
    // of cluster_dim, so an empty clustered launch (e.g. a recorded lean launch resized via
    // set_dim(0)) would otherwise be rejected by CUDA.
    CUresult res = CUDA_SUCCESS;
    if (dim > 0) {
#if defined(__HIP_PLATFORM_AMD__)
        // hipModuleLaunchKernel does not reject an over-budget dynamic
        // shared-memory request up front the way cuLaunchKernel does — the
        // kernel launches, faults, and poisons the context. Enforce the
        // budget here so the failure surfaces as the launch error it is on
        // CUDA and the caller can report the shortfall.
        if (shared_memory_bytes > 0 && !wp_cuda_configure_kernel_shared_memory(kernel, shared_memory_bytes))
            res = hipErrorInvalidValue;  // what cuLaunchKernel returns for an over-budget request
        else
#endif
            res = cuLaunchKernel_f(
                (CUfunction)kernel, grid_x, grid_y, grid_z, block_dim, 1, 1, shared_memory_bytes,
                static_cast<CUstream>(stream), args, 0
            );
    }

    check_cu(res);
#if defined(__HIP_PLATFORM_AMD__)
    // A failed launch leaves HIP's per-thread error set, and the next
    // unrelated runtime call returns it (a strided copy was the observed
    // victim). CUDA does not leak the launch error this way; consume it.
    if (res != CUDA_SUCCESS)
        ignore_cuda_error(cudaGetLastError());
#endif  // defined(__HIP_PLATFORM_AMD__)

    end_cuda_range(WP_TIMING_KERNEL, stream);

    // APIC recording: record kernel launch to byte stream if capturing
    if (apic_info) {
        APICState* state = wp_apic_get_cuda_recording_state();
        if (state) {
            // Read shape and size from launch_bounds_t<N> in args[0].
            int ndim = apic_info->kernel_dim;
            if (ndim < 1)
                ndim = 1;
            if (ndim > APIC_LAUNCH_MAX_DIMS)
                ndim = APIC_LAUNCH_MAX_DIMS;

            uint32_t shape[APIC_LAUNCH_MAX_DIMS] = {};
            uint64_t launch_size = dim;
            if (args && args[0]) {
                const uint32_t* bounds_shape = static_cast<const uint32_t*>(args[0]);
                for (int d = 0; d < ndim; d++)
                    shape[d] = bounds_shape[d];

                const size_t size_offset = apic_detail::launch_bounds_size_offset(ndim);
                const uint8_t* bounds_bytes = static_cast<const uint8_t*>(args[0]);
                launch_size = *reinterpret_cast<const size_t*>(bounds_bytes + size_offset);
            } else {
                shape[0] = static_cast<uint32_t>(dim);
            }

            apic_record_kernel_launch(
                state, apic_info->kernel_key, apic_info->module_hash, apic_info->is_forward, shape, ndim, launch_size,
                max_blocks, block_dim, grid_stride, cluster_dim, shared_memory_bytes, apic_info->params,
                apic_info->num_params, apic_info->adj_params, apic_info->relocs, apic_info->num_relocs,
                apic_info->value_data, apic_info->value_data_size
            );
        }
    }

    return res;
}

bool wp_cuda_get_suggested_block_size(
    void* context, void* kernel, int shared_memory_bytes, int* block_size_out, int* min_grid_size_out
)
{
    ContextGuard guard(context);

    int min_grid_size = 0;
    int block_size = 0;

    // Bound the search by the function's own maximum block size, which is what
    // a kernel declared with __launch_bounds__ reports. CUDA's occupancy
    // calculator already consults that attribute, so passing it changes
    // nothing there; HIP's does not, and without it a kernel built with
    // __launch_bounds__(128) is told to use 1024 threads — above the limit it
    // was compiled for.
    int block_size_limit = 0;
    int max_threads_per_block = 0;
#if defined(__HIP_PLATFORM_AMD__)
    // Call hipFuncGetAttribute directly rather than through cuFuncGetAttribute_f:
    // the wrapper is compiled in a plain C++ translation unit where
    // CUfunction_attribute resolves to a different type than it does in this HIP
    // translation unit, so a call from here compiles but does not link. Every
    // other use of that wrapper sits in a CUDA-only branch, which is why this is
    // the first place it bites.
    if (hip_call_ok(
            hipFuncGetAttribute(&max_threads_per_block, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, (hipFunction_t)kernel)
        )
        && max_threads_per_block > 0) {
        block_size_limit = max_threads_per_block;
    }
#else
    if (cuFuncGetAttribute_f(&max_threads_per_block, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, (CUfunction)kernel)
            == CUDA_SUCCESS
        && max_threads_per_block > 0) {
        block_size_limit = max_threads_per_block;
    }
#endif

    CUresult res = cuOccupancyMaxPotentialBlockSize_f(
        &min_grid_size, &block_size, (CUfunction)kernel, NULL, shared_memory_bytes, block_size_limit
    );

    if (!check_cu(res))
        return false;

    *block_size_out = block_size;
    *min_grid_size_out = min_grid_size;
    return true;
}

bool wp_cuda_graphics_map(void* context, void* resource)
{
    ContextGuard guard(context);

    return check_cu(cuGraphicsMapResources_f(1, (CUgraphicsResource*)resource, get_current_stream()));
}

void wp_cuda_graphics_unmap(void* context, void* resource)
{
    ContextGuard guard(context);

    check_cu(cuGraphicsUnmapResources_f(1, (CUgraphicsResource*)resource, get_current_stream()));
}

void wp_cuda_graphics_device_ptr_and_size(void* context, void* resource, uint64_t* ptr, size_t* size)
{
    ContextGuard guard(context);

    CUdeviceptr device_ptr;
    size_t bytes;
    check_cu(cuGraphicsResourceGetMappedPointer_f(&device_ptr, &bytes, *(CUgraphicsResource*)resource));

#if defined(__HIP_PLATFORM_AMD__)
    *ptr = reinterpret_cast<uint64_t>(device_ptr);
#else
    *ptr = device_ptr;
#endif
    *size = bytes;
}

void* wp_cuda_graphics_register_gl_buffer(void* context, uint32_t gl_buffer, unsigned int flags)
{
    ContextGuard guard(context);

    CUgraphicsResource* resource = new CUgraphicsResource;
    bool success = check_cu(cuGraphicsGLRegisterBuffer_f(resource, gl_buffer, flags));
    if (!success) {
        delete resource;
        return NULL;
    }

    return resource;
}

void* wp_cuda_graphics_register_gl_image(void* context, uint32_t image, uint32_t target, unsigned int flags)
{
    ContextGuard guard(context);

    CUgraphicsResource* resource = new CUgraphicsResource;
    bool success = check_cu(cuGraphicsGLRegisterImage_f(resource, image, target, flags));
    if (!success) {
        delete resource;
        return NULL;
    }

    return resource;
}

uint64_t wp_cuda_graphics_sub_resource_get_mapped_array(
    void* context, void* resource, unsigned int array_index, unsigned int mip_level
)
{
    ContextGuard guard(context);

    CUarray cuda_array = NULL;
    check_cu(
        cuGraphicsSubResourceGetMappedArray_f(&cuda_array, *(CUgraphicsResource*)resource, array_index, mip_level)
    );
    return reinterpret_cast<uint64_t>(cuda_array);
}


void wp_cuda_graphics_unregister_resource(void* context, void* resource)
{
    ContextGuard guard(context);

    CUgraphicsResource* res = (CUgraphicsResource*)resource;
    check_cu(cuGraphicsUnregisterResource_f(*res));
    delete res;
}

void wp_cuda_timing_begin(int flags) { g_cuda_timing_state = new CudaTimingState(flags, g_cuda_timing_state); }

int wp_cuda_timing_get_result_count()
{
    if (g_cuda_timing_state)
        return int(g_cuda_timing_state->ranges.size());
    return 0;
}

void wp_cuda_timing_end(timing_result_t* results, int size)
{
    if (!g_cuda_timing_state)
        return;

    // number of results to write to the user buffer
    int count = std::min(wp_cuda_timing_get_result_count(), size);

    // compute timings and write results
    for (int i = 0; i < count; i++) {
        const CudaTimingRange& range = g_cuda_timing_state->ranges[i];
        timing_result_t& result = results[i];
        result.context = range.context;
        result.name = range.name;
        result.flag = range.flag;
        check_cuda(cudaEventElapsedTime(&result.elapsed, range.start, range.end));
    }

    // release events
    for (CudaTimingRange& range : g_cuda_timing_state->ranges) {
        check_cu(cuEventDestroy_f(range.start));
        check_cu(cuEventDestroy_f(range.end));
    }

    // restore previous state
    CudaTimingState* parent_state = g_cuda_timing_state->parent;
    delete g_cuda_timing_state;
    g_cuda_timing_state = parent_state;
}

// #include "spline.inl"
// #include "volume.inl"

// APIC (API Capture) implementation
#include "apic.cu"
