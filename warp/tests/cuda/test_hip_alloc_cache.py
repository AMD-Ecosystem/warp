# SPDX-License-Identifier: Apache-2.0

"""Tests for the device allocation cache used on AMD GPUs (see ``warp.config.enable_hip_alloc_cache``)."""

import contextlib
import ctypes
import gc
import os
import subprocess
import sys
import unittest

import numpy as np

import warp as wp
import warp._src.context as warp_context
from warp.tests.unittest_utils import *

MiB = 1 << 20

# hipDeviceAttributeIntegrated and hipStreamCaptureModeGlobal in hip_runtime_api.h
HIP_DEVICE_ATTRIBUTE_INTEGRATED = 16
HIP_STREAM_CAPTURE_MODE_GLOBAL = 0


@wp.kernel
def fill_kernel(a: wp.array(dtype=wp.int32), value: wp.int32):
    i = wp.tid()
    a[i] = value


@wp.kernel
def add_kernel(a: wp.array(dtype=wp.int32), b: wp.array(dtype=wp.int32)):
    i = wp.tid()
    a[i] = a[i] + b[i]


@wp.kernel
def read_peer_kernel(src: wp.array(dtype=wp.float32), dst: wp.array(dtype=wp.float32)):
    i = wp.tid()
    dst[i] = src[i] + 1.0


def hip_runtime():
    """Return a ctypes handle that resolves HIP runtime functions, or ``None``."""
    core = warp_context.runtime.core
    try:
        core.hipStreamBeginCapture  # noqa: B018
        return core
    except AttributeError:
        pass
    if sys.platform == "win32":
        for name in ("amdhip64_7.dll", "amdhip64_6.dll"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                pass
    return None


def is_integrated(device):
    """Whether the GPU shares system memory, where filling device memory starves the host."""
    hip = hip_runtime()
    if hip is None:
        return True
    value = ctypes.c_int(1)
    if hip.hipDeviceGetAttribute(ctypes.byref(value), HIP_DEVICE_ATTRIBUTE_INTEGRATED, device.ordinal) != 0:
        return True
    return value.value != 0


def is_allocated(hip, ptr):
    """Whether ``ptr`` lies in a device allocation this process holds."""
    base = ctypes.c_void_p()
    size = ctypes.c_size_t()
    result = hip.hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr))
    hip.hipGetLastError()  # clear the error a lookup that fails leaves behind
    return result == 0


def oom_skip_reason(device):
    device = wp.get_device(device)
    if is_integrated(device):
        return f"{device} is an integrated GPU: filling its memory would starve host memory"
    if sys.platform == "win32":
        return "Windows display drivers may oversubscribe device memory instead of failing"
    return None


def alloc_bytes(nbytes, device):
    """Allocate an array of about ``nbytes`` bytes (whole MiB)."""
    return wp.empty((nbytes // MiB, MiB), dtype=wp.uint8, device=device)


def settle(device):
    gc.collect()
    wp.synchronize_device(device)


def empty_cache(device):
    """Release every cached block on the device."""
    threshold = wp.get_mempool_release_threshold(device)
    wp.set_mempool_release_threshold(device, 0)
    settle(device)
    wp.set_mempool_release_threshold(device, threshold)


def test_reuse_same_stream(test, device):
    empty_cache(device)
    a = wp.empty(MiB, dtype=wp.int32, device=device)
    ptr = a.ptr
    del a
    b = wp.empty(MiB, dtype=wp.int32, device=device)
    test.assertEqual(b.ptr, ptr)

    # a slightly smaller request reuses the block too
    del b
    c = wp.empty(MiB - 1000, dtype=wp.int32, device=device)
    test.assertEqual(c.ptr, ptr)


def test_no_reuse_across_streams(test, device):
    stream_a = wp.Stream(device)
    stream_b = wp.Stream(device)

    with wp.ScopedStream(stream_a):
        a = wp.zeros(MiB + 4096, dtype=wp.int32)
        wp.launch(fill_kernel, dim=a.size, inputs=[a, 1])
        ptr = a.ptr
        del a

    with wp.ScopedStream(stream_b):
        b = wp.zeros(MiB + 4096, dtype=wp.int32)
        test.assertNotEqual(b.ptr, ptr)
        wp.launch(fill_kernel, dim=b.size, inputs=[b, 2])

    with wp.ScopedStream(stream_a):
        c = wp.empty(MiB + 4096, dtype=wp.int32)
        test.assertEqual(c.ptr, ptr)

    np.testing.assert_array_equal(b.numpy(), np.full(b.size, 2, dtype=np.int32))


def test_release_over_threshold(test, device):
    device = wp.get_device(device)
    hip = hip_runtime()
    if hip is None:
        test.skipTest("HIP runtime functions are not reachable through ctypes")

    saved_threshold = wp.get_mempool_release_threshold(device)
    try:
        a = wp.empty(256 * MiB, dtype=wp.uint8, device=device)
        ptr = a.ptr
        del a
        settle(device)
        # the block stays cached under the default threshold
        test.assertTrue(is_allocated(hip, ptr))

        wp.set_mempool_release_threshold(device, 0)
        test.assertEqual(wp.get_mempool_release_threshold(device), 0)
        settle(device)
        test.assertFalse(is_allocated(hip, ptr))
    finally:
        wp.set_mempool_release_threshold(device, saved_threshold)


def test_used_mem(test, device):
    device = wp.get_device(device)
    size = 64 * MiB
    empty_cache(device)
    current = wp.get_mempool_used_mem_current(device)

    a = wp.empty(size, dtype=wp.uint8, device=device)
    b = wp.empty(size, dtype=wp.uint8, device=device)
    test.assertGreaterEqual(wp.get_mempool_used_mem_current(device), current + 2 * size)
    high = wp.get_mempool_used_mem_high(device)
    test.assertGreaterEqual(high, current + 2 * size)

    del a, b
    settle(device)
    # freed blocks are cached, not in use
    test.assertLess(wp.get_mempool_used_mem_current(device), current + size)
    test.assertGreaterEqual(wp.get_mempool_used_mem_high(device), high)

    c = wp.empty(size, dtype=wp.uint8, device=device)
    test.assertGreaterEqual(wp.get_mempool_used_mem_current(device), current + size)
    test.assertEqual(wp.get_mempool_used_mem_high(device), high)
    del c


def test_small_blocks(test, device):
    """Small blocks, which may start past their hipMalloc base, are reused, kept apart and released."""
    device = wp.get_device(device)
    hip = hip_runtime()
    if hip is None:
        test.skipTest("HIP runtime functions are not reachable through ctypes")

    empty_cache(device)
    for size in (12, 1000, 80000):
        a = wp.empty(size, dtype=wp.uint8, device=device)
        ptr = a.ptr
        del a
        b = wp.empty(size, dtype=wp.uint8, device=device)
        test.assertEqual(b.ptr, ptr)
        del b

    arrays = [wp.full(1000, i, dtype=wp.int32, device=device) for i in range(32)]
    for i, a in enumerate(arrays):
        np.testing.assert_array_equal(a.numpy(), np.full(1000, i, dtype=np.int32))
    ptrs = [a.ptr for a in arrays]
    del a, arrays
    settle(device)
    test.assertTrue(all(is_allocated(hip, ptr) for ptr in ptrs))

    empty_cache(device)
    test.assertFalse(any(is_allocated(hip, ptr) for ptr in ptrs))


def test_tracked_sizes(test, device):
    """The memory tracker records the requested sizes, not the cache's rounded block sizes."""
    sizes = (1000, 2 * MiB + 4)
    with wp.ScopedMemoryTracker("hip_alloc_cache", print=False):
        warp_context.runtime.core.wp_alloc_tracker_reset()
        arrays = [wp.empty(size, dtype=wp.uint8, device=device) for size in sizes]
        current = warp_context.runtime.core.wp_alloc_tracker_get_current_bytes()
    test.assertEqual(current, sum(sizes))
    del arrays


def test_oom_recovery(test, device):
    """Cached blocks are released when an allocation runs out of memory, and the allocation is retried."""
    # fills most of the device, so it would make other processes on the same GPU run out of memory
    if os.environ.get("WARP_TEST_HIP_ALLOC_CACHE_OOM") != "1":
        test.skipTest("Fills device memory; set WARP_TEST_HIP_ALLOC_CACHE_OOM=1 and run it with the GPU to itself")
    device = wp.get_device(device)
    reason = oom_skip_reason(device)
    if reason:
        test.skipTest(reason)

    empty_cache(device)
    try:
        oom_recovery(test, device)
    finally:
        empty_cache(device)


def oom_recovery(test, device):
    free = device.free_memory
    chunk = max(free // 64, MiB)

    held = [alloc_bytes(chunk, device) for _ in range(int(free * 0.6) // chunk)]
    del held
    settle(device)
    test.assertLess(device.free_memory, free * 0.5)

    # more than the free memory, but less than the free memory plus the cache
    request = int(free * 0.8)
    test.assertGreater(request, device.free_memory)
    big = alloc_bytes(request, device)
    big.fill_(3)
    np.testing.assert_array_equal(big[big.shape[0] - 1][:16].numpy(), np.full(16, 3, dtype=np.uint8))


def test_oom_failure(test, device):
    """An allocation that cannot fit even after releasing the cache fails cleanly and releases the cache."""
    device = wp.get_device(device)
    reason = oom_skip_reason(device)
    if reason:
        test.skipTest(reason)
    hip = hip_runtime()
    if hip is None:
        test.skipTest("HIP runtime functions are not reachable through ctypes")

    a = wp.empty(64 * MiB, dtype=wp.uint8, device=device)
    ptr = a.ptr
    del a
    settle(device)
    test.assertTrue(is_allocated(hip, ptr))

    # more than the device has, so it fails without taking memory from other processes
    with test.assertRaises(RuntimeError):
        alloc_bytes(2 * device.total_memory, device)
    test.assertFalse(is_allocated(hip, ptr))

    # the device keeps working
    a = wp.zeros(1024, dtype=wp.int32, device=device)
    wp.launch(fill_kernel, dim=a.size, inputs=[a, 5], device=device)
    np.testing.assert_array_equal(a.numpy(), np.full(1024, 5, dtype=np.int32))


def test_miss_and_release_during_capture(test, device):
    """A cache miss and a release request on one stream do not break a global capture on another."""
    device = wp.get_device(device)
    wp.load_module(device=device)
    n = MiB
    stream_a = wp.Stream(device)
    stream_b = wp.Stream(device)
    stream_c = wp.Stream(device)
    x = wp.zeros(n, dtype=wp.int32, device=device)
    y = wp.full(n, 3, dtype=wp.int32, device=device)

    # cached blocks on streams B and C
    with wp.ScopedStream(stream_b):
        t = wp.empty(3 * n, dtype=wp.int32)
        del t
    with wp.ScopedStream(stream_c):
        t = wp.empty(5 * n, dtype=wp.int32)
        del t
    settle(device)

    wp.capture_begin(stream=stream_a, capture_mode=wp.CaptureMode.GLOBAL)
    try:
        wp.launch(fill_kernel, dim=n, inputs=[x, 7], stream=stream_a)
        with wp.ScopedStream(stream_b):
            # a cache miss, then a cache hit
            miss = wp.empty(7 * n + 123, dtype=wp.int32)
            wp.launch(fill_kernel, dim=miss.size, inputs=[miss, 5])
            hit = wp.empty(3 * n, dtype=wp.int32)
            wp.launch(fill_kernel, dim=hit.size, inputs=[hit, 4])
        # destroying stream C asks for its cached blocks to be released
        del stream_c
        wp.launch(add_kernel, dim=n, inputs=[x, y], stream=stream_a)
    finally:
        graph = wp.capture_end(stream=stream_a)

    x.zero_()
    stream_a.wait_stream(device.stream)
    wp.capture_launch(graph, stream=stream_a)
    settle(device)
    np.testing.assert_array_equal(x.numpy(), np.full(n, 10, dtype=np.int32))
    np.testing.assert_array_equal(miss.numpy(), np.full(miss.size, 5, dtype=np.int32))
    np.testing.assert_array_equal(hit.numpy(), np.full(hit.size, 4, dtype=np.int32))


def test_miss_during_unregistered_capture(test, device):
    """A cache miss does not invalidate a global capture that was not started through Warp."""
    device = wp.get_device(device)
    hip = hip_runtime()
    if hip is None:
        test.skipTest("HIP runtime functions are not reachable through ctypes")

    wp.load_module(device=device)
    n = MiB
    stream_a = wp.Stream(device)
    stream_b = wp.Stream(device)
    x = wp.zeros(n, dtype=wp.int32, device=device)
    settle(device)

    graph = ctypes.c_void_p()
    graph_exec = ctypes.c_void_p()
    with device.context_guard:
        test.assertEqual(
            hip.hipStreamBeginCapture(ctypes.c_void_p(stream_a.cuda_stream), HIP_STREAM_CAPTURE_MODE_GLOBAL), 0
        )
        try:
            test.assertEqual(
                hip.hipMemsetAsync(
                    ctypes.c_void_p(x.ptr), 1, ctypes.c_size_t(x.capacity), ctypes.c_void_p(stream_a.cuda_stream)
                ),
                0,
            )
            with wp.ScopedStream(stream_b):
                miss = wp.empty(9 * n + 77, dtype=wp.int32)
                wp.launch(fill_kernel, dim=miss.size, inputs=[miss, 6])
        finally:
            end_result = hip.hipStreamEndCapture(ctypes.c_void_p(stream_a.cuda_stream), ctypes.byref(graph))
        test.assertEqual(end_result, 0)
        test.assertTrue(graph.value)
        try:
            test.assertEqual(
                hip.hipGraphInstantiate(ctypes.byref(graph_exec), graph, None, None, ctypes.c_size_t(0)), 0
            )
            test.assertEqual(hip.hipGraphLaunch(graph_exec, ctypes.c_void_p(stream_a.cuda_stream)), 0)
            wp.synchronize_stream(stream_a)
        finally:
            if graph_exec.value:
                hip.hipGraphExecDestroy(graph_exec)
            hip.hipGraphDestroy(graph)

    np.testing.assert_array_equal(x.numpy(), np.full(n, 0x01010101, dtype=np.int32))
    np.testing.assert_array_equal(miss.numpy(), np.full(miss.size, 6, dtype=np.int32))


def test_peer_access(test, _):
    """Enabling memory pool access also enables the peer access cached blocks need."""
    pair = get_cuda_device_pair_with_mempool_access_support()
    if pair is None:
        test.skipTest("Requires two devices with memory pool access support")
    # HIP cannot revoke memory pool access, so keep it out of the process other tests share
    if run_test_in_subprocess(test):
        return
    target_device, peer_device = pair

    was_peer_enabled = wp.is_peer_access_enabled(target_device, peer_device)
    try:
        wp.set_mempool_access_enabled(target_device, peer_device, True)
        test.assertTrue(wp.is_peer_access_enabled(target_device, peer_device))
        test.assertTrue(peer_device.can_access(target_device))

        n = MiB
        src = wp.array(np.arange(n, dtype=np.float32), device=target_device)
        test.assertTrue(wp.can_access(peer_device, src))
        dst = wp.zeros(n, dtype=wp.float32, device=peer_device)
        peer_device.stream.wait_stream(target_device.stream)
        wp.launch(read_peer_kernel, dim=n, inputs=[src, dst], device=peer_device)
        np.testing.assert_array_equal(dst.numpy(), np.arange(n, dtype=np.float32) + 1.0)

        # cached blocks follow peer access, whatever the memory pool access is
        wp.set_peer_access_enabled(target_device, peer_device, False)
        test.assertFalse(peer_device.can_access(target_device))
        test.assertFalse(wp.can_access(peer_device, src))
    finally:
        wp.set_peer_access_enabled(target_device, peer_device, was_peer_enabled)


def test_sort_side_alloc_during_unregistered_capture(test, device):
    """A sort captured outside Warp allocates its scratch buffer outside the memory pool, with or without the cache."""
    device = wp.get_device(device)
    hip = hip_runtime()
    if hip is None:
        test.skipTest("HIP runtime functions are not reachable through ctypes")

    n = 50000
    rng = np.random.default_rng(42)
    keys_np = rng.integers(0, 1 << 30, size=n, dtype=np.int32)
    values_np = np.arange(n, dtype=np.int32)
    keys = wp.zeros(2 * n, dtype=wp.int32, device=device)
    values = wp.zeros(2 * n, dtype=wp.int32, device=device)
    stream = wp.Stream(device)
    wp.load_module(device=device)
    settle(device)

    graph = ctypes.c_void_p()
    graph_exec = ctypes.c_void_p()
    with device.context_guard, wp.ScopedStream(stream):
        test.assertEqual(
            hip.hipStreamBeginCapture(ctypes.c_void_p(stream.cuda_stream), HIP_STREAM_CAPTURE_MODE_GLOBAL), 0
        )
        try:
            wp.utils.radix_sort_pairs(keys, values, n)
        finally:
            end_result = hip.hipStreamEndCapture(ctypes.c_void_p(stream.cuda_stream), ctypes.byref(graph))
        test.assertEqual(end_result, 0)
        test.assertTrue(graph.value)
        try:
            test.assertEqual(
                hip.hipGraphInstantiate(ctypes.byref(graph_exec), graph, None, None, ctypes.c_size_t(0)), 0
            )
            for _ in range(2):
                keys.assign(np.concatenate((keys_np, np.zeros(n, dtype=np.int32))))
                values.assign(np.concatenate((values_np, np.zeros(n, dtype=np.int32))))
                wp.synchronize_device(device)
                test.assertEqual(hip.hipGraphLaunch(graph_exec, ctypes.c_void_p(stream.cuda_stream)), 0)
                wp.synchronize_stream(stream)
                order = np.argsort(keys_np, kind="stable")
                np.testing.assert_array_equal(keys.numpy()[:n], keys_np[order])
                np.testing.assert_array_equal(values.numpy()[:n], values_np[order])
        finally:
            if graph_exec.value:
                hip.hipGraphExecDestroy(graph_exec)
            hip.hipGraphDestroy(graph)


def test_switch(test, device):
    """The configuration flag and its environment variable select the cache when Warp initializes."""
    device = wp.get_device(device)
    if hip_runtime() is None:
        test.skipTest("HIP runtime functions are not reachable through ctypes")
    # with the cache, a freed block stays allocated after synchronization; without it, HIP's pool returns it
    script = (
        "import sys\n"
        "import warp as wp\n"
        "import warp._src.context as warp_context\n"
        "wp.config.log_level = wp.LOG_WARNING\n"
        "if sys.argv[1] == 'config':\n"
        "    wp.config.enable_hip_alloc_cache = False\n"
        "wp.init()\n"
        "from warp.tests.cuda.test_hip_alloc_cache import hip_runtime, is_allocated\n"
        f"d = wp.get_device('{device}')\n"
        "a = wp.empty((256, 1 << 20), dtype=wp.uint8, device=d)\n"
        "ptr = a.ptr\n"
        "del a\n"
        "wp.synchronize_device(d)\n"
        "kept = is_allocated(hip_runtime(), ptr)\n"
        "print(wp.config.enable_hip_alloc_cache, warp_context.runtime.is_hip_alloc_cache_enabled, kept,"
        " wp.get_mempool_release_threshold(d) == d.total_memory)\n"
    )
    cases = (
        ("default", {}, "True True True True"),
        ("environment", {"WARP_ENABLE_HIP_ALLOC_CACHE": "0"}, "False False False False"),
        ("config", {}, "False False False False"),
    )
    for name, extra_env, expected in cases:
        with test.subTest(name):
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("WARP_ENABLE_HIP_ALLOC_CACHE", "WARP_ENABLE_MEMPOOLS_AT_INIT")
            }
            env.update(extra_env)
            result = subprocess.run(
                [sys.executable, "-c", script, name], env=env, capture_output=True, text=True, timeout=300, check=False
            )
            test.assertEqual(result.returncode, 0, result.stderr)
            test.assertEqual(result.stdout.strip().splitlines()[-1], expected)


class TestHipAllocCache(unittest.TestCase):
    pass


hip_devices = [d for d in get_selected_cuda_test_devices_with_mempool() if d.is_hip]
if not hip_devices:
    skip_reason = "Requires an AMD GPU with memory pool support"
elif not warp_context.runtime.is_hip_alloc_cache_enabled:
    skip_reason = "Requires the allocation cache (warp.config.enable_hip_alloc_cache)"
else:
    skip_reason = None


def with_mempool(func):
    """Run a test with the memory pool on, which the cache allocates from (``WARP_ENABLE_MEMPOOLS_AT_INIT=0`` turns it off)."""

    def run(test, device):
        with contextlib.ExitStack() as stack:
            for d in hip_devices if device is None else [device]:
                stack.enter_context(wp.ScopedMempool(d, True))
            func(test, device)

    return run


def add_cache_test(name, func, devices=hip_devices, **kwargs):
    if skip_reason:
        setattr(TestHipAllocCache, name, lambda self: self.skipTest(skip_reason))
    else:
        add_function_test(TestHipAllocCache, name, with_mempool(func), devices=devices, **kwargs)


add_cache_test("test_reuse_same_stream", test_reuse_same_stream)
add_cache_test("test_no_reuse_across_streams", test_no_reuse_across_streams)
add_cache_test("test_release_over_threshold", test_release_over_threshold)
add_cache_test("test_used_mem", test_used_mem)
add_cache_test("test_small_blocks", test_small_blocks)
add_cache_test("test_tracked_sizes", test_tracked_sizes)
add_cache_test("test_oom_recovery", test_oom_recovery, check_output=False)
add_cache_test("test_oom_failure", test_oom_failure, check_output=False)
add_cache_test("test_miss_and_release_during_capture", test_miss_and_release_during_capture)
add_cache_test("test_miss_during_unregistered_capture", test_miss_during_unregistered_capture)
add_cache_test("test_peer_access", test_peer_access, devices=None)
add_function_test(TestHipAllocCache, "test_switch", test_switch, devices=hip_devices[:1])
add_function_test(
    TestHipAllocCache,
    "test_sort_side_alloc_during_unregistered_capture",
    test_sort_side_alloc_during_unregistered_capture,
    devices=hip_devices,
    check_output=False,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
