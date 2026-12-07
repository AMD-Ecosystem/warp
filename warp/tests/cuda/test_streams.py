# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import unittest

import numpy as np

import warp as wp
from warp._src.utils import check_p2p
from warp.tests.unittest_utils import *


@wp.kernel
def inc(a: wp.array[float]):
    tid = wp.tid()
    a[tid] = a[tid] + 1.0


@wp.kernel
def inc_new(src: wp.array[float], dst: wp.array[float]):
    tid = wp.tid()
    dst[tid] = src[tid] + 1.0


@wp.kernel
def sum(a: wp.array[float], b: wp.array[float], c: wp.array[float]):
    tid = wp.tid()
    c[tid] = a[tid] + b[tid]


# number of elements to use for testing
N = 10 * 1024 * 1024


def _load_gpu_api(device):
    """Bind graph and stream functions of the GPU API that Warp uses, or return ``None`` if it is not found."""
    if device.is_hip:
        names = ("libamdhip64.so.7", "libamdhip64.so", "amdhip64_7.dll")
        symbols = ("hipGraphGetNodes", "hipStreamCreateWithFlags", "hipStreamDestroy")
    else:
        names = ("libcuda.so.1", "libcuda.so", "nvcuda.dll")
        symbols = ("cuGraphGetNodes", "cuStreamCreate", "cuStreamDestroy_v2")
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            functions = [getattr(lib, symbol) for symbol in symbols]
        except (OSError, AttributeError):
            continue
        for function in functions:
            function.restype = ctypes.c_int
        functions[0].argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        functions[1].argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        functions[2].argtypes = [ctypes.c_void_p]
        return functions
    return None


def _hip_graph_has_kernel_path(test, graph, src, dst):
    """Whether graph edges lead from the ``src``-th to the ``dst``-th kernel node of a HIP graph, in capture order.

    Returns ``None`` if HIP's graph API is not found.
    """
    for name in ("libamdhip64.so.7", "libamdhip64.so", "amdhip64_7.dll"):
        try:
            lib = ctypes.CDLL(name)
            get_nodes, get_type, get_edges = lib.hipGraphGetNodes, lib.hipGraphNodeGetType, lib.hipGraphGetEdges
            break
        except (OSError, AttributeError):
            continue
    else:
        return None

    get_nodes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    get_type.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    get_edges.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]

    count = ctypes.c_size_t(0)
    test.assertEqual(get_nodes(graph, None, ctypes.byref(count)), 0)
    nodes = (ctypes.c_void_p * count.value)()
    test.assertEqual(get_nodes(graph, nodes, ctypes.byref(count)), 0)
    kernel_nodes = []
    for node in nodes:
        node_type = ctypes.c_int(-1)
        test.assertEqual(get_type(node, ctypes.byref(node_type)), 0)
        if node_type.value == 0:  # hipGraphNodeTypeKernel
            kernel_nodes.append(node)

    count = ctypes.c_size_t(0)
    test.assertEqual(get_edges(graph, None, None, ctypes.byref(count)), 0)
    edges_from = (ctypes.c_void_p * count.value)()
    edges_to = (ctypes.c_void_p * count.value)()
    test.assertEqual(get_edges(graph, edges_from, edges_to, ctypes.byref(count)), 0)

    reached = {kernel_nodes[src]}
    grew = True
    while grew:
        grew = False
        for edge_from, edge_to in zip(edges_from, edges_to, strict=True):
            if edge_from in reached and edge_to not in reached:
                reached.add(edge_to)
                grew = True
    return kernel_nodes[dst] in reached


def test_stream_set(test, device):
    device = wp.get_device(device)

    old_stream = device.stream
    new_stream = wp.Stream(device)

    try:
        wp.set_stream(new_stream, device)

        test.assertTrue(device.has_stream)
        test.assertEqual(device.stream, new_stream)

    finally:
        # restore original stream
        wp.set_stream(old_stream, device)


def test_stream_arg_explicit_sync(test, device):
    a = wp.zeros(N, dtype=float, device=device)
    b = wp.full(N, 42, dtype=float, device=device)
    c = wp.empty(N, dtype=float, device=device)

    old_stream = wp.get_stream(device)
    new_stream = wp.Stream(device)

    # allocations need to be explicitly synced before launching work using stream arguments
    new_stream.wait_stream(old_stream)

    # launch work on new stream
    wp.launch(inc, dim=a.size, inputs=[a], stream=new_stream)
    wp.copy(b, a, stream=new_stream)
    wp.launch(inc, dim=a.size, inputs=[a], stream=new_stream)
    wp.copy(c, a, stream=new_stream)
    wp.launch(inc, dim=a.size, inputs=[a], stream=new_stream)

    assert_np_equal(a.numpy(), np.full(N, fill_value=3.0))
    assert_np_equal(b.numpy(), np.full(N, fill_value=1.0))
    assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))


def test_stream_scope_implicit_sync(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(N, dtype=float)
        b = wp.full(N, 42, dtype=float)
        c = wp.empty(N, dtype=float)

        old_stream = wp.get_stream()
        new_stream = wp.Stream()

        # launch work on new stream
        # allocations are implicitly synced when entering wp.ScopedStream
        with wp.ScopedStream(new_stream):
            assert wp.get_stream() == new_stream

            wp.launch(inc, dim=a.size, inputs=[a])
            wp.copy(b, a)
            wp.launch(inc, dim=a.size, inputs=[a])
            wp.copy(c, a)
            wp.launch(inc, dim=a.size, inputs=[a])

        assert wp.get_stream() == old_stream

        assert_np_equal(a.numpy(), np.full(N, fill_value=3.0))
        assert_np_equal(b.numpy(), np.full(N, fill_value=1.0))
        assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))


def test_stream_arg_synchronize(test, device):
    a = wp.zeros(N, dtype=float, device=device)
    b = wp.empty(N, dtype=float, device=device)
    c = wp.empty(N, dtype=float, device=device)
    d = wp.empty(N, dtype=float, device=device)

    stream1 = wp.get_stream(device)
    stream2 = wp.Stream(device)
    stream3 = wp.Stream(device)

    wp.launch(inc, dim=N, inputs=[a], device=device)

    # b and c depend on a
    wp.synchronize_stream(stream1)
    wp.launch(inc_new, dim=N, inputs=[a, b], stream=stream2)
    wp.launch(inc_new, dim=N, inputs=[a, c], stream=stream3)

    # d depends on b and c
    wp.synchronize_stream(stream2)
    wp.synchronize_stream(stream3)
    wp.launch(sum, dim=N, inputs=[b, c, d], device=device)

    assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
    assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_arg_wait_event(test, device):
    a = wp.zeros(N, dtype=float, device=device)
    b = wp.empty(N, dtype=float, device=device)
    c = wp.empty(N, dtype=float, device=device)
    d = wp.empty(N, dtype=float, device=device)

    stream1 = wp.get_stream(device)
    stream2 = wp.Stream(device)
    stream3 = wp.Stream(device)

    event1 = wp.Event(device)
    event2 = wp.Event(device)
    event3 = wp.Event(device)

    wp.launch(inc, dim=N, inputs=[a], stream=stream1)
    stream1.record_event(event1)

    # b and c depend on a
    stream2.wait_event(event1)
    stream3.wait_event(event1)
    wp.launch(inc_new, dim=N, inputs=[a, b], stream=stream2)
    stream2.record_event(event2)
    wp.launch(inc_new, dim=N, inputs=[a, c], stream=stream3)
    stream3.record_event(event3)

    # d depends on b and c
    stream1.wait_event(event2)
    stream1.wait_event(event3)
    wp.launch(sum, dim=N, inputs=[b, c, d], stream=stream1)

    assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
    assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_arg_wait_stream(test, device):
    a = wp.zeros(N, dtype=float, device=device)
    b = wp.empty(N, dtype=float, device=device)
    c = wp.empty(N, dtype=float, device=device)
    d = wp.empty(N, dtype=float, device=device)

    stream1 = wp.get_stream(device)
    stream2 = wp.Stream(device)
    stream3 = wp.Stream(device)

    wp.launch(inc, dim=N, inputs=[a], stream=stream1)

    # b and c depend on a
    stream2.wait_stream(stream1)
    stream3.wait_stream(stream1)
    wp.launch(inc_new, dim=N, inputs=[a, b], stream=stream2)
    wp.launch(inc_new, dim=N, inputs=[a, c], stream=stream3)

    # d depends on b and c
    stream1.wait_stream(stream2)
    stream1.wait_stream(stream3)
    wp.launch(sum, dim=N, inputs=[b, c, d], stream=stream1)

    assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
    assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
    assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_scope_synchronize(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(N, dtype=float)
        b = wp.empty(N, dtype=float)
        c = wp.empty(N, dtype=float)
        d = wp.empty(N, dtype=float)

        stream2 = wp.Stream()
        stream3 = wp.Stream()

        wp.launch(inc, dim=N, inputs=[a])

        # b and c depend on a
        wp.synchronize_stream()
        with wp.ScopedStream(stream2):
            wp.launch(inc_new, dim=N, inputs=[a, b])
        with wp.ScopedStream(stream3):
            wp.launch(inc_new, dim=N, inputs=[a, c])

        # d depends on b and c
        wp.synchronize_stream(stream2)
        wp.synchronize_stream(stream3)
        wp.launch(sum, dim=N, inputs=[b, c, d])

        assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
        assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_scope_wait_event(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(N, dtype=float)
        b = wp.empty(N, dtype=float)
        c = wp.empty(N, dtype=float)
        d = wp.empty(N, dtype=float)

        stream2 = wp.Stream()
        stream3 = wp.Stream()

        event1 = wp.Event()
        event2 = wp.Event()
        event3 = wp.Event()

        wp.launch(inc, dim=N, inputs=[a])
        wp.record_event(event1)

        # b and c depend on a
        with wp.ScopedStream(stream2):
            wp.wait_event(event1)
            wp.launch(inc_new, dim=N, inputs=[a, b])
            wp.record_event(event2)
        with wp.ScopedStream(stream3):
            wp.wait_event(event1)
            wp.launch(inc_new, dim=N, inputs=[a, c])
            wp.record_event(event3)

        # d depends on b and c
        wp.wait_event(event2)
        wp.wait_event(event3)
        wp.launch(sum, dim=N, inputs=[b, c, d])

        assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
        assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_stream_scope_wait_stream(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(N, dtype=float)
        b = wp.empty(N, dtype=float)
        c = wp.empty(N, dtype=float)
        d = wp.empty(N, dtype=float)

        stream1 = wp.get_stream()
        stream2 = wp.Stream()
        stream3 = wp.Stream()

        wp.launch(inc, dim=N, inputs=[a])

        # b and c depend on a
        with wp.ScopedStream(stream2):
            wp.wait_stream(stream1)
            wp.launch(inc_new, dim=N, inputs=[a, b])
        with wp.ScopedStream(stream3):
            wp.wait_stream(stream1)
            wp.launch(inc_new, dim=N, inputs=[a, c])

        # d depends on b and c
        wp.wait_stream(stream2)
        wp.wait_stream(stream3)
        wp.launch(sum, dim=N, inputs=[b, c, d])

        assert_np_equal(a.numpy(), np.full(N, fill_value=1.0))
        assert_np_equal(b.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(c.numpy(), np.full(N, fill_value=2.0))
        assert_np_equal(d.numpy(), np.full(N, fill_value=4.0))


def test_event_synchronize(test, device):
    stream = wp.get_stream(device)

    a_host = wp.empty(N, dtype=float, device="cpu", pinned=True)
    b_host = wp.empty(N, dtype=float, device="cpu", pinned=True)

    # initialize GPU array and do an asynchronous readback
    a = wp.full(N, 17, dtype=float, device=device)
    wp.copy(a_host, a)
    a_event = stream.record_event()

    b = wp.full(N, 42, dtype=float, device=device)
    wp.copy(b_host, b)
    b_event = stream.record_event()

    wp.synchronize_event(a_event)
    assert_np_equal(a_host.numpy(), np.full(N, fill_value=17.0))

    wp.synchronize_event(b_event)
    assert_np_equal(b_host.numpy(), np.full(N, fill_value=42.0))


def test_event_elapsed_time(test, device):
    stream = wp.get_stream(device)
    e1 = wp.Event(device, enable_timing=True)
    e2 = wp.Event(device, enable_timing=True)

    a = wp.zeros(N, dtype=float, device=device)

    stream.record_event(e1)
    wp.launch(inc, dim=N, inputs=[a], device=device)
    stream.record_event(e2)

    elapsed = wp.get_event_elapsed_time(e1, e2)

    test.assertGreater(elapsed, 0)


def test_event_elapsed_time_graph(test, device):
    stream = wp.get_stream(device)
    e1 = wp.Event(device, enable_timing=True)
    e2 = wp.Event(device, enable_timing=True)

    a = wp.zeros(N, dtype=float, device=device)

    wp.load_module(device=device)

    with wp.ScopedCapture(device, force_module_load=False) as capture:
        stream.record_event(e1)
        wp.launch(inc, dim=N, inputs=[a], device=device)
        stream.record_event(e2)

    wp.capture_launch(capture.graph)

    wp.synchronize_device(device)

    elapsed = wp.get_event_elapsed_time(e1, e2)

    test.assertGreater(elapsed, 0)


def test_event_external(test, device):
    with wp.ScopedDevice(device):
        # event used to synchronize two graphs (external event)
        event = wp.Event()

        n = 1_000_000
        a = wp.zeros(n, dtype=float)
        b = wp.zeros(n, dtype=float)
        c = wp.zeros(n, dtype=float)
        # the graphs run on other streams, which are not ordered after the zero fills
        wp.synchronize_device()

        with wp.ScopedCapture() as capture1:
            wp.launch(inc, dim=n, inputs=[a])
            wp.launch(inc, dim=n, inputs=[b])
            # record in first graph
            wp.record_event(event, external=True)

        with wp.ScopedCapture() as capture2:
            # wait in second graph
            wp.wait_event(event, external=True)
            wp.launch(sum, dim=n, inputs=[a, b, c])

        stream1 = wp.Stream()
        stream2 = wp.Stream()
        num_iters = 10

        for _ in range(num_iters):
            # Launch graphs on different streams, but they should be
            # synchronized using the external event.
            wp.capture_launch(capture1.graph, stream=stream1)
            wp.capture_launch(capture2.graph, stream=stream2)

        expected = np.full(n, 2 * num_iters, dtype=np.float32)
        assert_np_equal(c.numpy(), expected)


def test_event_external_same_stream(test, device):
    with wp.ScopedDevice(device):
        # external record and external wait on the same stream in one capture
        event = wp.Event()

        n = 1024
        a = wp.zeros(n, dtype=float)
        b = wp.zeros(n, dtype=float)
        wp.synchronize_device()

        capture_stderr = StdErrCapture()
        capture_stderr.begin()
        try:
            with wp.ScopedCapture() as capture:
                wp.launch(inc, dim=n, inputs=[a])
                wp.record_event(event, external=True)
                wp.wait_event(event, external=True)
                wp.launch(inc_new, dim=n, inputs=[a, b])
        finally:
            errors = capture_stderr.end()
        test.assertNotIn("error", errors.lower())

        for _ in range(3):
            wp.capture_launch(capture.graph)

        assert_np_equal(a.numpy(), np.full(n, 3.0, dtype=np.float32))
        assert_np_equal(b.numpy(), np.full(n, 4.0, dtype=np.float32))


def test_event_external_cross_stream(test, device):
    with wp.ScopedDevice(device):
        # external record on a forked stream and external wait on the capturing stream in one capture
        event = wp.Event()
        other_stream = wp.Stream()

        n = 1024
        a = wp.zeros(n, dtype=float)
        b = wp.zeros(n, dtype=float)
        c = wp.zeros(n, dtype=float)
        wp.synchronize_device()

        capture_stderr = StdErrCapture()
        capture_stderr.begin()
        try:
            with wp.ScopedCapture() as capture:
                wp.launch(inc, dim=n, inputs=[a])
                other_stream.wait_stream(wp.get_stream())
                wp.launch(inc, dim=n, inputs=[b], stream=other_stream)
                other_stream.record_event(event, external=True)
                wp.wait_event(event, external=True)
                wp.launch(sum, dim=n, inputs=[a, b, c])
                wp.wait_stream(other_stream)
        finally:
            errors = capture_stderr.end()
        test.assertNotIn("error", errors.lower())

        for _ in range(3):
            wp.capture_launch(capture.graph)

        assert_np_equal(a.numpy(), np.full(n, 3.0, dtype=np.float32))
        assert_np_equal(b.numpy(), np.full(n, 3.0, dtype=np.float32))

        # On CUDA an external wait on an event recorded on another stream earlier in the capture adds no dependency
        # inside the graph, so sum() is not ordered after inc(b). HIP waits on such an event with the default flag,
        # an edge from the record, which orders more than CUDA does.
        if wp.get_device(device).is_hip:
            test.assertIs(_hip_graph_has_kernel_path(test, capture.graph.graph, 1, 2), True)
            assert_np_equal(c.numpy(), np.full(n, 6.0, dtype=np.float32))


def test_wait_stream_event_external_rerecord(test, device):
    with wp.ScopedDevice(device):
        # wait_stream() records the given event again on another stream, and a later external wait on that event
        # must see the new record, as it does with an event recorded only there. stream3 joins the capture first: on
        # CUDA, a wait from a stream outside the capture on an event recorded with the external flag does not join that
        # stream, and the capture then fails with error 905 (dependency on uncaptured work).
        stream = wp.get_stream()
        stream2 = wp.Stream()
        stream3 = wp.Stream()

        n = 1024
        a = wp.zeros(n, dtype=float)
        b = wp.zeros(n, dtype=float)
        c = wp.zeros(n, dtype=float)

        def capture_graph(rerecord):
            a.zero_()
            b.zero_()
            c.zero_()
            wp.synchronize_device()

            event = wp.Event()
            stream3_event = event if rerecord else wp.Event()

            capture_stderr = StdErrCapture()
            capture_stderr.begin()
            try:
                with wp.ScopedCapture() as capture:
                    wp.launch(inc, dim=n, inputs=[a])
                    wp.record_event(event, external=True)
                    stream2.wait_stream(stream)
                    stream3.wait_stream(stream)
                    wp.launch(inc, dim=n, inputs=[b], stream=stream2)
                    stream3.wait_stream(stream2, event=stream3_event, external=True)
                    wp.wait_event(stream3_event, external=True)
                    wp.launch(sum, dim=n, inputs=[a, b, c])
                    wp.wait_stream(stream3)
            finally:
                errors = capture_stderr.end()
            test.assertNotIn("error", errors.lower())

            for _ in range(3):
                wp.capture_launch(capture.graph)

            assert_np_equal(a.numpy(), np.full(n, 3.0, dtype=np.float32))
            assert_np_equal(b.numpy(), np.full(n, 3.0, dtype=np.float32))

            # As in test_event_external_cross_stream, only HIP orders sum() after inc(b) on the other stream
            if wp.get_device(device).is_hip:
                test.assertIs(_hip_graph_has_kernel_path(test, capture.graph.graph, 1, 2), True)
                assert_np_equal(c.numpy(), np.full(n, 6.0, dtype=np.float32))
            return capture.graph

        rerecord_graph = capture_graph(rerecord=True)
        reference_graph = capture_graph(rerecord=False)

        gpu_api = _load_gpu_api(device)
        if gpu_api is not None:
            node_counts = []
            for graph in (rerecord_graph, reference_graph):
                count = ctypes.c_size_t(0)
                test.assertEqual(gpu_api[0](graph.graph, None, ctypes.byref(count)), 0)
                node_counts.append(count.value)
            test.assertEqual(node_counts[0], node_counts[1])


def test_stream_priority_basics(test, device):
    standard_stream = wp.Stream(device)
    test.assertEqual(standard_stream.priority, 0, "Default priority of streams must be 0.")

    # Create a high-priority stream with a priority value that is smaller than -1 (clamping expected)
    stream_hi = wp.Stream(device, priority=-100)

    # Create a low-priority stream with a priority value that is greater than 0 (clamping expected)
    stream_lo = wp.Stream(device, priority=100)

    if stream_lo.priority == stream_hi.priority:
        test.skipTest("Device must support stream priorities.")

    test.assertEqual(stream_hi.priority, -1)

    test.assertEqual(stream_lo.priority, 0)

    with test.assertRaises(TypeError):
        stream_invalid_priority = wp.Stream(device, priority=0.5)


def test_stream_priority_timings(test, device):
    total_size = 256 * 1024 * 1024
    each_size = 128 * 1024 * 1024

    array_lo = wp.zeros(total_size, dtype=wp.float32, device=device)
    array_hi = wp.zeros(total_size, dtype=wp.float32, device=device)

    stream_lo = wp.Stream(device, 0)
    stream_hi = wp.Stream(device, -1)

    if stream_lo.priority == stream_hi.priority:
        test.skipTest("Device must support stream priorities.")
    if not is_stream_priority_scheduling_supported(device):
        test.skipTest("HIP maps stream priorities to normal priority, so priority has no scheduling effect.")

    # Create some events
    start_lo_event = wp.Event(device, enable_timing=True)
    start_hi_event = wp.Event(device, enable_timing=True)
    end_lo_event = wp.Event(device, enable_timing=True)
    end_hi_event = wp.Event(device, enable_timing=True)

    wp.synchronize_device(device)

    stream_lo.record_event(start_lo_event)
    stream_hi.record_event(start_hi_event)

    for copy_offset in range(0, total_size, each_size):
        wp.copy(array_lo, array_lo, copy_offset, copy_offset, each_size, stream_lo)
        wp.copy(array_hi, array_hi, copy_offset, copy_offset, each_size, stream_hi)

    stream_lo.record_event(end_lo_event)
    stream_hi.record_event(end_hi_event)

    # get elapsed time between the two events
    elapsed_lo = wp.get_event_elapsed_time(start_lo_event, end_lo_event)
    elapsed_hi = wp.get_event_elapsed_time(start_hi_event, end_hi_event)

    test.assertLess(elapsed_hi, elapsed_lo, "Copies on higher-priority stream should be faster.")


@wp.kernel
def sum_threads(sum: wp.array[wp.uint64]):
    i = wp.tid()
    wp.atomic_add(sum, 0, wp.uint64(1))


def test_stream_event_is_complete(test, device):
    with wp.ScopedDevice(device):
        stream = wp.Stream()
        event = wp.Event()
        # No operations on stream, should be complete
        test.assertTrue(stream.is_complete)

        # Event not recorded yet, should be complete
        test.assertTrue(event.is_complete)

        a = wp.zeros(1, dtype=wp.uint64)

        threads = 1024 * 1024 * 64

        with wp.ScopedStream(stream):
            # Launch some work on the stream and reuse the event

            for iter in range(5):
                # Kernel takes about 1 ms to run on an RTX 3090
                wp.launch(sum_threads, dim=threads, outputs=[a])

                stream.record_event(event)

                # Kernel should still be running
                test.assertFalse(stream.is_complete)

                # Event should not be finished
                test.assertFalse(event.is_complete)

                # Force the stream operations to complete
                wp.synchronize_stream(stream)

                # Now all operations are complete
                test.assertTrue(stream.is_complete)
                test.assertTrue(event.is_complete)

                # Verify result
                test.assertEqual(a.numpy()[0], (iter + 1) * threads)


def test_graph_destroy_during_capture(test, device):
    with wp.ScopedDevice(device):
        n = 10
        a = wp.zeros(n, dtype=float)

        with wp.ScopedCapture() as capture1:
            wp.launch(inc, dim=n, inputs=[a])

        wp.capture_launch(capture1.graph)

        with wp.ScopedCapture() as capture2:
            del capture1  # <--- should be deferred
            wp.launch(inc, dim=n, inputs=[a])

        wp.capture_launch(capture2.graph)

        assert_np_equal(a.numpy(), np.full(n, 2, dtype=np.float32))


@wp.kernel
def write_late(a: wp.array[float], iters: int):
    tid = wp.tid()
    v = float(tid)
    for _ in range(iters):
        v = wp.sin(v) + 1.0
    a[tid] = 1.0 + 0.0 * v


def test_stream_free_waits_for_other_streams(test, device):
    # An array freed while a kernel on another stream is still writing it must not be handed to a new allocation
    # before that kernel finishes, or the late writes land in the new array. Two cases: the array is allocated on
    # the writing stream, or on the freeing stream and written on the other one.
    n = 1024 * 1024
    with wp.ScopedDevice(device), wp.ScopedMempool(device, True):
        writer = wp.Stream()
        freer = wp.Stream()
        for alloc_stream in (writer, freer):
            for _ in range(3):
                with wp.ScopedStream(alloc_stream):
                    a = wp.empty(n, dtype=float)
                wp.launch(write_late, dim=n, inputs=[a, 20000], stream=writer)
                with wp.ScopedStream(freer):
                    del a
                    b = wp.zeros(n, dtype=float)
                wp.synchronize_device()
                test.assertEqual(np.count_nonzero(b.numpy()), 0)


def test_stream_synchronize_cpu(test, _):
    with wp.ScopedDevice("cpu"):
        # this should not raise an exception (like wp.synchronize_device())
        wp.synchronize_stream()


def test_synchronize_during_capture(test, device):
    with wp.ScopedDevice(device):
        with test.assertRaisesRegex(RuntimeError, "Cannot synchronize device"):
            with wp.ScopedCapture():
                wp.synchronize()

        with test.assertRaisesRegex(RuntimeError, "Cannot synchronize device"):
            with wp.ScopedCapture():
                wp.synchronize_device()

        with test.assertRaisesRegex(RuntimeError, "Cannot synchronize stream"):
            with wp.ScopedCapture():
                wp.synchronize_stream()

        with test.assertRaisesRegex(RuntimeError, "Cannot synchronize event"):
            e = wp.Event(device)
            with wp.ScopedCapture():
                wp.synchronize_event(e)


def test_readback_during_capture(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(16, dtype=float)
        wp.synchronize_device()

        # numpy() copies on the legacy stream, which must not depend on the capturing stream
        with test.assertRaisesRegex(RuntimeError, "error 906"):
            with wp.ScopedCapture():
                wp.launch(inc, dim=16, inputs=[a])
                a.numpy()

        wp.launch(inc, dim=16, inputs=[a])
        assert_np_equal(a.numpy(), np.ones(16, dtype=np.float32))

        gpu_api = _load_gpu_api(device)
        if gpu_api is None:
            return

        # numpy() also makes the legacy stream wait for a capturing non-blocking stream
        handle = ctypes.c_void_p()
        test.assertEqual(gpu_api[1](ctypes.byref(handle), 1), 0)  # non-blocking stream
        try:
            origin = wp.Stream(device, cuda_stream=handle.value)
            joined = wp.Stream(device)

            with wp.ScopedStream(origin):
                with test.assertRaisesRegex(RuntimeError, "error 906"):
                    with wp.ScopedCapture():
                        wp.launch(inc, dim=16, inputs=[a])
                        a.numpy()

                with test.assertRaisesRegex(RuntimeError, "error 906"):
                    with wp.ScopedCapture():
                        wp.launch(inc, dim=16, inputs=[a])
                        joined.wait_stream(origin)
                        wp.launch(inc, dim=16, inputs=[a], stream=joined)
                        origin.wait_stream(joined)
                        a.numpy()

            wp.synchronize_device()
            del origin
        finally:
            gpu_api[2](handle)

        wp.launch(inc, dim=16, inputs=[a])
        assert_np_equal(a.numpy(), np.full(16, 2.0, dtype=np.float32))


def test_legacy_stream_wait_during_capture(test, device):
    with wp.ScopedDevice(device):
        a = wp.zeros(16, dtype=float)
        event = wp.Event()
        null_stream = wp.get_device(device).null_stream
        wp.synchronize_device()

        # the legacy stream must not depend on work in a capture
        with test.assertRaisesRegex(RuntimeError, "error 906"):
            with wp.ScopedCapture():
                wp.launch(inc, dim=16, inputs=[a])
                wp.record_event(event)
                null_stream.wait_event(event)

        with test.assertRaisesRegex(RuntimeError, "error 906"):
            with wp.ScopedCapture():
                wp.launch(inc, dim=16, inputs=[a])
                null_stream.wait_stream(wp.get_stream())

        wp.launch(inc, dim=16, inputs=[a])
        assert_np_equal(a.numpy(), np.ones(16, dtype=np.float32))


devices = get_selected_cuda_test_devices()


class TestStreams(unittest.TestCase):
    def test_stream_exceptions(self):
        cpu_device = wp.get_device("cpu")

        # Can't set the stream on a CPU device
        with self.assertRaises(RuntimeError):
            stream0 = wp.Stream()
            cpu_device.stream = stream0

        # Can't create a stream on the CPU
        with self.assertRaises(RuntimeError):
            wp.Stream(device="cpu")

        # Can't create an event with CPU device
        with self.assertRaises(RuntimeError):
            wp.Event(device=cpu_device)

        # Can't get the stream on a CPU device
        with self.assertRaises(RuntimeError):
            cpu_stream = cpu_device.stream

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    @unittest.skipUnless(check_p2p(), "Peer-to-Peer transfers not supported")
    @unittest.skipUnless(is_multi_device_graph_supported(wp.get_cuda_devices()[:2]), MULTI_DEVICE_GRAPH_UNSUPPORTED)
    def test_stream_arg_graph_mgpu(self):
        wp.load_module(device="cuda:0")
        wp.load_module(device="cuda:1")

        # Peer-to-peer copies are not possible during graph capture if the arrays were
        # allocated using pooled allocators and mempool access is not enabled.
        # Here, we force default CUDA allocators and pre-allocate the memory.
        with wp.ScopedMempool("cuda:0", False), wp.ScopedMempool("cuda:1", False):
            # resources on GPU 0
            stream0 = wp.get_stream("cuda:0")
            a0 = wp.zeros(N, dtype=float, device="cuda:0")
            b0 = wp.empty(N, dtype=float, device="cuda:0")
            c0 = wp.empty(N, dtype=float, device="cuda:0")

            # resources on GPU 1
            stream1 = wp.get_stream("cuda:1")
            a1 = wp.zeros(N, dtype=float, device="cuda:1")

            # start recording on stream0
            wp.capture_begin(stream=stream0, force_module_load=False)
            try:
                # branch into stream1
                stream1.wait_stream(stream0)

                # launch concurrent kernels on each stream
                wp.launch(inc, dim=N, inputs=[a0], stream=stream0)
                wp.launch(inc, dim=N, inputs=[a1], stream=stream1)

                # wait for stream1 to finish
                stream0.wait_stream(stream1)

                # copy values from stream1
                wp.copy(b0, a1, stream=stream0)

                # compute sum
                wp.launch(sum, dim=N, inputs=[a0, b0, c0], stream=stream0)
            finally:
                # finish recording on stream0
                g = wp.capture_end(stream=stream0)

            # replay
            num_iters = 10
            for _ in range(num_iters):
                wp.capture_launch(g, stream=stream0)

            # check results
            assert_np_equal(c0.numpy(), np.full(N, fill_value=2 * num_iters))

    @unittest.skipUnless(len(wp.get_cuda_devices()) > 1, "Requires at least two CUDA devices")
    @unittest.skipUnless(check_p2p(), "Peer-to-Peer transfers not supported")
    @unittest.skipUnless(is_multi_device_graph_supported(wp.get_cuda_devices()[:2]), MULTI_DEVICE_GRAPH_UNSUPPORTED)
    def test_stream_scope_graph_mgpu(self):
        wp.load_module(device="cuda:0")
        wp.load_module(device="cuda:1")

        # Peer-to-peer copies are not possible during graph capture if the arrays were
        # allocated using pooled allocators and mempool access is not enabled.
        # Here, we force default CUDA allocators and pre-allocate the memory.
        with wp.ScopedMempool("cuda:0", False), wp.ScopedMempool("cuda:1", False):
            # resources on GPU 0
            with wp.ScopedDevice("cuda:0"):
                stream0 = wp.get_stream()
                a0 = wp.zeros(N, dtype=float)
                b0 = wp.empty(N, dtype=float)
                c0 = wp.empty(N, dtype=float)

            # resources on GPU 1
            with wp.ScopedDevice("cuda:1"):
                stream1 = wp.get_stream()
                a1 = wp.zeros(N, dtype=float)

            # capture graph
            with wp.ScopedDevice("cuda:0"):
                # start recording
                wp.capture_begin(force_module_load=False)
                try:
                    with wp.ScopedDevice("cuda:1"):
                        # branch into stream1
                        wp.wait_stream(stream0)

                        wp.launch(inc, dim=N, inputs=[a1])

                    wp.launch(inc, dim=N, inputs=[a0])

                    # wait for stream1 to finish
                    wp.wait_stream(stream1)

                    # copy values from stream1
                    wp.copy(b0, a1)

                    # compute sum
                    wp.launch(sum, dim=N, inputs=[a0, b0, c0])
                finally:
                    # finish recording
                    g = wp.capture_end()

            # replay
            with wp.ScopedDevice("cuda:0"):
                num_iters = 10
                for _ in range(num_iters):
                    wp.capture_launch(g)

            # check results
            assert_np_equal(c0.numpy(), np.full(N, fill_value=2 * num_iters))

    def test_stream_new_del(self):
        # test the scenario in which a Stream is created but not initialized before gc
        instance = wp.Stream.__new__(wp.Stream)
        instance.__del__()

    def test_event_new_del(self):
        # test the scenario in which an Event is created but not initialized before gc
        instance = wp.Event.__new__(wp.Event)
        instance.__del__()


def test_stream_is_blocking(test, device):
    # Warp-created streams are always blocking (hardcoded at construction time, no native call)
    warp_stream = wp.Stream(device)
    test.assertTrue(warp_stream.is_blocking)

    # The default device stream is also blocking
    test.assertTrue(device.stream.is_blocking)

    # The null stream is also blocking
    test.assertTrue(device.null_stream.is_blocking)

    # When wrapping an external handle, is_blocking is lazily evaluated via the CUDA API.
    # Wrapping a known-blocking handle exercises this path and should still return True.
    wrapped = wp.Stream(device, cuda_stream=warp_stream.cuda_stream)
    test.assertIsNone(wrapped._is_blocking)  # not yet evaluated
    test.assertTrue(wrapped.is_blocking)  # triggers native query
    test.assertTrue(wrapped._is_blocking)  # now cached


add_function_test(TestStreams, "test_stream_set", test_stream_set, devices=devices)
add_function_test(TestStreams, "test_stream_arg_explicit_sync", test_stream_arg_explicit_sync, devices=devices)
add_function_test(TestStreams, "test_stream_scope_implicit_sync", test_stream_scope_implicit_sync, devices=devices)

add_function_test(TestStreams, "test_stream_arg_synchronize", test_stream_arg_synchronize, devices=devices)
add_function_test(TestStreams, "test_stream_arg_wait_event", test_stream_arg_wait_event, devices=devices)
add_function_test(TestStreams, "test_stream_arg_wait_stream", test_stream_arg_wait_stream, devices=devices)
add_function_test(TestStreams, "test_stream_scope_synchronize", test_stream_scope_synchronize, devices=devices)
add_function_test(TestStreams, "test_stream_scope_wait_event", test_stream_scope_wait_event, devices=devices)
add_function_test(TestStreams, "test_stream_scope_wait_stream", test_stream_scope_wait_stream, devices=devices)
add_function_test(TestStreams, "test_stream_priority_basics", test_stream_priority_basics, devices=devices)
add_function_test(TestStreams, "test_stream_priority_timings", test_stream_priority_timings, devices=devices)
add_function_test(TestStreams, "test_stream_event_is_complete", test_stream_event_is_complete, devices=devices)

add_function_test(TestStreams, "test_event_synchronize", test_event_synchronize, devices=devices)
add_function_test(TestStreams, "test_event_elapsed_time", test_event_elapsed_time, devices=devices)
add_function_test(TestStreams, "test_event_elapsed_time_graph", test_event_elapsed_time_graph, devices=devices)
add_function_test(TestStreams, "test_event_external", test_event_external, devices=devices)
add_function_test(TestStreams, "test_event_external_same_stream", test_event_external_same_stream, devices=devices)
add_function_test(TestStreams, "test_event_external_cross_stream", test_event_external_cross_stream, devices=devices)
add_function_test(
    TestStreams,
    "test_wait_stream_event_external_rerecord",
    test_wait_stream_event_external_rerecord,
    devices=devices,
)

add_function_test(TestStreams, "test_graph_destroy_during_capture", test_graph_destroy_during_capture, devices=devices)
add_function_test(
    TestStreams,
    "test_stream_free_waits_for_other_streams",
    test_stream_free_waits_for_other_streams,
    devices=get_selected_cuda_test_devices_with_mempool(),
)

add_function_test(TestStreams, "test_stream_synchronize_cpu", test_stream_synchronize_cpu, devices=None)
add_function_test(TestStreams, "test_synchronize_during_capture", test_synchronize_during_capture, devices=devices)
add_function_test(TestStreams, "test_stream_is_blocking", test_stream_is_blocking, devices=devices)
add_function_test(TestStreams, "test_readback_during_capture", test_readback_during_capture, devices=devices)
add_function_test(
    TestStreams, "test_legacy_stream_wait_during_capture", test_legacy_stream_wait_during_capture, devices=devices
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
