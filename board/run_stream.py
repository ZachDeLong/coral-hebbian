"""Run a compiled memory step over whole streams, on the board's NPU or in Torq's host simulator.

The state S never leaves the device between steps: each call's S_new buffer is the
next call's S. Needs only numpy and torq-runtime.

    python run_stream.py stream.npz step.vmfb read.vmfb out.npz [--hw astra_machina|sim] [--state bf16|int8]

stream.npz (all uint16, raw bf16 bits):  keys, values (B, T, d);  queries (B, d, n)
out.npz:  S (B, d, d);  before (B, T, d) = S k just before each write;  answers (B, d, n);  step_us (B, T)
With --state int8, S is int8 codes instead of bf16 bits.
"""

import argparse
import sys
import time
import types

import numpy as np

try:
    import ml_dtypes  # noqa: F401
except ImportError:
    # iree's extension looks these types up when it loads. The board image doesn't have
    # ml_dtypes, and bf16 only crosses this script as raw 16-bit patterns, so placeholders do.
    class _Placeholder(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return np.uint16 if name == "bfloat16" else np.uint8

    sys.modules["ml_dtypes"] = _Placeholder("ml_dtypes")

import iree.runtime as rt

BF16, INT8 = int(rt.HalElementType.BFLOAT_16), int(rt.HalElementType.INT_8)


class Program:
    def __init__(self, device, path, name):
        self.device = device
        instance = rt.VmInstance()
        self.module = rt.VmModule.copy_buffer(instance, open(path, "rb").read())
        self.context = rt.VmContext(instance, modules=[rt.create_hal_module(instance, device), self.module])
        self.fn = self.module.lookup_function(name)

    def __call__(self, *views):
        args, out = rt.VmVariantList(len(views)), rt.VmVariantList(2)
        for v in views:
            args.push_ref(v)
        self.context.invoke(self.fn, args, out)
        return [out.get_as_object(i, rt.HalBufferView) for i in range(out.size)]


def to_device(device, bits):
    return device.allocator.allocate_buffer_copy(
        memory_type=rt.MemoryType.DEVICE_LOCAL | rt.MemoryType.HOST_VISIBLE,
        allowed_usage=rt.BufferUsage.DEFAULT | rt.BufferUsage.MAPPING,
        device=device,
        buffer=np.ascontiguousarray(bits),
        element_type=INT8 if bits.dtype == np.int8 else BF16,
    )


def to_host(view, dtype=np.uint16):
    return view.map().asarray(view.shape, np.dtype(dtype)).copy()


def main():
    ap = argparse.ArgumentParser()
    for name in ("stream", "step", "read", "out"):
        ap.add_argument(name)
    ap.add_argument("--hw", default="astra_machina")
    ap.add_argument("--state", choices=("bf16", "int8"), default="bf16")
    ap.add_argument("--batches", type=int)
    ap.add_argument("--steps", type=int)
    a = ap.parse_args()

    rt.flags.parse_flags(f"--torq_hw_type={a.hw}")
    device = rt.get_device("torq")
    step, read = Program(device, a.step, "step"), Program(device, a.read, "read")

    z = np.load(a.stream)
    keys, values, queries = (z[n][: a.batches] for n in ("keys", "values", "queries"))
    keys, values = keys[:, : a.steps], values[:, : a.steps]
    assert keys.dtype == values.dtype == queries.dtype == np.uint16
    B, T, d = keys.shape
    state = np.int8 if a.state == "int8" else np.uint16
    S_out, before = np.empty((B, d, d), state), np.empty((B, T, d), np.uint16)
    answers, step_us = np.empty(queries.shape, np.uint16), np.empty((B, T), np.float32)
    for b in range(B):
        S = to_device(device, np.zeros((d, d), state))
        for t in range(T):
            t0 = time.perf_counter()
            p, S = step(S, to_device(device, keys[b, t, :, None]), to_device(device, values[b, t, :, None]))
            before[b, t] = to_host(p)[:, 0]
            step_us[b, t] = (time.perf_counter() - t0) * 1e6
        S_out[b] = to_host(S, state)
        answers[b] = to_host(read(S, to_device(device, queries[b]))[0])
    np.savez(a.out, S=S_out, before=before, answers=answers, step_us=step_us)
    print(f"{B} streams x {T} steps on {a.hw}: median {np.median(step_us):.0f} us/step, total {step_us.sum() / 1e6:.1f} s")


if __name__ == "__main__":
    main()
