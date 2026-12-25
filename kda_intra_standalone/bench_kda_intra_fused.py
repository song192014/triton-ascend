#!/usr/bin/env python3
"""Standalone benchmark for chunk_kda_fwd_kernel_intra_safe_gate_fused.

Inputs are captured from the real end-to-end pytest run
(``pytest tests/attention/test_kda_perf.py -k T16384``) with the
``kda_intra_standalone/capture_intra_args.py`` pytest plugin; see that file for
the exact command.  All tensors are copied to the NPU before timing starts, so
the first compute kernel that reaches the device is the target kernel itself --
no l2norm / gate / transpose / randn kernels ahead of it.  Verification is on
by default: the profiler starts before any tensor is moved to the device, and
the script fails if the very first kernel row in kernel_details.csv is not the
target.  Pass ``--no-verify-first`` to skip that check.

Usage:
    python kda_intra_standalone/bench_kda_intra_fused.py --check
    python kda_intra_standalone/bench_kda_intra_fused.py --iters 50 --profile
"""
import argparse
import ast
import glob
import os
import statistics
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import torch_npu  # noqa: E402,F401
from triton_ascend_kernels.attention.fla.kda.chunk_intra import (  # noqa: E402
    chunk_kda_fwd_kernel_intra_safe_gate_fused as kernel,
)

DEFAULT_INPUTS = "/home/y00653919/intra_bench_data/intra_kernel_inputs.pt"
FALLBACK_INPUTS = "/tmp/opencode/intra_kernel_inputs.pt"
TARGET = "chunk_kda_fwd_kernel_intra_safe_gate_fused"


def resolve_inputs(path):
    if os.path.exists(path) or path != DEFAULT_INPUTS:
        return path
    return FALLBACK_INPUTS


def load_payload(path):
    if not os.path.exists(path):
        raise SystemExit(
            f"inputs not found: {path}\n"
            "capture them first with:\n"
            "  PYTHONPATH=kda_intra_standalone "
            f"INTRA_DUMP={DEFAULT_INPUTS} pytest "
            "tests/attention/test_kda_perf.py -k T16384 -p capture_intra_args"
        )
    return torch.load(path, map_location="cpu", weights_only=False)


def to_npu(v):
    """H2D copy only (no compute operator)."""
    if not isinstance(v, torch.Tensor):
        return v
    t = torch.empty(v.shape, dtype=v.dtype, device="npu")
    t.copy_(v)
    return t


def build_args(payload):
    """Return kwargs for the kernel launch; outputs are fresh NPU buffers."""
    kwargs = {}
    for k, v in payload["kwargs"].items():
        if k in ("Aqk", "Akk") and isinstance(v, torch.Tensor):
            # fully overwritten by the kernel, contents are never read
            kwargs[k] = torch.empty(v.shape, dtype=v.dtype, device="npu")
        elif isinstance(v, torch.Tensor):
            kwargs[k] = to_npu(v)
        else:
            kwargs[k] = v
    return kwargs


def describe(payload, kwargs):
    print("=" * 72)
    print("kernel :", os.path.basename(payload["kernel_file"]),
          f":{payload['kernel_line']}")
    print("grid   :", payload["grid"])
    print("device :", payload["device_name"])
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:15s} {str(tuple(v.shape)):22s} {v.dtype}")
        else:
            print(f"  {k:15s} {v!r}")
    print("=" * 72)


def bench(fn, warmup, iters):
    """Per-launch wall time in microseconds (npu Event.elapsed_time is in ms)."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.npu.synchronize()
    return [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]


def check_outputs(payload, kwargs):
    """Compare Aqk/Akk with the tensors produced by the real pytest run.

    The reference Aqk itself contains NaNs (the perf test does no numerics
    check), so compare the NaN mask and the finite elements separately.
    """
    ref = payload.get("ref_outputs") or {}
    if not ref:
        print("[check] no reference outputs in dump, skipped")
        return
    for name, cpu_ref in ref.items():
        got = kwargs[name].float().cpu()
        want = cpu_ref.float()
        want_nan = torch.isnan(want)
        got_nan = torch.isnan(got)
        mask_ok = bool((want_nan == got_nan).all().item())
        finite = ~want_nan
        diff = (got[finite] - want[finite]).abs()
        print(f"[check] {name}: nan_mask_match={mask_ok} "
              f"ref_nan={int(want_nan.sum())} got_nan={int(got_nan.sum())} "
              f"max_abs={diff.max().item():.3e} "
              f"mean_abs={diff.mean().item():.3e}")


def profile_once(kwargs, grid, out_dir):
    """Profile N launches; the first kernel_details row should be the target."""
    os.makedirs(out_dir, exist_ok=True)
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=experimental_config,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir),
    ) as prof:
        for _ in range(10):
            kernel[grid](**kwargs)
            torch.npu.synchronize()
            prof.step()
    torch.npu.synchronize()

    csvs = sorted(
        glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True),
        key=os.path.getmtime,
    )
    if not csvs:
        print("[profile] no kernel_details.csv produced")
        return
    import pandas as pd

    df = pd.read_csv(csvs[-1])
    dur = [c for c in df.columns if c.startswith("Duration")][0]
    print(f"[profile] {len(df)} kernel rows -> {csvs[-1]}")
    print("[profile] first 5 rows:")
    print(df[["Name", dur]].head(5).to_string(index=False))
    g = df.groupby("Name")[dur].agg(["count", "mean", "sum"]).sort_values("sum", ascending=False)
    print("[profile] per-kernel (us):")
    print(g.to_string())


def verify_first_kernel(payload, out_dir, opts=None):
    """Prove the target kernel is the first op that runs on the NPU.

    Profiling starts before the tensors are copied to the device, so any NPU
    task issued during setup would appear in kernel_details ahead of the
    launch.  Rows are sorted by start time and the first AI-core kernel is
    checked against the target name.
    """
    os.makedirs(out_dir, exist_ok=True)
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=experimental_config,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir),
    ) as prof:
        kwargs = build_args(payload)
        if opts:
            kwargs.update(opts)
        grid = tuple(payload["grid"])
        torch.npu.synchronize()
        kernel[grid](**kwargs)
        torch.npu.synchronize()
        prof.step()
    torch.npu.synchronize()

    csvs = sorted(
        glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True),
        key=os.path.getmtime,
    )
    if not csvs:
        print("[first-kernel] no kernel_details.csv produced")
        return False
    import pandas as pd

    df = pd.read_csv(csvs[-1]).sort_values("Start Time(us)").reset_index(drop=True)
    dur = [c for c in df.columns if c.startswith("Duration")][0]
    print("[first-kernel] timeline (start-time order):")
    print(df[["Task ID", "Name", "Accelerator Core", dur]].head(8).to_string(index=False))
    first_name = str(df.iloc[0]["Name"])
    ok = first_name == TARGET
    print(f"[first-kernel] first op on NPU = {first_name} -> "
          f"{'OK (is the target kernel)' if ok else 'MISMATCH'}")
    print(f"[first-kernel] target launches in trace: "
          f"{int((df['Name'] == TARGET).sum())}, total rows: {len(df)}")
    return ok


def _parse_opt(text):
    """Parse one ``K=V`` launch option, keeping strings without quotes."""
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise SystemExit(f"bad --opt {text!r}, expected K=V")
    try:
        value = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        pass
    return key, value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=DEFAULT_INPUTS,
                    help="payload captured by kda_intra_standalone/capture_intra_args.py")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--check", action="store_true",
                    help="compare Aqk/Akk against outputs captured from pytest")
    ap.add_argument("--verify-first", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="profile the cold setup+launch and assert the target kernel "
                         "is the first op that executes on the NPU (default: on)")
    ap.add_argument("--first-profile-dir", default="/tmp/opencode/intra_first_profile",
                    help="trace output directory for --verify-first")
    ap.add_argument("--profile", nargs="?", const="/tmp/opencode/intra_profile",
                    default=None, help="run torch_npu profiler and dump kernel_details")
    ap.add_argument("--opt", action="append", default=[], metavar="K=V",
                    help="extra kernel launch option, repeatable "
                         "(e.g. --opt enable_preload=True)")
    args = ap.parse_args()

    payload = load_payload(resolve_inputs(args.inputs))
    kwargs = build_args(payload)
    opts = dict(_parse_opt(text) for text in args.opt)
    if opts:
        print("[opts] " + "  ".join(f"{k}={v!r}" for k, v in sorted(opts.items())))
        kwargs.update(opts)
    grid = tuple(payload["grid"])
    describe(payload, kwargs)

    if args.verify_first:
        if not verify_first_kernel(payload, args.first_profile_dir, opts):
            raise SystemExit(
                "[first-kernel] FAILED: the target kernel is not the first op "
                "that executed on the NPU"
            )

    if args.check:
        # one launch to fill Aqk/Akk, then compare with the pytest reference
        kernel[grid](**kwargs)
        torch.npu.synchronize()
        check_outputs(payload, kwargs)
        torch.npu.synchronize()

    # make sure no pending H2D copy is still in flight when timing starts
    torch.npu.synchronize()

    def run():
        kernel[grid](**kwargs)

    times = bench(run, args.warmup, args.iters)
    med = statistics.median(times)
    print(f"iters={args.iters} warmup={args.warmup}")
    print(f"median {med:.2f} us   min {min(times):.2f} us   "
          f"max {max(times):.2f} us   mean {statistics.mean(times):.2f} us")

    if args.profile:
        profile_once(kwargs, grid, args.profile)


if __name__ == "__main__":
    main()
