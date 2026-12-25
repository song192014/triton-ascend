"""pytest plugin: capture the launch arguments of
``chunk_kda_fwd_kernel_intra_safe_gate_fused`` *before* the kernel runs.

The tensors are cloned to CPU at the moment the target launch is issued, i.e.
exactly the inputs the kernel is about to consume (q/k/g/beta/rstd/... plus the
scalar meta-parameters and the grid).  After the launch the reference Aqk/Akk
outputs are captured too, so the standalone harness can check numerics.

Run from the repo root:

    PYTHONPATH=kda_intra_standalone INTRA_DUMP=/home/y00653919/intra_bench_data/intra_kernel_inputs.pt \
        pytest tests/attention/test_kda_perf.py -k T16384 -p capture_intra_args

Feed the dumped file to ``kda_intra_standalone/bench_kda_intra_fused.py``.
"""
import inspect
import os

import torch
from triton.runtime.jit import JITFunction

OUT = os.environ.get(
    "INTRA_DUMP", "/home/y00653919/intra_bench_data/intra_kernel_inputs.pt"
)
TARGET = "chunk_kda_fwd_kernel_intra_safe_gate_fused"
OUTPUTS = ("Aqk", "Akk")

_orig_run = JITFunction.run
_done = False


def _snapshot(value):
    """Detach a value from the device stream (tensor -> CPU copy)."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    return value


def _run(self, *args, grid=None, warmup=False, **kwargs):
    global _done
    fn = getattr(self, "fn", None)
    name = getattr(fn, "__name__", "")
    if _done or warmup or fn is None or name != TARGET:
        return _orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)

    # From here on this is the first real launch of the target kernel.
    _done = True
    torch.npu.synchronize()

    # --- inputs, snapshotted BEFORE the kernel is launched -----------------
    # Every earlier kernel on the stream (l2norm, gate cumsum, ...) has
    # completed thanks to the synchronize above, so these are the final
    # pre-run values.
    saved_kwargs = {k: _snapshot(v) for k, v in kwargs.items()}
    saved_args = [_snapshot(a) for a in args]
    saved_grid = (tuple(grid) if grid is not None and not callable(grid) else grid)
    arg_names = list(getattr(self, "arg_names", []))
    kernel_file = inspect.getsourcefile(fn)
    kernel_line = inspect.getsourcelines(fn)[1]

    res = _orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
    torch.npu.synchronize()

    # --- reference outputs, captured after the launch ----------------------
    ref_outputs = {
        k: _snapshot(kwargs[k])
        for k in OUTPUTS
        if isinstance(kwargs.get(k), torch.Tensor)
    }

    payload = {
        "arg_names": arg_names,
        "kernel_file": kernel_file,
        "kernel_line": kernel_line,
        "grid": saved_grid,
        "positional_args": saved_args,
        "kwargs": saved_kwargs,
        "ref_outputs": ref_outputs,
        "device": str(torch.npu.current_device()),
        "device_name": torch.npu.get_device_name(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    torch.save(payload, OUT)
    print(f"\n[capture_intra_args] captured pre-run inputs -> {OUT}")
    for k, v in saved_kwargs.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: tensor {tuple(v.shape)} {v.dtype}")
        else:
            print(f"  {k}: {v!r}")
    print(f"  grid: {saved_grid}")
    return res


JITFunction.run = _run
