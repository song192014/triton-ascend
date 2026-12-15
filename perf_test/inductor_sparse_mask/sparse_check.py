"""Inductor 稀疏 FlexAttention 自验证 (Ascend NPU/Linux)。
默认 block_diag_causal / 1000，比较 baseline、theory、optimized 的 fwd、dq、dkdv。
python sparse_check.py --device 0 --csv result.csv
python sparse_check.py --all --peak-tflops 378 --csv all.csv
--device 是当前进程可见设备的逻辑编号。峰值参数按目标设备 BF16 规格填写。
每项预热 5 次、计时 5 次，报告 kernel 时延中位数；长序列需要额外 CPU 内存和临时磁盘。
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
STAGES = ('fwd', 'dq', 'dkdv')
MODES = ('baseline', 'theory', 'optimized')


def main():
    cases = json.loads((HERE / 'cases.json').read_text())['cases']
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', type=int, default=0, help='logical NPU index (default 0)')
    p.add_argument('--mask', choices=sorted({c['mask'] for c in cases}), default='block_diag_causal')
    p.add_argument('--seq', type=int, choices=sorted({c['seq'] for c in cases}), default=1000)
    p.add_argument('--all', action='store_true', help='run all 24 mask/length combinations')
    p.add_argument('--stage', choices=STAGES, nargs='+', default=STAGES)
    p.add_argument('--mode', choices=MODES, nargs='+', default=MODES)
    p.add_argument('--peak-tflops', type=float, help='device BF16 peak TFLOP/s for MFU (default: omit MFU)')
    p.add_argument('--min-mhz', type=int, help='require at least one in-kernel frequency hit per group on every selected die')
    p.add_argument('--dies', nargs='+', type=int, default=[0,1], help='die IDs for --min-mhz (default 0 1)')
    p.add_argument('--csv', type=Path, default=Path('sparse_results.csv'), help='new CSV path')
    p.add_argument('--work-dir', type=Path, help='parent directory for temporary inputs, golden data and profiles')
    args = p.parse_args()
    if not __debug__: p.error('run without python -O or PYTHONOPTIMIZE')
    if args.min_mhz is not None and args.min_mhz <= 0: p.error('min-mhz must be positive')
    if args.peak_tflops is not None and not (math.isfinite(args.peak_tflops) and args.peak_tflops > 0):
        p.error('peak-tflops must be positive and finite')
    if len(set(args.mode)) != len(args.mode) or len(set(args.stage)) != len(args.stage):
        p.error('duplicate mode or stage')
    if args.work_dir: args.work_dir.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    selected = cases if args.all else [c for c in cases if c['mask']==args.mask and c['seq']==args.seq]
    with args.csv.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['mask','seq','logical_card','stage','mode','samples_us','median_us','mfu_percent','mfu_over_theory_percent','frequency_hits','Out_max_abs','dQ_max_abs','dK_max_abs','dV_max_abs'])
        for case in selected:
            with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
                root = Path(tmp).resolve()
                records = []
                for mode in args.mode:
                    groups = [[s] for s in args.stage] if mode == 'theory' else [args.stage]
                    for stages in groups:
                        request = dict(case=case,mode=mode,stages=list(stages),card=args.device,peak=args.peak_tflops,min_mhz=args.min_mhz,dies=args.dies)
                        (root/'request.json').write_text(json.dumps(request))
                        env = dict(os.environ)
                        for name in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'):
                            env[name] = str(root / 'cache' / mode / name.lower())
                        subprocess.run([sys.executable, str(HERE/'measure.py'),str(root)],env=env,check=True)
                        result = json.loads((root/(mode+'-'+'-'.join(stages))/'result.json').read_text())
                        for stage in stages:
                            records.append((stage,mode,result['stages'][stage],result['variants'][mode]['precision']))
                theory = {s:v['median'] for s,m,v,_ in records if m=='theory'}
                for s,m,v,precision in records:
                    ratio=100*theory[s]/v['median'] if s in theory else ''
                    writer.writerow([case['mask'],case['seq'],args.device,s,m,json.dumps(v['us']),v['median'],v['mfu_percent'],ratio,v.get('frequency_hits',''),*[precision[k]['max_abs'] for k in ('Out','dQ','dK','dV')]])
                    outcome = "FREQ_MISS" if v.get("frequency_hits") == 0 else "PASS"
                    print(f"{outcome} {case['id']} {m} {s}: {v['median']:.3f} us", flush=True)
                stream.flush()
                if any(v.get('frequency_hits') == 0 for _,_,v,_ in records):
                    raise SystemExit("Missing in-kernel frequency evidence; see CSV. Rerun this case on an idle card.")

if __name__=='__main__':
    main()
