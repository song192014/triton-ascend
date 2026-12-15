import inspect,json,os,re,shutil,statistics,time
from pathlib import Path
from decimal import Decimal
import torch
import torch_npu
import torch_npu._inductor
from torch_npu._inductor import config as npu_config
from torch.nn.attention.flex_attention import BlockMask,flex_attention
import masks
from oracle import token_ids
from support import save,metadata
from reference import input_files,build_reference,compare_outputs
from profile_io import read_tensor,capture as profile
def kernel_stage(name):
    # Official name shortening may retain only bwd_re, bwd_dk or bwd_ta.
    if 'reduce_dkdv' in name or 'dkdv_reduce' in name or re.search(r'bwd_re(?:duce)?_\d+$', name):
        return 'reduce'
    if 'fwd_main' in name or 'fwd_sparse' in name:
        return 'fwd'
    if 'bwd_dq' in name:
        return 'dq'
    if re.search(r'bwd_(?:dk(?:dv)?|ta\w*)_\d+$', name):
        return 'dkdv'
    return None


def serializable(value):
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def kernel_source_file(tuner):
    # Inductor can clear JITFunction.fn when returning an autotuner from a
    # compile worker. Some tuners also retain the generated module's filename.
    filename = getattr(tuner, 'filename', None)
    if filename and Path(filename).is_file():
        return Path(filename)
    fn = getattr(tuner.fn, 'fn', None)
    if inspect.isfunction(fn):
        path = Path(inspect.getfile(fn))
        if path.is_file():
            return path
    return None


class KernelCapture:
    def __init__(self, folder, replacements=None):
        self.folder = folder
        self.calls = []
        self.records = []
        self.enabled = False
        self.replacements = replacements or {}

    def __enter__(self):
        from torch_npu._inductor.runtime.triton_heuristics import NPUCachingAutotuner
        self.cls = NPUCachingAutotuner
        self.original = self.cls.run
        owner = self

        def run(autotuner, *args, stream, benchmark_run=False, **kwargs):
            autotuner = owner.replacements.get(id(autotuner), autotuner)
            if id(autotuner) in getattr(owner,'extra',{}):
                split,extra=owner.extra[id(autotuner)]
                args=(*args[:split],*extra,*args[split:])
            result = owner.original(autotuner, *args, stream=stream,
                                    benchmark_run=benchmark_run, **kwargs)
            stage = kernel_stage(autotuner.fn.__name__)
            if owner.enabled and not benchmark_run and stage:
                # Capture tensors on the same stream before the graph can recycle buffers.
                snapshot = []
                for tensor in args:
                    if isinstance(tensor,torch.Tensor):
                        copied = torch.empty_strided(tensor.shape,tensor.stride(),device=tensor.device,dtype=tensor.dtype)
                        copied.copy_(tensor.detach())
                        snapshot.append(copied)
                    else:
                        snapshot.append(tensor)
                owner.calls.append((autotuner, tuple(snapshot), dict(stream=stream, **kwargs), stage))
            return result

        self.cls.run = run
        return self

    def __exit__(self, *exc):
        self.cls.run = self.original

    def save(self):
        from scheduling import outer_schedule
        self.folder.mkdir(exist_ok=True)
        for index, (tuner, args, kwargs, stage) in enumerate(self.calls):
            stem = f'{index:02d}-{stage}'
            source = kernel_source_file(tuner)
            saved_source = self.folder / (stem + '.py')
            if source is not None:
                shutil.copy2(source, saved_source)
            launcher = tuner.best_launcher or tuner.launchers[0]
            binaries = [item.kernel for item in tuner.compile_results]
            binary = getattr(launcher, 'bin', None)
            if binary is None:
                matching = [item.kernel for item in tuner.compile_results if item.config == launcher.config]
                assert len(matching) == 1, (stage, len(matching), len(binaries))
                binary = matching[0]
            adapter = binary.asm.get('ttadapter', '')
            (self.folder / (stem + '.ttadapter')).write_text(adapter)
            metadata = binary.metadata._asdict()
            record = dict(stage=stage, function=tuner.fn.__name__, name=metadata['name'],
                          source=str(saved_source) if source is not None else None,
                          outer_requested=metadata.get('enable_outer_main_loop', False),
                          dynamic_cv=metadata.get('enable_dynamic_cv_pipeline'),
                          schedule=outer_schedule(adapter),
                          triton_meta=tuner.triton_meta, inductor_meta=tuner.inductor_meta,
                          argument_names=tuner.fn.arg_names,
                          arguments=[dict(shape=list(a.shape), stride=list(a.stride()), dtype=str(a.dtype))
                                     if hasattr(a, 'shape') else str(a) for a in args])
            self.records.append(serializable(record))
        (self.folder / 'kernels.json').write_text(json.dumps(self.records, indent=2, default=str))

    def replay(self, index):
        tuner, args, kwargs, stage = self.calls[index]
        return tuner.run(*args, **kwargs)


def reset_outputs(tuner,args,stage):
    if stage=='dkdv':
        for name in ('arg_DK','arg_DV'):
            args[tuner.fn.arg_names.index(name)].zero_()

def direct(cap,case,out,result,stages,peak,min_mhz,dies):
    ca=torch.randn(8*1024*1024,device='npu');cb=torch.randn_like(ca);cc=torch.empty_like(ca)
    for stage in stages:
        indices=[i for i,call in enumerate(cap.calls) if call[3]==stage or stage=='dkdv' and call[3]=='reduce']
        for i in indices:
            tuner,args,_,kind=cap.calls[i]
            outputs={'fwd':('out_ptr0','arg_LSE'),'dq':('arg_DQ',),'dkdv':('arg_DK','arg_DV')}.get(kind,())
            expected={n:args[tuner.fn.arg_names.index(n)].clone() for n in outputs if n in tuner.fn.arg_names}
            assert expected or kind=='reduce', (kind,tuner.fn.arg_names)
            reset_outputs(tuner,args,kind)
            cap.replay(i)
            for n,value in expected.items():
                actual=args[tuner.fn.arg_names.index(n)]
                torch.testing.assert_close(actual,value,rtol=.05 if stage=='fwd' else .08,atol=.05 if stage=='fwd' else .08,equal_nan=False)
            del expected
        result.setdefault('replay_checked',[]).append(stage)
        if stage=='dkdv':
            final,args,_,_=cap.calls[indices[-1]]
            dk=args[final.fn.arg_names.index('arg_DK')]
            dv=args[final.fn.arg_names.index('arg_DV')]
            assert dk.dtype==torch.float32 and dv.dtype==torch.float32
            from reference import compare_outputs
            import json
            ref=json.loads(Path(result['reference']).read_text())
            scaled=compare_outputs({'dK':dk*(128**-.5),'dV':dv},ref)
            assert all(v['passed'] for v in scaled.values()),scaled
            result['scaled_accumulator_precision']=scaled
        def action():
            for repeat in range(10):
                for i in indices:
                    t,args,kw,st=cap.calls[i]
                    reset_outputs(t,args,st)
                for _ in range(2):torch.add(ca,cb,out=cc)
                torch.npu.synchronize()
                for i in indices:
                    cap.replay(i)
                if stage=='dkdv':
                    torch.ops.aten.mul_.Scalar(dk,128**-.5)
                torch.npu.synchronize();time.sleep(.25)
        metrics=True
        rows,ev=profile(out/stage,action,metrics=metrics)
        names=[cap.records[i]['name'] for i in indices]
        rows.sort(key=lambda r:Decimal(r['Start Time(us)'].strip()))
        if stage=='dkdv':
            mul_names={r['Name'] for r in rows if 'mul' in r['Name'].lower() and r['Name'] not in names}
            assert len(mul_names)==1,[(r['Name']) for r in rows]
            names.extend(mul_names)
            checks=compare_outputs({'dK':dk,'dV':dv},ref)
            assert all(v['passed'] for v in checks.values()),checks
        vals=[[float(r['Duration(us)']) for r in rows if r['Name']==nm] for nm in names]
        assert vals and all(len(v)==10 for v in vals),[(n,len(v)) for n,v in zip(names,vals)]
        samples=[sum(v) for v in zip(*(x[5:] for x in vals))]
        result.setdefault('stages',{})[stage]=dict(us=samples,kernel_us={n:v[5:] for n,v in zip(names,vals)},median=statistics.median(samples),mfu_percent=case['work']['gflops'][stage]*1e5/(peak*statistics.median(samples)) if peak else None,profile=ev)
        if min_mhz:
            from profile_io import high_frequency_samples
            database, = ev['databases']
            hits = high_frequency_samples(database, names, min_mhz, dies)
            result['stages'][stage]['frequency_hits'] = hits
        save(out/'result.json',result)
        if stage!=stages[-1]:time.sleep(30)

def replace_kernels(cap,folder,target):
    from variants import transform,load
    repl={};extra={}
    for i,(t,args,kw,st) in enumerate(cap.calls):
        if st!=target:continue
        source = kernel_source_file(t)
        if source is None:
            reload_kernel = getattr(t, '_reload_kernel', None)
            if callable(reload_kernel):
                source = kernel_source_file(reload_kernel())
        if source is None:
            raise RuntimeError(f"theory/{st}: cannot locate the full generated Python module "
                               f"for {t.fn.__name__} (filename={getattr(t, 'filename', None)!r})")
        src = source.read_text(encoding='utf-8')
        new,extra_args=transform(src,t,args,st)
        path=folder/f'{st}_variant.py'
        path.write_text(new)
        alt=load(path,t.fn.__name__)
        repl[id(t)]=alt
        if extra_args:extra[id(alt)]=(len(t.fn.arg_names),extra_args)
    return repl,extra


def run(case,mode,stages,card,root,peak,min_mhz,dies):
    torch.npu.set_device(card)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    out=root/(mode+'-'+'-'.join(stages))
    out.mkdir()
    result=dict(case=case['id'],card=card,variants={})
    def phase(message):print(case['id'],message,flush=True)
    meta=metadata(case)
    packed_mask=masks.block_mask(meta,'npu')
    inputs=input_files(case['seq'],root/'inputs')
    reference=build_reference(case,meta,inputs,root/'reference')
    result['reference']=str(root/'reference/reference.json')
    ids, _ = token_ids(case)
    ids = torch.cat((ids, torch.full(((-case['seq']) % 128,), -100)))
    mask_mod = getattr(masks, '_'+case['mask']+'_mask_mod')(dict(block_id=ids.to('npu'),total_s=case['seq'],block_size=128))
    mask = BlockMask.from_kv_blocks(
        packed_mask.kv_num_blocks, packed_mask.kv_indices,
        packed_mask.full_kv_num_blocks, packed_mask.full_kv_indices,
        BLOCK_SIZE=128, mask_mod=mask_mod, seq_lengths=(case['seq'], case['seq']))
    q, k, v, do = (read_tensor(inputs[name]) for name in ('q', 'k', 'v', 'do'))
    for tensor in (q, k, v):
        tensor.requires_grad_(True)
    result['mode']=mode
    outer = mode == 'optimized'
    phase(mode + '/compile')
    torch._dynamo.reset()
    npu_config.flex_attention.enable_outer_main_loop = outer
    compiled = torch.compile(flex_attention, backend='inductor', fullgraph=True)
    output = compiled(q, k, v, block_mask=mask, enable_gqa=True)
    output.backward(do)
    torch.npu.synchronize()
    q.grad = k.grad = v.grad = None
    with KernelCapture(out / mode) as capture:
        capture.enabled = True
        output = compiled(q, k, v, block_mask=mask, enable_gqa=True)
        output.backward(do)
        torch.npu.synchronize()
        capture.enabled = False
    if mode=='theory':
        q.grad=k.grad=v.grad=None
        repl,extra=replace_kernels(capture,out,stages[0])
        with KernelCapture(out/'replacement',repl) as capture:
            capture.extra=extra
            capture.enabled=True
            output=compiled(q,k,v,block_mask=mask,enable_gqa=True)
            output.backward(do)
            torch.npu.synchronize()
            capture.enabled=False
    phase(mode + '/precision')
    checks = compare_outputs(dict(Out=output, dQ=q.grad, dK=k.grad, dV=v.grad), reference)
    assert all(check['passed'] for check in checks.values()), checks
    capture.save()
    assert {'fwd', 'dq', 'dkdv'} <= {r['stage'] for r in capture.records}, capture.records
    assert all(r['outer_requested']==outer for r in capture.records if r['stage'] in ('fwd','dq')),capture.records
    assert all(not r['outer_requested'] for r in capture.records if r['stage']=='dkdv'),capture.records
    if mode == 'optimized':
        fwd, = [k for k in capture.records if k['stage']=='fwd']
        if not fwd['dynamic_cv'] or not fwd['schedule']['generated']:
            raise RuntimeError("Optimized forward: compiler IR did not confirm the outer schedule")
    result['variants'][mode] = dict(precision=checks, kernels=capture.records)
    q.grad = k.grad = v.grad = None
    phase(mode + '/validated')
    direct(capture,case,out,result,stages,peak,min_mhz,dies)
    return result

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    request=json.loads((root/'request.json').read_text())
    print('Python:',sys.executable,'torch:',torch.__version__,torch.__file__,
          'torch_npu:',torch_npu.__version__,torch_npu.__file__,flush=True)
    run(root=root,**request)
