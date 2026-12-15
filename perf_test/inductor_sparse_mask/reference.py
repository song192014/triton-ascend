"""Complete CPU FP32 sparse attention reference with disk-backed accumulation.

Every Q block includes its complete outgoing neighborhood. dK/dV contributions
from every Q block and both grouped-query heads accumulate in FP32 on disk.
Inputs are shared by sequence length and seed across all three groups and masks.
"""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from oracle import exact_mask, token_ids
from support import save


def input_files(seq, directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'inputs.json'
    if manifest.exists():
        return json.loads(manifest.read_text())
    generator = torch.Generator().manual_seed(23)
    info = {}
    for name, heads in [('q', 16), ('k', 8), ('v', 8), ('do', 16)]:
        shape = (1, heads, seq, 128)
        size = int(np.prod(shape))
        path = directory / (name + '.bin')
        mapped = np.memmap(path.with_suffix('.tmp'), mode='w+', dtype='uint16', shape=(size,))
        for start in range(0, size, 1024 * 1024):
            chunk = torch.randn(min(size - start, 1024 * 1024), generator=generator, dtype=torch.bfloat16)
            mapped[start:start + chunk.numel()] = chunk.view(torch.uint16).numpy()
        mapped.flush()
        del mapped
        path.with_suffix('.tmp').replace(path)
        info[name] = dict(file=str(path), shape=shape, dtype='uint16', elements=size)
    save(manifest, info)
    return info


def mapped_inputs(info):
    return {name: np.memmap(row['file'], mode='r', dtype='uint16', shape=tuple(row['shape']))
            for name, row in info.items()}


def tensor_slice(mapped, indices):
    # NumPy advanced indexing moves axes. Take explicitly along sequence axis.
    values = np.take(mapped[0], indices, axis=1).copy()
    return torch.from_numpy(values).view(torch.bfloat16).float()


def build_reference(case, meta, info, directory):
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / 'reference.json'
    if done.exists():
        result = json.loads(done.read_text())
        assert result['case'] == case and result['input_files'] == info
        return result
    inputs = mapped_inputs(info)
    outputs, files = {}, {}
    seq = case['seq']
    for name, heads in [('Out',16), ('dQ',16), ('dK',8), ('dV',8)]:
        shape = (1, heads, seq, 128)
        path = directory / (name + '.fp32')
        outputs[name] = np.memmap(path, mode='w+', dtype='float32', shape=shape)
        outputs[name][:] = 0
        files[name] = dict(file=str(path), shape=shape, dtype='float32', elements=int(np.prod(shape)))
    ids, _ = token_ids(case)
    counts = meta['kv_counts'].flatten()
    indices = meta['kv_indices'][0,0]
    scale = 128 ** -.5
    started = time.time()
    for block, count in enumerate(counts.tolist()):
        qi = torch.arange(block * 128, min((block + 1) * 128, seq))
        blocks = indices[block, :count].tolist()
        ki = torch.tensor([i for b in blocks for i in range(b*128, min((b+1)*128, seq))])
        q = tensor_slice(inputs['q'], qi.numpy())
        k = tensor_slice(inputs['k'], ki.numpy()).repeat_interleave(2, dim=0)
        v = tensor_slice(inputs['v'], ki.numpy()).repeat_interleave(2, dim=0)
        do = tensor_slice(inputs['do'], qi.numpy())
        mask = exact_mask(case, ids, qi, ki)
        scores = torch.matmul(q, k.transpose(-1,-2)) * scale
        probability = scores.masked_fill(~mask[None], -torch.inf).softmax(-1)
        out = probability @ v
        dp = do @ v.transpose(-1,-2)
        ds = probability * (dp - (dp * probability).sum(-1, keepdim=True))
        dq = (ds @ k) * scale
        dk = ((ds.transpose(-1,-2) @ q) * scale).reshape(8,2,len(ki),128).sum(1)
        dv = (probability.transpose(-1,-2) @ do).reshape(8,2,len(ki),128).sum(1)
        outputs['Out'][0,:,block*128:block*128+len(qi)] = out.numpy()
        outputs['dQ'][0,:,block*128:block*128+len(qi)] = dq.numpy()
        # Add each contiguous KV tile explicitly, keeping head/sequence axes stable.
        offset = 0
        for kb in blocks:
            end = min((kb+1)*128, seq)
            width = end-kb*128
            outputs['dK'][0,:,kb*128:end] += dk[:,offset:offset+width].numpy()
            outputs['dV'][0,:,kb*128:end] += dv[:,offset:offset+width].numpy()
            offset += width
        if block % 32 == 0 or block + 1 == len(counts):
            save(directory/'progress.json', dict(pid=os.getpid(), completed_q_blocks=block+1,
                 total_q_blocks=len(counts), updated=time.time(), elapsed=time.time()-started))
    for mapped in outputs.values():
        mapped.flush()
    checks = {}
    if seq <= 4000:
        qi = torch.arange(seq)
        q, k, v = (tensor_slice(inputs[n], qi.numpy()).unsqueeze(0).requires_grad_() for n in ('q','k','v'))
        do = tensor_slice(inputs['do'], qi.numpy()).unsqueeze(0)
        dense = exact_mask(case, ids, qi, qi)
        out = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(2,1),
            v.repeat_interleave(2,1), attn_mask=dense[None,None], scale=scale)
        out.backward(do)
        for name, expected in [('Out',out),('dQ',q.grad),('dK',k.grad),('dV',v.grad)]:
            actual = torch.from_numpy(np.array(outputs[name]))
            torch.testing.assert_close(actual, expected.detach(), atol=1e-5, rtol=1e-4)
            checks[name] = dict(passed=True, max_abs=float((actual-expected.detach()).abs().max()))
    result = dict(case=case, input_files=info, files=files, full_sdpa_validation=checks,
                  coverage='all elements, all sparse neighborhoods, CPU FP32', elapsed=time.time()-started)
    save(done,result)
    return result


def compare_outputs(outputs, reference):
    checks = {}
    for name, tensor in outputs.items():
        row = reference['files'][name]
        expected = np.memmap(row['file'], mode='r', dtype='float32', shape=tuple(row['shape']))
        tolerance = .05 if name == 'Out' else .08
        maximum, mismatches = 0., 0
        for start in range(0,tensor.shape[2],4096):
            actual = tensor[:,:,start:start+4096].float().cpu()
            target = torch.from_numpy(np.array(expected[:,:,start:start+4096]))
            diff = (actual-target).abs()
            maximum = max(maximum, float(diff.max()))
            mismatches += int(((diff > tolerance+tolerance*target.abs()) | ~torch.isfinite(actual) | ~torch.isfinite(target)).sum())
        checks[name] = dict(passed=mismatches==0, max_abs=maximum, mismatches=mismatches,
                            elements=tensor.numel(), atol=tolerance, rtol=tolerance)
    return checks
