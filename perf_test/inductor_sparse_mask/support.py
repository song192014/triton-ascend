import json
import os
from pathlib import Path
from collections import defaultdict

def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(tmp, path)

def metadata(case):
    """Preserve prior six layouts, including segment boundaries and tail tiles."""
    import torch
    seq = case['seq']
    lengths = [sum(segment) for segment in case['data_lengths']]
    ids, offset = [], 0
    for length in lengths:
        ids.extend(offset + x // 128 for x in range(length))
        offset += (length + 127) // 128
    assert len(ids) == seq
    rows = (seq + 127) // 128
    logical_tiles = defaultdict(set)
    for token, logical in enumerate(ids):
        logical_tiles[logical].add(token // 128)
    ids = torch.tensor(ids + [-100] * (rows * 128 - seq), dtype=torch.int64)
    packed_list, kv_lists = [], []
    mask = case['mask']
    for row in range(rows):
        logicals = set(ids[row*128:min((row+1)*128,seq)].tolist())
        allowed = set(logicals)
        if mask == 'bd_neighbor':
            allowed.update(x+1 if x%4==1 else x-1 for x in logicals if x%4 in (1,3))
        candidates = set().union(*(logical_tiles[x] for x in allowed))
        if mask == 'bd_concat':
            # Cross visibility extends only 128 tokens beyond q, even across
            # short semantic blocks. Include all physical tiles in that span.
            candidates.update(range(row, min(rows,row+3)))
        accepted = []
        q = row*128 + torch.arange(128)[:,None]
        for krow in sorted(candidates):
            k = krow*128 + torch.arange(128)[None,:]
            qid, kid = ids[q], ids[k]
            same = qid == kid
            if mask == 'block_diag_causal': tile = same & (q>=k)
            elif mask == 'bd_concat': tile = (same & (q>=k)) | ((qid<kid)&(q>=k-128)&(q>0)&(k<seq-1))
            elif mask == 'bd_neighbor': tile = same | (((qid&3)==1)&(kid==qid+1)) | (((qid&3)==3)&(kid==qid-1))
            else: tile = same
            tile = tile & (q<seq) & (k<seq)
            if bool(tile.any()):
                accepted.append(krow)
                packed_list.append(tile)
        assert accepted
        kv_lists.append(accepted)
    packed = torch.stack(packed_list)
    visible = int(packed.sum())
    assert visible == case['work']['visible_pairs_per_head'], (visible,case['work'])
    kv_indices=torch.zeros((1,1,rows,rows),dtype=torch.int32)
    offsets=[]; cursor=0
    for row, keys in enumerate(kv_lists):
        offsets.append(cursor); cursor+=len(keys)
        kv_indices[0,0,row,:len(keys)]=torch.tensor(keys,dtype=torch.int32)
    tensors=dict(mask=packed,offsets=torch.tensor(offsets),kv_counts=torch.tensor(list(map(len,kv_lists))).reshape(1,1,rows),kv_indices=kv_indices)
    return tensors
