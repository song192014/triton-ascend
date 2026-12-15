import torch

def token_ids(case):
    ids=[];offset=0;boundaries=[];cursor=0
    for segment in case['data_lengths']:
        length=sum(segment)
        ids.extend(offset+i//128 for i in range(length))
        cursor+=length;boundaries.append(cursor)
        offset+=(length+127)//128
    assert len(ids)==case['seq']
    return torch.tensor(ids),boundaries

def exact_mask(case, ids, qi, ki):
    q=qi[:,None];k=ki[None,:];qid=ids[qi][:,None];kid=ids[ki][None,:]
    same=qid==kid
    if case['mask']=='block_diag_causal':return same & (q>=k)
    if case['mask']=='bd_concat':return (same & (q>=k)) | ((qid<kid)&(q>=k-128)&(q>0)&(k<case['seq']-1))
    if case['mask']=='bd_neighbor':return same | (((qid&3)==1)&(kid==qid+1)) | (((qid&3)==3)&(kid==qid-1))
    return same
