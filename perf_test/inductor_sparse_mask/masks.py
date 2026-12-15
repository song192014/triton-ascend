from types import SimpleNamespace
BLOCK_LEVEL_SIZE=128

def block_mask(meta, device):
    import torch
    rows = len(meta['offsets'])
    partial = [[] for _ in range(rows)]
    full = [[] for _ in range(rows)]
    for qr in range(rows):
        count = int(meta['kv_counts'][0,0,qr])
        for position in range(count):
            kr = int(meta['kv_indices'][0,0,qr,position])
            tile = meta['mask'][int(meta['offsets'][qr])+position]
            if bool(tile.all()):
                full[qr].append(kr)
            else:
                partial[qr].append(kr)
    mask = SimpleNamespace()
    for label, lists in [('kv',partial),('full_kv',full)]:
        indices = torch.zeros((1,1,rows,rows), dtype=torch.int32)
        for row, values in enumerate(lists):
            indices[0,0,row,:len(values)] = torch.tensor(values, dtype=torch.int32)
        setattr(mask, label+'_num_blocks', torch.tensor([len(x) for x in lists], dtype=torch.int32).reshape(1,1,rows).to(device))
        setattr(mask, label+'_indices', indices.to(device))
    return mask


def _in_block_mask_mod(problem):
    block_id = problem["block_id"]
    def mask_mod(b, h, q_idx, kv_idx):
        return block_id[q_idx] == block_id[kv_idx]
    return mask_mod

def _block_diag_causal_mask_mod(problem):
    """块对角因果: 仅同块内 q>=kv 可见, 跨块完全不可见。

    3 块时可视化呈 3x3 网格, 仅 3 个对角块的下三角被占据, 其余 6 块为空。
    需 total_s = N * BLOCK_LEVEL_SIZE 以对齐块边界 (如 3 块 => total_s=384)。
    """
    block_id = problem["block_id"]
    def mask_mod(b, h, q_idx, kv_idx):
        same_blk = block_id[q_idx] == block_id[kv_idx]
        return same_blk & (q_idx >= kv_idx)
    return mask_mod

def _bd_concat_mask_mod(problem):
    """Forward (prefill-decode) 场景 mask, 2x2 块网格可视化:

        kv块0列           kv块1列
    q块0: [对角线下三角]   [反向阶梯(最上一行/最右一列空)]
    q块1: [全空]          [对角线下三角]

    - 同块: 块内因果 q>=kv
    - q在前块, kv在后块 (q_blk < kv_blk): 反向阶梯可见
        * q 越大可见 kv 越多: q_idx >= kv_idx - block_size
        * 最上一行空: q_idx == 0 排除
        * 最右一列空: kv_idx == total_s-1 排除
    - q在后块, kv在前块 (q_blk > kv_blk): 不可见 (prefill 不见 decode)
    """
    block_id = problem["block_id"]
    block_size = int(problem.get("block_size", BLOCK_LEVEL_SIZE))
    total_s = int(problem["total_s"])

    def mask_mod(b, h, q_idx, kv_idx):
        q_blk = block_id[q_idx]
        kv_blk = block_id[kv_idx]
        same_blk = q_blk == kv_blk
        intra_causal = same_blk & (q_idx >= kv_idx)
        # 反向阶梯: q 在前块, kv 在后块, q 越大可见 kv 越多
        cross_forward = (q_blk < kv_blk) & (q_idx >= kv_idx - block_size)
        # 排除最上一行 (q==0) 和最右一列 (kv==total_s-1)
        edge_exclude = (q_idx > 0) & (kv_idx < total_s - 1)
        return intra_causal | (cross_forward & edge_exclude)
    return mask_mod

def _bd_neighbor_mask_mod(problem):
    """block_diffusion 变体: 对角块全满 + 偶数块行单侧一块邻居 (周期 4 交替)。

    块网格可视化 (X=对角全满块, R=右侧邻居块, L=左侧邻居块, .=空):
        块行(1-based): 1  2  3  4  5  6  7  8  9  10 11 12 ...
        kv块0列:      X  .  .  .  .  .  .  .  .  .  .  .
        kv块1列:      .  X  .  L  .  .  .  .  .  .  .  .
        kv块2列:      .  R  X  .  .  .  .  .  .  .  .  .
        kv块3列:      .  .  .  X  .  L  .  .  .  .  .  .
        kv块4列:      .  .  .  .  X  .  .  .  .  .  .  .
        kv块5列:      .  .  .  .  .  X  .  L  .  .  .  .
        ...

    规则 (q_blk/kv_blk 为 0-based 块 id):
        - 同块 (对角块): 全满可见 (非因果)
        - 第 2/6/10/... 块行 (q_blk % 4 == 1): 对角右侧一块 (kv_blk == q_blk + 1)
        - 第 4/8/12/... 块行 (q_blk % 4 == 3): 对角左侧一块 (kv_blk == q_blk - 1)
        - 其余块行: 仅对角块

    模 4 用 (q_blk & 3) 位运算实现 (NPU 惯例, 等价 % 4)。
    """
    block_id = problem["block_id"]
    def mask_mod(b, h, q_idx, kv_idx):
        q_blk = block_id[q_idx]
        kv_blk = block_id[kv_idx]
        same_blk = q_blk == kv_blk
        right_row = (q_blk & 3) == 1
        left_row = (q_blk & 3) == 3
        right = right_row & (kv_blk == q_blk + 1)
        left = left_row & (kv_blk == q_blk - 1)
        return same_blk | right | left
    return mask_mod
