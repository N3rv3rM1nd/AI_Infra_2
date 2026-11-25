"""组合测试: organize_tokens 与 combine_tokens 拼起来是否正确.

与 test_combine_kernel.py 的分工:
  - 那里用随机 Zp 测 combine 自己
  - 这里 Zp 必须由 pos 或由 Xp 派生, 才能验证两段的约定一致

两个造 Zp 的替身:
  1) scatter: Zp[pos] = z      只验证 pos 与 combine 的配合
  2) linear : Zp = Xp @ W      逐行线性保序, 连 K3 的行搬运一起验证
"""

import pytest
import torch

from ops.triton.combine import combine_tokens
from ops.triton.pipeline import GpuLayout, organize_tokens
from reference.naive_combine import naive_combine

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="需要CUDA")

DEV = torch.device("cuda")
E, B, K = 8, 4, 2
ATOL = 1e-5


def rand_eid(T, E=E, K=K, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = [torch.randperm(E, generator=g)[:K] for _ in range(T)]
    return torch.stack(rows).to(DEV)


def rand_X(T, H, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, H, generator=g).to(DEV)


def rand_a(T, K=K, seed=2):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(T, K, generator=g).to(DEV)


def check_layout_contract(gl, a, T):
    """两段共用的形状约定; 每个用例开头都调一次."""
    tkp = int(gl.tk_pad.item())
    assert isinstance(gl, GpuLayout)
    assert gl.pos.shape == a.shape == (T, K)
    assert gl.pos.numel() == T * K
    assert gl.perm.numel() >= tkp
    assert int(gl.pos.max()) < gl.perm.numel(), "pos超出Zp的行数"
    assert int(gl.pos.min()) >= 0


def build_zp_from_logical(z, gl: GpuLayout):
    """用 gl.pos 把逻辑视图 z[T,K,H] 摊到物理行, 返回 Zp[capacity, H].

    T*K 次 Python 循环在这里是几毫秒级, 但用一次高级索引写法更短也更快;
    Zp 按 capacity 分配, 与专家后端的输出形状保持一致.
    """
    T, K, H = z.shape
    n_rows = gl.perm.numel()
    Zp = torch.zeros((n_rows, H), dtype=z.dtype, device=z.device)
    Zp[gl.pos.long()] = z
    assert torch.equal(Zp[gl.pos.long()], z), "逻辑视图和物理行不对应"
    return Zp


# ---------------------------------------------------------------- 1. pos 与 combine
def test_pos_composition():
    """验证 pos 与 combine 的配合, 不涉及 K3."""
    T, H = 16, 32
    eid = rand_eid(T)
    X = rand_X(T, H)
    a = rand_a(T)

    gl, _ = organize_tokens(eid, X, B, E)
    check_layout_contract(gl, a, T)

    g = torch.Generator().manual_seed(3)
    z = torch.randn((T, K, H), generator=g).to(DEV)
    Zp = build_zp_from_logical(z, gl)
    Y = combine_tokens(Zp, gl.pos, a)

    ref = torch.tensor(naive_combine(a.cpu().tolist(), z.cpu().tolist()),
                       dtype=torch.float64, device=DEV)
    assert Y.shape == (T, H) and Y.dtype == Zp.dtype
    assert torch.allclose(Y.to(torch.float64), ref, atol=ATOL, rtol=0), \
        "与naive_combine不一致"


# ---------------------------------------------------------------- 2. 五段全链
def test_end_to_end_linear():
    """K1 -> K2 -> K4 -> K3 -> combine, 用逐行线性替身.

    每个槽的专家输出都是 X[t] @ W, 与 j 无关, 所以
      y[t] = (X @ W)[t] * sum_j a[t,j]
    这条期望值不依赖 pos, 与实现独立.
    """
    T, H, Bx, Ex = 32, 64, 8, 16
    eid = rand_eid(T, E=Ex)
    X = rand_X(T, H)
    a = rand_a(T)

    gl, Xp = organize_tokens(eid, X, Bx, Ex)
    check_layout_contract(gl, a, T)

    # generator默认cpu 更好的处理generator放在device上面
    W = torch.randn((H, H), generator=torch.Generator().manual_seed(4)).to(DEV) * 0.02
    Zp = Xp @ W
    Y = combine_tokens(Zp, gl.pos, a)

    xw = (X.to(torch.float64) @ W.to(torch.float64))
    ref = xw * a.to(torch.float64).sum(dim=1, keepdim=True)
    assert torch.allclose(Y.to(torch.float64), ref, atol=ATOL, rtol=0), \
        "五段全链与线性期望不一致"

    # one-hot 权重: 只剩 j=0 的贡献, 应精确等于 X @ W
    a1 = torch.zeros_like(a)
    a1[:, 0] = 1.0
    Y1 = combine_tokens(Zp, gl.pos, a1)
    assert torch.allclose(Y1.to(torch.float64), xw, atol=ATOL, rtol=0), \
        "one-hot权重下应等于X@W"


# ---------------------------------------------------------------- 3. 层级行序不变
def test_chain_row_permutation():
    """行序改变后按 token id 还原, Y 应位级相等."""
    T, H = 48, 32
    eid = rand_eid(T)
    X = rand_X(T, H)
    a = rand_a(T)
    g = torch.Generator().manual_seed(5)
    z = torch.randn((T, K, H), generator=g).to(DEV)

    gl1, _ = organize_tokens(eid, X, B, E)
    Y1 = combine_tokens(build_zp_from_logical(z, gl1), gl1.pos, a)

    order = torch.randperm(T, generator=torch.Generator().manual_seed(6)).to(DEV)
    eid2, X2, a2, z2 = eid[order], X[order], a[order], z[order]

    gl2, _ = organize_tokens(eid2, X2, B, E)
    Y2 = combine_tokens(build_zp_from_logical(z2, gl2), gl2.pos, a2)

    assert torch.equal(Y2, Y1[order]), "行序改变后按token id还原不一致"


# ---------------------------------------------------------------- 4. 层级 batch 同伴
def test_chain_batch_companion():
    """batch 同伴改变负载分布, 目标 token 的输出必须位级不变.

    与 test_chain_row_permutation 的区别:
      那条只打乱行序, counts/offsets 的分布不变;
      这条把同伴 token 压在专家 0/1 上, 使 c_e 变大、offsets 整体后移、tk_pad 变化.
    """
    T_hot, T_extra, H = 32, 96, 32

    eid_hot = rand_eid(T_hot, seed=11)
    eid_extra = torch.tensor([[0, 1]], dtype=torch.long, device=DEV).repeat(T_extra, 1)

    X_hot = rand_X(T_hot, H, seed=12)
    X_extra = rand_X(T_extra, H, seed=13)
    a_hot = rand_a(T_hot, seed=14)
    a_extra = rand_a(T_extra, seed=15)

    g = torch.Generator().manual_seed(16)
    z_hot = torch.randn((T_hot, K, H), generator=g).to(DEV)
    z_extra = torch.randn((T_extra, K, H), generator=g).to(DEV)

    gl_b, _ = organize_tokens(eid_hot, X_hot, B, E)
    Y_b = combine_tokens(build_zp_from_logical(z_hot, gl_b), gl_b.pos, a_hot)

    eid_c = torch.cat([eid_extra, eid_hot], dim=0)
    X_c = torch.cat([X_extra, X_hot], dim=0)
    a_c = torch.cat([a_extra, a_hot], dim=0)
    z_c = torch.cat([z_extra, z_hot], dim=0)

    gl_c, _ = organize_tokens(eid_c, X_c, B, E)
    Y_c = combine_tokens(build_zp_from_logical(z_c, gl_c), gl_c.pos, a_c)

    assert int(gl_c.tk_pad) > int(gl_b.tk_pad), "同伴没有改变tk_pad, 构造无效"
    assert not torch.equal(gl_c.counts, gl_b.counts), "同伴没有改变counts, 构造无效"
    assert not torch.equal(gl_c.pos[T_extra:], gl_b.pos), "pos没有平移, 同伴没影响布局"
    assert torch.equal(Y_c[T_extra:], Y_b), "batch同伴改变了目标token的输出"
