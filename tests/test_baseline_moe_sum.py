"""上游基线: vLLM 的 moe_sum 在隔离调用下是否位级稳定.

计划要求"先测基线, 若已有确定性则如实报告", 这里把它做成可重复的测试.

注意: moe_sum 的输入是"已经加权的槽输出"[T, K, H], 它只做 topk 维求和;
      与我们的 combine_tokens 不同, 我们的输入是 Zp[tk_pad, H] + pos + a.
"""
import pytest
import torch

HAS_CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="need CUDA")

ops = pytest.importorskip("vllm._custom_ops", reason="need vllm自定义算子")

DEV = torch.device("cuda")
REPEAT = 20

def make(T, K, H, skew=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, K, H, generator=g).to(DEV)
    if skew:
        scale = (10 ** torch.randn(T, K, generator=g)).to(DEV)
        x = x * scale[..., None]
    return x

@pytest.mark.parametrize("T,K,H", [(16, 2, 32), (256, 4, 128), (1028, 8, 256)],
                         ids=lambda v: str(v))
@pytest.mark.parametrize("skew", [False, True], ids=["even", "skew"])
def test_moe_sum_numeric(T, K, H, skew):
    """数值上等于沿topk维度求和 与重复性无关"""
    x = make(T, K, H, skew=skew)
    out = torch.empty(T, H, device=DEV)
    ops.moe_sum(x, out)
    ref = x.to(torch.float64).sum(dim=1)
    assert torch.allclose(out.to(torch.float64), ref,
                          atol=1e-4 * max(1.0, ref.abs().max().item()), rtol=1e-4)

@pytest.mark.parametrize("T, K, H", [(16, 2, 32), (256, 4, 128), (1024, 8, 256)],
                         ids=lambda v: str(v))
@pytest.mark.parametrize("skew", [False, True], ids=["even", "skew"])
def test_moe_sum_bitwise_repeat(T, K, H, skew):
    """
    重复运行的位级稳定性.
    """
    x = make(T, K, H, skew=skew)
    out = torch.empty(T, H, device=DEV)

    ops.moe_sum(x, out)
    torch.cuda.synchronize()
    base = out.clone()

    diff = 0
    for _ in range(REPEAT):
        ops.moe_sum(x, out)
        torch.cuda.synchronize()
        if not torch.equal(out, base):
            diff += 1
    assert diff == 0, f"配置 T={T} K={K} H={H} skew={skew}: {REPEAT}次中有{diff}次不同"