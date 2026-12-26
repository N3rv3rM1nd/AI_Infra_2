"""
双卡 EP=2 All-to-All 通信原语正确性与自动求导测试（Step 1）

运行方式（在项目根目录，先用 nvidia-smi 确认哪两张卡显存空闲，默认 1,2）：
    CUDA_VISIBLE_DEVICES=1,2 PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=2 tests/test_ep_comm.py
"""
from datetime import timedelta
import os
import torch
import torch.distributed as dist

from distributed.ep_comm import (
    EPAllToAllFunction, 
    build_ep_dispatch_meta,
    ep_combine,
    ep_dispatch
)

def _rank0_print(msg: str) -> None:
    if dist.get_rank() == 0:
        print(msg, flush=True)

def _make_static_mapping(num_experts: int, ep_size: int, device: torch.device):
    assert num_experts % ep_size == 0
    per_rank = num_experts // ep_size
    eids = torch.arange(num_experts, device=device, dtype=torch.int64)
    expert_to_rank = eids // per_rank
    global_to_local_eid = (eids % per_rank).to(torch.int32)
    return expert_to_rank, global_to_local_eid

def test_01_balanced_static_roundtrip(rank: int, world_size: int, 
                                      device: torch.device) -> None:
    E, T, K, H = 16, 16, 4, 64
    expert_to_rank, global_to_local_eid = _make_static_mapping(E, world_size, device)

    gen = torch.Generator(device=device).manual_seed(100 + rank)
    topk_ids = torch.randint(0, E, (T, K), generator=gen, 
                             device=device, dtype=torch.int32)
    x_slots = torch.randn((T * K, H), generator=gen, 
                          device=device, dtype=torch.bfloat16)

    meta = build_ep_dispatch_meta(topk_ids, expert_to_rank, global_to_local_eid)

    assert len(meta.send_splits) == world_size, (
        f"[rank {rank}] send_splits 长度应为 ep_size={world_size}，实际为 {len(meta.send_splits)}"
    )
    assert len(meta.recv_splits) == world_size, (
        f"[rank {rank}] recv_splits 长度应为 ep_size={world_size}，实际为 {len(meta.recv_splits)}"
    )
    assert sum(meta.send_splits) == T * K, (
        f"[rank {rank}] sum(send_splits)={sum(meta.send_splits)} != T*K={T * K}"
    )
    assert meta.total_recv == sum(meta.recv_splits), (
        f"[rank {rank}] total_recv={meta.total_recv} != sum(recv_splits)={sum(meta.recv_splits)}"
    )
    assert meta.recv_local_eids.dtype == torch.int32, (
        f"[rank {rank}] recv_local_eids.dtype 应为 int32，实际为 {meta.recv_local_eids.dtype}"
    )
    assert meta.recv_local_eids.shape == (meta.total_recv,)

    x_recv = ep_dispatch(x_slots, meta)
    assert x_recv.shape == (meta.total_recv, H)
    assert x_recv.dtype == x_slots.dtype

    x_back = ep_combine(x_recv, meta)
    assert x_back.shape == x_slots.shape
    assert torch.equal(x_back, x_slots), f"[rank {rank}] dispatch->combine 未位级还原"

    _rank0_print("[PASS] test_01_balanced_static_roundtrip")

def test_02_noncontiguous_eplb_mapping_and_remote_compute(
        rank: int, world_size: int, device: torch.device
) -> None:
    """模拟 EPLB 非连续映射（偶/奇交错归属 + 局部编号反序），验证路由与 recv_local_eids 逐槽位精准对应"""
    E_phy, T, K, H = 20, 24, 4, 48
    eids = torch.arange(E_phy, device=device, dtype=torch.int64)
    expert_to_rank = eids % world_size
    global_to_local_eid = torch.empty(E_phy, device=device, dtype=torch.int32)
    for r in range(world_size):
        idx = torch.nonzero(expert_to_rank == r, as_tuple=False).squeeze(-1)
        global_to_local_eid[idx] = torch.arange(
            idx.numel() - 1, -1, -1, device=device, dtype=torch.int32
        )

    gen = torch.Generator(device=device).manual_seed(200 + rank)
    topk_ids = torch.randint(0, E_phy, (T, K), generator=gen,
                             device=device, dtype=torch.int32)
    x_slots = torch.randn((T * K, H), generator=gen,
                          device=device, dtype=torch.float32)

    meta = build_ep_dispatch_meta(topk_ids, expert_to_rank, global_to_local_eid)
    x_recv = ep_dispatch(x_slots, meta)

    remote_scale = (rank * 32 + meta.recv_local_eids.to(torch.int64) + 1).to(x_recv.dtype).unsqueeze(-1)
    y_recv = x_recv * remote_scale
    y_out = ep_combine(y_recv, meta)

    flat_eid = topk_ids.reshape(-1).long()
    dst_r = expert_to_rank[flat_eid]
    dst_l = global_to_local_eid[flat_eid].long()
    expected_scale = (dst_r * 32 + dst_l + 1).to(x_slots.dtype).unsqueeze(-1)
    expected = x_slots * expected_scale

    assert torch.equal(y_out, expected), (
        f"[rank {rank}] 非连续映射远端计算与本地参考不一致，"
        f"max_diff={(y_out - expected).abs().max().item()}"
    )

    _rank0_print("[PASS] test_02_noncontiguous_eplb_mapping_and_remote_compute")

def test_03_extreme_skew_empty_rank_no_deadlock(
        rank: int, world_size: int, device: torch.device
) -> None:
    """全量路由仅落到 Rank 0：Rank 1 的 total_recv == 0，验证前向+反向无死锁、空张量安全"""
    E, T, K, H = 16, 12, 4, 32
    per_rank = E // world_size
    expert_to_rank, global_to_local_eid = _make_static_mapping(E, world_size, device)

    gen = torch.Generator(device=device).manual_seed(300 + rank)
    topk_ids = torch.randint(0, per_rank, (T, K), generator=gen, 
                             device=device, dtype=torch.int32)
    x_slots = torch.randn((T * K, H), generator=gen,
                          device=device, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn((T * K, H), generator=gen, 
                           device=device, dtype=torch.float32)

    meta = build_ep_dispatch_meta(topk_ids, expert_to_rank, global_to_local_eid)
    if rank == 0:
        assert meta.total_recv == world_size * T * K
    else:
        assert meta.total_recv == 0
        assert meta.recv_splits == [0] * world_size

    x_recv = ep_dispatch(x_slots, meta)
    assert x_recv.shape == (meta.total_recv, H)

    y_recv = x_recv * 3.0
    y_out = ep_combine(y_recv, meta)
    assert torch.equal(y_out.detach(), x_slots.detach() * 3.0)

    y_out.backward(grad_out)
    assert x_slots.grad is not None
    assert torch.equal(x_slots.grad, grad_out * 3.0)

    _rank0_print("[PASS] test_03_extreme_skew_empty_rank_no_deadlock")

def test_04_autograd_backward_parity_fp32_and_bf16(
    rank: int, world_size: int, device: torch.device
) -> None:
    """不对称 T（各卡 token 数不同）下的 FP32 / BF16 前反向梯度解析核对。"""
    E, K, H = 16, 4, 64
    T = 13 + 8 * rank  # rank 0: T=13, rank 1: T=21
    expert_to_rank, global_to_local_eid = _make_static_mapping(E, world_size, device)

    for dtype in (torch.float32, torch.bfloat16):
        gen = torch.Generator(device=device).manual_seed(400 + rank)
        topk_ids = torch.randint(0, E, (T, K), generator=gen, device=device, dtype=torch.int32)
        x_slots = torch.randn((T * K, H), generator=gen, device=device, dtype=dtype, requires_grad=True)
        grad_out = torch.randn((T * K, H), generator=gen, device=device, dtype=dtype)

        meta = build_ep_dispatch_meta(topk_ids, expert_to_rank, global_to_local_eid)
        x_recv = ep_dispatch(x_slots, meta)
        remote_scale = (rank * 7 + meta.recv_local_eids.to(torch.int64) + 1).to(dtype).unsqueeze(-1)
        y_recv = x_recv * remote_scale
        y_out = ep_combine(y_recv, meta)
        y_out.backward(grad_out)

        flat_eid = topk_ids.reshape(-1).long()
        dst_r = expert_to_rank[flat_eid]
        dst_l = global_to_local_eid[flat_eid].long()
        expected_scale = (dst_r * 7 + dst_l + 1).to(dtype).unsqueeze(-1)
        expected_grad = grad_out * expected_scale

        assert x_slots.grad is not None
        assert torch.equal(x_slots.grad, expected_grad), (
            f"[rank {rank}][{dtype}] 反向梯度不一致，"
            f"max_diff={(x_slots.grad - expected_grad).abs().max().item()}"
        )

    _rank0_print("[PASS] test_04_autograd_backward_parity_fp32_and_bf16")

def test_05_non_contiguous_input_and_grad(
        rank: int, world_size: int, device: torch.device
) -> None:
    """非连续输入张量与非连续上游梯度（覆盖 forward/backward 两侧 contiguous() 保护）"""
    E, T, K, H = 16, 10, 4, 32
    expert_to_rank, global_to_local_eid = _make_static_mapping(E, world_size, device)

    gen = torch.Generator(device=device).manual_seed(500 + rank)
    topk_ids = torch.randint(0, E, (T, K), generator=gen,
                             device=device, dtype=torch.int32)
    meta = build_ep_dispatch_meta(topk_ids, expert_to_rank, global_to_local_eid)

    x_base = torch.randn((H, T * K), generator=gen, 
                         device=device, dtype=torch.float32, requires_grad=True)
    x_nc = x_base.t()
    assert not x_nc.is_contiguous()

    x_recv = ep_dispatch(x_nc, meta)
    y_recv_nc = x_recv.t().contiguous().t()
    if meta.total_recv > 1:
        assert not y_recv_nc.is_contiguous()

    y_out = ep_combine(y_recv_nc, meta)
    g_nc = torch.randn((H, T * K), generator=gen,
                       device=device, dtype=torch.float32).t()
    assert not g_nc.is_contiguous()
    y_out.backward(g_nc)

    assert torch.equal(y_out.detach(), x_nc.detach())
    assert torch.equal(x_base.grad, g_nc.t())

    raw_base = torch.randn((H, T * K), generator=gen, 
                           device=device, dtype=torch.float32, requires_grad=True)
    raw_in = raw_base.t()
    assert not raw_in.is_contiguous()

    raw_out = EPAllToAllFunction.apply(raw_in, meta.send_splits, meta.recv_splits, None)
    raw_grad_nc = torch.randn((H, meta.total_recv), generator=gen,
                              device=device, dtype=torch.float32).t()
    if meta.total_recv > 1:
        assert not raw_grad_nc.is_contiguous()
    raw_out.backward(raw_grad_nc)

    expected_raw_grad = EPAllToAllFunction.apply(
        raw_grad_nc.contiguous(), meta.recv_splits, meta.send_splits, None
    )
    assert torch.equal(raw_base.grad, expected_raw_grad.t())

    _rank0_print("[PASS] test_05_non_contiguous_input_and_grad")

def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=30))
    try: 
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size >= 2, f"请至少使用 2 张 GPU 运行，当前 world_size={world_size}"
        _rank0_print(f"Running EP comm tests on world_size={world_size} ...")

        tests = [
            test_01_balanced_static_roundtrip,
            test_02_noncontiguous_eplb_mapping_and_remote_compute,
            test_03_extreme_skew_empty_rank_no_deadlock,
            test_04_autograd_backward_parity_fp32_and_bf16,
            test_05_non_contiguous_input_and_grad,
        ]
        for fn in tests:
            dist.barrier()
            fn(rank, world_size, device)
            dist.barrier()
        _rank0_print("ALL 5 EP COMM TESTS PASSED!")
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()