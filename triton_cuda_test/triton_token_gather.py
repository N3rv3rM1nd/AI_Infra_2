import torch
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def gather_kernel(
    x_ptr,
    ids_ptr,
    out_ptr,
    M,
    N,
    H,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row_block = tl.program_id(axis=0)
    col_block = tl.program_id(axis=1)

    rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)

    mask_m = rows < M
    mask_h = cols < H

    src = tl.load(ids_ptr + rows, mask=mask_m, other=0)
    valid = mask_m & (src >= 0) & (src < N)

    x = tl.load(
        x_ptr + src[:, None] * H + cols[None, :],
        mask=valid[:, None] & mask_h[None, :],
        other=0.0,
    )

    tl.store(
        out_ptr + rows[:, None] * H + cols[None, :],
        x,
        mask=mask_m[:, None] & mask_h[None, :],
    )


def validate_ids(ids: torch.Tensor, N: int) -> None:
    if ids.numel() == 0:
        return
    lo = int(ids.min())
    hi = int(ids.max())
    if lo < 0 or hi >= N:
        raise ValueError(f"ids out of range [0, {N}): min={lo}, max={hi}")


def token_gather(
    x: torch.Tensor,
    ids,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    assert isinstance(x, torch.Tensor)
    assert x.dim() == 2, f"x must be [N,H], got {tuple(x.shape)}"

    if not x.is_contiguous():
        x = x.contiguous()

    if not isinstance(ids, torch.Tensor):
        ids = torch.as_tensor(ids, dtype=torch.int64, device=x.device)
    else:
        if ids.dtype not in (torch.int32, torch.int64):
            ids = ids.to(torch.int64)
        ids = ids.to(x.device)
        if not ids.is_contiguous():
            ids = ids.contiguous()

    assert ids.dim() == 1, f"ids must be 1D, got {tuple(ids.shape)}"

    N, H = x.shape
    M = ids.numel()

    if M == 0 or H == 0:
        return torch.empty((M, H), dtype=x.dtype, device=x.device)

    if out is None:
        out = torch.empty((M, H), dtype=x.dtype, device=x.device)
    else:
        assert out.shape == (M, H)
        assert out.dtype == x.dtype
        assert out.device == x.device

    BLOCK_H = min(256, triton.next_power_of_2(H))
    BLOCK_M = 1
    while BLOCK_M < 16 and BLOCK_M * BLOCK_H < 1024:
        BLOCK_M *= 2

    grid = (
        triton.cdiv(M, BLOCK_M),
        triton.cdiv(H, BLOCK_H),
    )
    gather_kernel[grid](
        x,
        ids,
        out,
        M,
        N,
        H,
        BLOCK_M=BLOCK_M,
        BLOCK_H=BLOCK_H,
    )
    return out


def check_gather(x: torch.Tensor, ids: torch.Tensor) -> None:
    validate_ids(ids, x.shape[0])
    got = token_gather(x, ids)
    ref = torch.index_select(x, 0, ids)
    assert torch.equal(got, ref), "gather mismatch"


def do_bench(fn, warmup: int = 10, rep: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(rep):
        fn()
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / rep


def benchmark(N: int, H: int, M: int, dtype: torch.dtype) -> None:
    if N == 0 or H == 0 or M == 0:
        print(f"N={N} H={H} M={M} {dtype}: skip empty")
        return

    x = torch.randn(N, H, device=DEVICE, dtype=dtype)
    ids = torch.randint(0, N, (M,), device=DEVICE, dtype=torch.int64)
    out = torch.empty((M, H), device=DEVICE, dtype=dtype)

    validate_ids(ids, N)

    ref = torch.index_select(x, 0, ids)
    got = token_gather(x, ids, out)
    assert torch.equal(got, ref), "gather mismatch"

    triton_ms = do_bench(lambda: token_gather(x, ids, out))
    torch_ms = do_bench(
        lambda: torch.index_select(x, 0, ids, out=out)
    )

    nbytes = 2 * M * H * x.element_size() + M * ids.element_size()
    triton_gbps = nbytes / (triton_ms * 1e-3) / 1e9
    torch_gbps = nbytes / (torch_ms * 1e-3) / 1e9

    print(
        f"N={N:>6} H={H:>5} M={M:>6} {str(dtype):>16} | "
        f"triton {triton_ms:8.4f} ms {triton_gbps:7.1f} GB/s | "
        f"torch {torch_ms:8.4f} ms {torch_gbps:7.1f} GB/s"
    )


if __name__ == "__main__":
    torch.manual_seed(0)

    # 小尺寸正确性
    for dtype in (torch.float32, torch.bfloat16):
        for N, H, M in ((16, 4, 8), (16, 13, 17), (16, 4, 0)):
            x = torch.randn(N, H, device=DEVICE, dtype=dtype)
            ids = torch.randint(0, N, (M,), device=DEVICE, dtype=torch.int64)
            check_gather(x, ids)

    # 大尺寸性能
    for dtype in (torch.float32, torch.bfloat16):
        for N, H, M in (
            (4096, 1024, 8192),
            (8192, 2048, 8192),
            (16384, 1024, 16384),
        ):
            benchmark(N, H, M, dtype)
