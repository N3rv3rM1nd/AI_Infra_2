import triton
import torch
import triton.language as tl

from cuda_weighted_sum.build import weighted_sum as w_s_cuda

DEVICE = triton.runtime.driver.active.get_active_torch_device()

'''
(ai-infra-2) (base) hejiarui@server25:~/AI_infra_2$ python triton_cuda_test/triton_weighted_sum.py 
T=     1 K=    8 H=  1024    torch.float32 | triton   0.0021 ms    17.3 GB/s | torch   0.0059 ms     6.2 GB/s
T=    64 K=    8 H=  1024    torch.float32 | triton   0.1201 ms    19.7 GB/s | torch   0.0087 ms   272.3 GB/s
T=  1024 K=    8 H=  1024    torch.float32 | triton   0.2590 ms   145.9 GB/s | torch   0.6788 ms    55.7 GB/s
Traceback (most recent call last):
  File "/data/hejiarui/AI_infra_2/triton_cuda_test/triton_weighted_sum.py", line 152, in <module>
    benchmark(T, K, H, dtype)
  File "/data/hejiarui/AI_infra_2/triton_cuda_test/triton_weighted_sum.py", line 128, in benchmark
    check_sum(z, weight, out)
  File "/data/hejiarui/AI_infra_2/triton_cuda_test/triton_weighted_sum.py", line 97, in check_sum
    torch.testing.assert_close(triton_out, torch_out, rtol=1e-5, atol=1e-6)
  File "/data/hejiarui/AI_infra_2/.venv/lib/python3.12/site-packages/torch/testing/_comparison.py", line 1631, in assert_close
    raise error_metas[0].to_error(msg)
AssertionError: Tensor-likes are not close!

Mismatched elements: 1 / 16777216 (0.0%)
Greatest absolute difference: 1.0814983397722244e-06 at index (5882, 1064) (up to 1e-06 allowed)
Greatest relative difference: 0.0002936768578365445 at index (5882, 1064) (up to 1e-05 allowed)


T=     1 K=    8 H=  1024    torch.float32 | triton   0.0347 ms     1.1 GB/s | torch   0.0321 ms     1.1 GB/s
T=    64 K=    8 H=  1024    torch.float32 | triton   0.0355 ms    66.6 GB/s | torch   0.0430 ms    54.9 GB/s
T=  1024 K=    8 H=  1024    torch.float32 | triton   0.1891 ms   199.8 GB/s | torch   0.6867 ms    55.0 GB/s
T=  8192 K=    8 H=  2048    torch.float32 | triton   2.9933 ms   201.9 GB/s | torch   8.2971 ms    72.8 GB/s
T=     1 K=    8 H=  1024   torch.bfloat16 | triton   0.0022 ms     8.5 GB/s | torch   0.0064 ms     2.9 GB/s
T=    64 K=    8 H=  1024   torch.bfloat16 | triton   0.0584 ms    20.2 GB/s | torch   0.0083 ms   141.8 GB/s
T=  1024 K=    8 H=  1024   torch.bfloat16 | triton   0.0633 ms   298.7 GB/s | torch   0.2950 ms    64.0 GB/s
T=  8192 K=    8 H=  2048   torch.bfloat16 | triton   1.8894 ms   159.9 GB/s | torch   5.8983 ms    51.2 GB/s
'''

@triton.jit
def weighted_sum_kernel(
    z_ptr, # [T][K][H]
    w_ptr, # [T][K]
    out_ptr,
    T, K, H,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    T_dir = tl.program_id(axis=0)
    H_dir = tl.program_id(axis=1)

    off_T = T_dir * BLOCK_T + tl.arange(0, BLOCK_T)
    off_H = H_dir * BLOCK_H + tl.arange(0, BLOCK_H)

    mask_T = off_T < T
    mask_H = off_H < H

    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)

    for k in range(0, K):
        # off_K = k + tl.arange(0, BLOCK_K)
        # mask_K = off_K < K

        # 防止整数上溢 这里一次性把所有维度Z放进tile会造成巨大的空间占用报错OutOfResources 超出hardware limit
        # z = tl.load(z_ptr + off_T[:, None, None].to(tl.int64) * K * H + off_K[None, :, None] * H + off_H[None, None, :], 
        #             mask=mask_T[:, None, None] & mask_K[None, :, None] & mask_H[None, None, :], other=0.0)
        # weight = tl.load(w_ptr + off_T[:, None] * K + off_K[None, :],
        #                 mask=mask_K[None, :] & mask_T[:, None], other=0.0)
        # acc += tl.sum(weight[:, :, None].to(tl.float32) * z.to(tl.float32), axis=1) # 防止乘法丢失精度
        z_k = tl.load(z_ptr + off_T[:, None].to(tl.int64) * K * H + k * H + off_H[None, :], # k索引蕴含在T维度中
                      mask=mask_T[:, None] & mask_H[None, :], other=0.0)
        w_k = tl.load(w_ptr + off_T * K + k,
                      mask=mask_T, other=0.0)
        acc += w_k[:, None].to(tl.float32) * z_k.to(tl.float32)

    tl.store(out_ptr + off_T[:, None] * H + off_H[None, :], acc, 
             mask=mask_H[None, :] & mask_T[:, None])

def weighted_sum(z: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    assert z.dim() == 3, f"expected z dim is 3, got {tuple(z.shape)}"
    assert weight.dim() == 2, f"expected weight dim is 2, got{tuple(weight.shape)}"
    assert z.shape[0] == weight.shape[0] and z.shape[1] == weight.shape[1], f"the shape of weight isn't align to z's..."
    assert z.device == weight.device, f"z isn't on the same device with weight..."
    
    T, K, H = z.shape
    assert out.shape == (T, H) and out.device == z.device and z.dtype == out.dtype, f"..."

    if not z.is_contiguous():
        z = z.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    if T == 0 or H == 0:
        return out
    if K == 0:
        out.zero_()
        return out

    BLOCK_H = min(256, triton.next_power_of_2(H))
    BLOCK_K = 1
    while BLOCK_K < 16 and BLOCK_K * BLOCK_H < 1024:
        BLOCK_K *= 2
    BLOCK_T = min(64, triton.next_power_of_2(T))

    grid = (
        triton.cdiv(T, BLOCK_T),
        triton.cdiv(H, BLOCK_H), # 规约的维度无需留网格
    )

    weighted_sum_kernel[grid](
        z, weight, out,
        T, K, H,
        BLOCK_T=BLOCK_T,
        BLOCK_H=BLOCK_H,
    )

    return out

def check_sum(z: torch.Tensor, weight: torch.Tensor, out: torch.Tensor):
    torch_out = torch.empty_like(out)
    triton_out = torch.empty_like(out)

    ref = (z.float() * weight.float()[:, :, None]).sum(dim=1).to(out.dtype)
    torch_out.copy_(ref)
    weighted_sum(z, weight, triton_out)

    if out.dtype == torch.float32:
        torch.testing.assert_close(triton_out, torch_out, rtol=1e-4, atol=1e-5)
    else:
        torch.testing.assert_close(triton_out, torch_out, rtol=2e-2, atol=2e-3)

def do_bench(fn, warmup: int = 10, rep: int = 100):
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

def benchmark(T: int, K: int, H: int, dtype: torch.dtype):
    if T == 0 or K == 0 or H == 0:
        print(f"skip empty: T={T} K={K} H={H}")
        return

    z = torch.randn((T, K, H), dtype=dtype, device=DEVICE)
    weight = torch.randn((T, K), dtype=dtype, device=DEVICE)
    out = torch.empty((T, H), dtype=dtype, device=DEVICE)

    nbytes = T * K * H * z.element_size() + T * K * weight.element_size() + T * H * out.element_size()

    check_sum(z, weight, out)

    triton_ms = do_bench(lambda: weighted_sum(z, weight, out))
    torch_ms = do_bench(lambda: torch.sum(z * weight[:, :, None], dim=1, out=out))
    cuda_ms = do_bench(lambda: w_s_cuda(z, weight, out))

    triton_gbps = nbytes / (triton_ms * 1e-3) / 1e9
    torch_gbps = nbytes / (torch_ms * 1e-3) / 1e9
    cuda_gbps = nbytes / (cuda_ms * 1e-3) / 1e9

    print(
        f"T={T:>6} K={K:>5} H={H:>6} {str(dtype):>16} | "
        f"triton {triton_ms:8.4f} ms {triton_gbps:7.1f} GB/s | "
        f"torch {torch_ms:8.4f} ms {torch_gbps:7.1f} GB/s |"
        f"cuda {cuda_ms:8.4f} ms {cuda_gbps:7.1f} GB/s"
    )

if __name__ == "__main__":
    torch.manual_seed(0)

    for dtype in (torch.float32, torch.bfloat16):
        for T, K, H in (
            (1, 8, 1024),
            (64, 8, 1024),
            (1024, 8, 1024),
            (8192, 8, 2048)
        ):
            benchmark(T, K, H, dtype)
