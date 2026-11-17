import triton
import torch
import triton.language as tl
import time

from collections.abc import Callable

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# 修改说明：
# 1. 每个 size 重新创建 out，避免 PyTorch 自动 resize 的 warning。
# 2. 拆出 add_out，Triton/Torch 都复用同一个 out，避免把 allocation 算进 kernel 时间。
# 3. 两边都用 CUDA Event，不用 host time.perf_counter 测 GPU kernel。
# 4. masked load 显式 other=0.0；size=0 直接返回，不 launch 0 block。
# 5. 旧版注释和旧版注释代码全部保留在下面。

@triton.jit # kernel[]索引语法操作会生成一个launcher 将python上的参数打包放到并执行GPU上面的kernel
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr, # 在编译的时候就传递给GPU
    # 用Jit内核缓存换：1、确定性分支（谨防变量声明成该变量导致反复jit内核编译成本上升）；
    # 2、让编译器提前做好常量折叠（*1024 VS 左移10位）；
    # 3、寄存器分配更准确；
):
    pid = tl.program_id(axis=0) # 调用内核前声明grid维度
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)  # 显式写 other，避免 masked lane 依赖默认值
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)

def add_out(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """写入预分配 out，避免把 allocation 混进 kernel 计时。"""
    assert x.shape == y.shape == out.shape
    assert x.device == DEVICE and y.device == DEVICE and out.device == DEVICE

    n_elements = out.numel()
    if n_elements == 0:
        return out

    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), ) # 多维网格
    add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024) # tl.constexpr需要关键字传入参数
    # triton.jit装饰器让这里的x, y自动获得pointer传入
    return out

def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x) # 和.new_empty()一样同步dtype、device 默认grad关闭，差别在是否保留内存布局上面
    return add_out(x, y, out)

# torch的加法也是先launch 不能用perf_counter记录会包含这部分时间
# def do_bench(x: torch.Tensor, y: torch.Tensor) -> tuple[float]:
#     for _ in range(10):
#         add(x, y)
#     torch.cuda.synchronize() # 等待warmup

#     start_event = torch.cuda.Event(enable_timing=True)
#     end_event = torch.cuda.Event(enable_timing=True)

#     start_event.record()
#     for _ in range(100):
#         add(x, y)
#     end_event.record()

#     torch.cuda.synchronize()
#     elapsed_ms_triton = start_event.elapsed_time(end_event) / 100

#     start = time.perf_counter()
#     for _ in range(100):
#         output = x + y
#     end = time.perf_counter()

#     elapsed_ms_torch = (end - start) * 10
#     return (elapsed_ms_triton, elapsed_ms_torch)

def do_bench(fn: Callable[[], object], warmup: int = 25, rep: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize() # 等待warmup

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(rep):
        fn()
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / rep

def benchmark(size: int, dtype: torch.dtype) -> None:
    x = torch.rand(size, device=DEVICE, dtype=dtype)
    y = torch.rand(size, device=DEVICE, dtype=dtype)

    # 每个 size 重新分配，避免之前 out 复用导致的 resize warning
    out = torch.empty_like(x)

    ref = x + y
    got = add_out(x, y, out)
    if dtype == torch.float32:
        assert torch.equal(got, ref), f"mismatch at size={size}"
    else:
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    if size == 0:
        print(f"SIZE {size} {dtype}: skip benchmark (empty tensor)")
        return

    triton_ms = do_bench(lambda: add_out(x, y, out))
    torch_ms = do_bench(lambda: torch.add(x, y, out=out))

    nbytes = 3 * size * x.element_size()
    triton_gbps = nbytes / (triton_ms * 1e-3) / 1e9
    torch_gbps = nbytes / (torch_ms * 1e-3) / 1e9

    print(
        f"SIZE {size:>9} {str(dtype):>16} | "
        f"triton {triton_ms:8.4f} ms {triton_gbps:7.1f} GB/s | "
        f"torch {torch_ms:8.4f} ms {torch_gbps:7.1f} GB/s"
    )

if __name__ == "__main__":
    torch.manual_seed(0)

    # 旧版注释保留：
    # size = 123 # size太小只有1个block在用，大部分SM闲置
    # x = torch.rand(size, device=DEVICE)
    # y = torch.rand(size, device=DEVICE)
    # output_torch = x + y
    # output_triton = add(x, y)
    # print(f"deltais"
    #       f"{torch.abs(output_torch - output_triton)}")
    # print("---------------------------------------------")

    # 旧版 out 复用代码保留：
    # out = torch.empty_like(x)
    # for size in [123, 1024, 1_000_000, 10_000_000]:
    #     x = torch.rand(size, device=DEVICE)
    #     y = torch.rand(size, device=DEVICE)
    #     triton_ms = do_bench(lambda: add(x, y))
    #     torch_ms = do_bench(lambda: torch.add(x, y, out=out))
    #     print(f"SIZE {size}\n"
    #         f"| triton averge: {triton_ms}"
    #         f"| torch averge: {torch_ms}")

    for dtype in (torch.float32, torch.bfloat16):
        for size in (0, 123, 1024, 1_000_000, 10_000_000):
            benchmark(size, dtype)
