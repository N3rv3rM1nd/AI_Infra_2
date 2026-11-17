from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
'''
_ext = load( # 将cuda算子编译成一个可import的模块 不会自动生成PYBIND11_MODULE 需要在.cu中写上
    name="cuda_smoke_ext", # 模块名 通过这个来复用缓存的.so文件
    sources=[str(HERE / "smoke.cu")],
    extra_cuda_cflags=["-O3"], # nvcc额外参数
    verbose=True, # 打开编译日志
    
)

nvcc fatal   : Unknown option '-03'
ninja: build stopped: subcommand failed.


[1/2] /data/hejiarui/cuda-12.9/bin/nvcc -MD -MF smoke.cuda.o.d -DTORCH_EXTENSION_NAME=cuda_smoke_ext -DTORCH_API_INCLUDE_EXTENSION_H -isystem /data/hejiarui/AI_infra_2/.venv/lib/python3.12/site-packages/torch/include -isystem /data/hejiarui/AI_infra_2/.venv/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /data/hejiarui/cuda-12.9/include -isystem /home/hejiarui/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/include/python3.12 -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -gencode=arch=compute_86,code=sm_86 --compiler-options '-fPIC' -O3 -std=c++20 -c /data/hejiarui/AI_infra_2/triton_cuda_test/cuda_weighted_sum/smoke.cu -o smoke.cuda.o 
[2/2] c++ smoke.cuda.o -shared -L/data/hejiarui/AI_infra_2/.venv/lib/python3.12/site-packages/torch/lib -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch -ltorch_python -L/data/hejiarui/cuda-12.9/lib64 -lcudart -o cuda_smoke_ext.so


add_one = _ext.add_one
'''
_ext = load(
    name="cuda_weighted_sum",
    sources=[str(HERE / "weighted_sum.cu")],
    extra_cflags=["-O3"],
    verbose=True
)

def weighted_sum(z, weights, out=None):
    if out is None:
        out = torch.empty(
            (z.shape[0], z.shape[2]),
            dtype=z.dtype,
            device=z.device,
        )
    return _ext.weighted_sum(z, weights, out)
