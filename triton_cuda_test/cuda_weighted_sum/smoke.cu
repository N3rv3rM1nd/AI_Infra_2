#include <torch/extension.h> //pytorch交互总入口
#include <ATen/cuda/CUDAContext.h> //访问CUDA Runtime时候的核心资源
#include <c10/cuda/CUDAGuard.h> //多卡下保证可复用 运行鲁棒性
#include <c10/cuda/CUDAException.h> //错误处理
#include <pybind11/detail/common.h>

// device代码 交给nvcc编译后在GPU上面运行
__global__ void add_one_kernel(
    const float* x,
    float* out,
    int64_t n
){
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; //防止索引整数上溢
    if (i < n) {
        out[i] = x[i] + 1.0f; //1.0默认double精度
    }
}
// host代码 交给g++编译后在CPU上面运行
torch::Tensor add_one(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA Tensor"); //Exception.h头文件
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    const at::cuda::CUDAGuard device_guard(x.device()); //在该guard生命周期内将cuda设备放在x.device上面

    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads); //向上取整计算出所需blocks triton.cdiv(n, threads)

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    add_one_kernel<<<blocks, threads, 0, stream>>>( // blockDim = num_warps * warp(32)
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        n
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK(); //检查配置信息 非阻塞检查
    return out;
}
// host代码 pybind11生成
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {    //将一个c++函数注册到python模块上面
    m.def("add_one", &add_one, "out = x + 1");
    // python调用侧的名字 绑定的c++函数指针 docstring
}