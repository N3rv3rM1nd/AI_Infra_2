#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Dispatch.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

// Traceback (most recent call last):
//   File "/data/hejiarui/AI_infra_2/triton_cuda_test/cuda_weighted_sum/test_weighted_sum.py", line 19, in <module>
//     main()
//   File "/data/hejiarui/AI_infra_2/triton_cuda_test/cuda_weighted_sum/test_weighted_sum.py", line 14, in main
//     torch.testing.assert_close(out, ref)
//   File "/data/hejiarui/AI_infra_2/.venv/lib/python3.12/site-packages/torch/testing/_comparison.py", line 1631, in assert_close
//     raise error_metas[0].to_error(msg)
// AssertionError: Tensor-likes are not close!

// Mismatched elements: 523264 / 524288 (99.8%)
// Greatest absolute difference: 17.464996337890625 at index (262, 982) (up to 1e-05 allowed)
// Greatest relative difference: 1.0 at index (1, 0) (up to 1.3e-06 allowed)
// dim3的y维度默认是0，没有定义，导致只有第0行被计算，也就是1024个元素正确

template <typename scalar_t>
__device__ __forceinline__ float load_as_float(scalar_t v) { //仅在GPU上面 强制函数体内联展开到调用点 减少了函数调用开销（0封装）
    return static_cast<float>(v);
}

template <typename scalar_t>
__device__ __forceinline__ void store_from_float(scalar_t* p, float v) {
    *p = static_cast<scalar_t>(v);
}

template <typename scalar_t> //声明一个类型参数，由编译器替换成具体类型便于不同精度数据传入
__global__ void weighted_sum_kernel(
    // const float* z, //[T][K][H]
    // const float* weights, //[T][K]
    // float* out, //[T][H]
    const scalar_t* z, //不写死精度兼容上游
    const scalar_t* weights,
    scalar_t* out,
    int64_t T, int64_t K, int64_t H
){
    int64_t h = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    int64_t t = (int64_t)blockDim.y * blockIdx.y + threadIdx.y;

    if (h >= H || t >= T) return;

    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        float w = load_as_float(weights[t * K + k]);
        float v = load_as_float(z[(t * K + k) * H + h]); //coalesced
        acc += w * v;
    }

    store_from_float(out + t * H + h, acc);
}

torch::Tensor weighted_sum(torch::Tensor z, torch::Tensor weights, torch::Tensor out) {
    TORCH_CHECK(z.is_cuda(), "z must be a CUDA tensor, got ", z.device());
    TORCH_CHECK(weights.is_cuda(), "weights must be a CUDA tensor");
    TORCH_CHECK(z.device() == weights.device(),
                "z and weights must be on the same device");
    TORCH_CHECK(z.dim() == 3, "z must be a 3D tensor [T][K][H]");
    TORCH_CHECK(weights.dim() == 2, "weights must be a 2D tensor [T][K]");
    
    const int64_t T = z.size(0);
    const int64_t K = z.size(1);
    const int64_t H = z.size(2);

    TORCH_CHECK(weights.size(0) == T, "dim T mismath");
    TORCH_CHECK(weights.size(1) == K, "dim K mismath");
    TORCH_CHECK(
        z.scalar_type() == at::kFloat || z.scalar_type() == at::kBFloat16,
        "z must be float32 or bfloat16"
    );
    TORCH_CHECK(
        weights.scalar_type() == z.scalar_type(),
        "weights dtype must match z dtype"
    );
    TORCH_CHECK(z.is_contiguous(), "z must be contiguous");
    TORCH_CHECK(weights.is_contiguous(), "weights must be contiguous");

    const at::cuda::CUDAGuard guard_device(z.device());
    if (!out.defined()) {
        out = torch::empty({T, H}, z.options()); //options包括dtype、device、layout、requires_grad
    } else {
        TORCH_CHECK(out.is_cuda(), "out must be a CUDA tensor");
        TORCH_CHECK(out.device() == z.device(), "out must be on the same device as z");
        TORCH_CHECK(out.scalar_type() == z.scalar_type(), "out dtype must match z dtype");
        TORCH_CHECK(
            out.dim() == 2 && out.size(0) == T && out.size(1) == H,
            "out must have shape [T, H]"
        );
        TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    }

    if (T == 0 || H == 0) {
        return out;
    }
    // const int threadsx = 256;
    // const int blocks = static_cast<int>((T * H + threads - 1) / threads);
    const int bx = 64;
    const int by = 8;
    dim3 block(bx, by);
    dim3 grid(
        static_cast<int>((H + bx - 1) / bx),
        static_cast<int>((T + by - 1) / by)
    );


    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // 算子传入数据精度不同时候该怎么处理 输出按输入dtype处理 内部计算精度单独管理
    // AT_DISPATCH_FLOATING_TYPES_AND2在float和double以外额外支持2种精度 用于在编译时就将模板函数的精度类型确认下来
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, z.scalar_type(), "weighted_sum", [&] {
        weighted_sum_kernel<<<grid, block, 0, stream>>>(
            z.data_ptr<scalar_t>(),
            weights.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(),
            T, K, H);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "weighted_sum",
        &weighted_sum,
        "z * weights",
        py::arg("z"),
        py::arg("weights"),
        py::arg("out")
    );
}