#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <cuda_runtime.h>

#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])

// [1]  Block Tile: 一个16x16的block处理C上大小为128X128的一个目标块
// [2] Thread Tile: 每个thread负责计算TM*TN(8*8)个元素，增加计算密度
// [3]      K Tile: 将K分块，每块BK大小，迭代(K+BK-1/BK)次，
//                  每次计算TM*TN个元素各自的部分乘累加
// [4]   Vectorize: 减少load和store指令，使用half2
template <const int BM = 128, const int BN = 128, const int BK = 8,
            const int TM = 8, const int TN = 8>
__global__ void hgemm_t_8x8_sliced_k_f16x4_kernel(
    half* a, half* b, half* c, int M, int N, int K
) {
    //记录block的索引信息
    int bx = blockIdx.x; // N
    int by = blockIdx.y; // M
    //记录thread的索引信息
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    //计算出thread在block内的一维索引 由此算出分配的计算部分
    int tid = ty * blockDim.x + tx;
    __shared__ half s_a[BM][BK], s_b[BK][BN];

    //计算shared memory中的索引 将计算要用的值传输进shared memory
    int load_smem_a_m = tid / 2; // 16*16一个block要处理的元素数量，8*8一个thread处理的元素数量 
    // 一个线程处理四个元素，尽可能地址相邻按照行优先(一行八个元素)这里应该处理行上相邻四个元素
    int load_smem_a_k = tid % 2 * 4; // [128][8]
    int load_smem_b_n = tid / 32; // [8][128]
    int load_smem_b_k = tid % 32 * 4;

    //计算global memory中的索引 将计算要用的值传输进shared memory
    int load_gmem_a_m = by * BM + load_smem_a_m;
    int load_gmem_b_n = bx * BN + load_smem_b_n;
    if (load_gmem_a_m >= M || load_gmem_b_n >= N) return;

    half r_c[TM][TN] = {__float2half(0.0f)};
    //K分块成BK进行操作
    for (int bk = 0; bk < (K + BK - 1) / BK; ++bk) {
        //存储进shared memory
        int load_gmem_a_k = bk * BK + load_smem_a_k; // a[M][K] -> n * a_sliced[M][bk]
        int load_gmem_a_addr = load_gmem_a_m * K + load_gmem_a_k;  // global一维访存转换地址
        HALF2(s_a[load_smem_a_m][load_smem_a_k + 2]) = HALF2(a[load_gmem_a_addr + 2]);
        HALF2(s_a[load_smem_a_m][load_smem_a_k + 2]) = HALF2(a[load_gmem_a_addr + 2]);
        int load_gmem_b_k = bk * BK + load_smem_b_k;
        int load_gmem_b_addr = load_gmem_b_k * N + load_gmem_b_n; //保持按照行优先访问
        HALF2(s_b[load_smem_b_k][load_smem_b_n + 0]) = HALF2(b[load_gmem_b_addr + 0]);
        HALF2(s_b[load_smem_b_k][load_smem_b_n + 2]) = HALF2(b[load_gmem_b_addr + 2]);
        __syncthreads();
        
        //计算并存储到r_c[TM][TN] 一个block内
#pragma unroll //展开循环体 空间换时间
        for (int k = 0; k < BK; k++) {
#pragma unroll
            for (int m = 0; m < TM; m++) {
#pragma unroll
                for (int n = 0; n < TN; n++) {
                    int comp_smem_a_m = ty * TM + m; //1个block M方向 16个线程
                    int comp_smem_b_n = tx * TN + n;
                    r_c[m][n] += s_a[comp_smem_a_m][k] * s_b[k][comp_smem_b_n];
                }
            }
        }
        __syncthreads();
    }

    //存回到global memory中
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        int store_gmem_c_m = by * BM + ty * TM + m;
#pragma unroll
        for (int n = 0; n < TN; n += 2) {
            int store_gmem_c_n = bx * BN + tx * TN + n;
            int store_gmem_c_addr = store_gmem_c_m * N + store_gmem_c_n;
            HALF2(c[store_gmem_c_addr]) = HALF2(r_c[m][n]);
        }
    }
}