import torch

from build import add_one

'''
(ai-infra-2) (base) hejiarui@server25:/data/hejiarui/AI_infra_2$ python triton_cuda_test/cuda_weighted_sum/test_smoke.py 
ninja: no work to do. 缓存命中
smoke ok
'''

def main() -> None:
    x = torch.randn(1024, device="cuda", dtype=torch.float32)

    y = add_one(x)
    torch.cuda.synchronize()

    torch.testing.assert_close(y, x + 1.0)

    empty = torch.empty(0, device="cuda", dtype=torch.float32)
    y_empty = add_one(empty)
    assert y_empty.numel() == 0

    print(f"smoke ok")

if __name__ == "__main__":
    main()