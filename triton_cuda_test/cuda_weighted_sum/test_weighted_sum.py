import torch

from build import weighted_sum

def main() -> None:
    z = torch.randn((512, 8, 1024), dtype=torch.float32, device="cuda")
    weights = torch.randn((512, 8), dtype=torch.float32, device="cuda")

    out = torch.zeros((512, 1024), dtype=torch.float32, device="cuda")
    out = weighted_sum(z, weights)
    torch.cuda.synchronize()

    ref = torch.sum(z * weights[:, :, None], dim=1) 
    torch.testing.assert_close(out, ref)

    print(f"right!")

if __name__ == "__main__":
    main()