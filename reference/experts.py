import torch
import torch.nn as nn
import torch.nn.functional as F

class ExpertMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()

        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.experts_mlp_2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor):
        return self.experts_mlp_2(self.up(x) * F.silu(self.gate(x)))

class ExpertsMLP(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int):
        super().__init__()

        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.experts = nn.ModuleList(
                [ExpertMLP(hidden_size, intermediate_size) for _ in range(num_experts)]
            )

    def forward(self, x: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        '''
        input: x [T][H] expert_ids [T][K]
        return: z [T][K][H]
        '''
        T, H = x.shape
        K = expert_ids.shape[-1]
        if T == 0:
            return x.new_empty((0, K, H))
        if K == 0:
            return x.new_empty((T, 0, H))

        # z = x.new_empty((T, K, H)) # .new_empty创建的tensor不带梯度 
        # for t in range(T): # T * K次小GEMM速度会不快
        #     for k in range(K):
        #         e = int(expert_ids[t, k].item()) # .item()会触发主机同步，每一次同步会造成巨大的延时
        #         z[t][k] = self.experts[e](x[t])
        # return z
        ids = expert_ids.detach().cpu().tolist()
        rows = []
        for t in range(T):
            slots = [
                self.experts[ids[t][k]](x[t])
                for k in range(K)
            ]
            rows.append(torch.stack(slots, dim=0)) # K
        return torch.stack(rows, dim=0) # T
        
