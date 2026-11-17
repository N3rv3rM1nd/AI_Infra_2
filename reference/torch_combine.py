import torch

def torch_combine(routing_weights: torch.Tensor, expert_outputs: torch.Tensor):
    '''
    input: routing_weights [T][K] expert_outputs: [T][K][H]
    return: output [T][H]
    '''
    return (routing_weights.unsqueeze(-1) * expert_outputs).sum(dim=1)