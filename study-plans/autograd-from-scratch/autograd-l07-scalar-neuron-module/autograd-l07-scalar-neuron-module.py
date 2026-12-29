import torch

def scalar_neuron_module(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns a scalar tensor preserving the input dtype and device.
    """
    preactivation = torch.sum(inputs * weights) + bias
    return preactivation if not nonlinear else torch.tanh(preactivation)
