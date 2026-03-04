import torch
import torch.nn as nn

HIDDEN_SIZE = 64

class Actor(nn.Module):
    """
    Actor network: Generates μ (mean) for continuous actions.
    σ (std) comes from the learnable logstd parameter.
    """
    def __init__(self, obs_size:int, act_size:int):
        super().__init__()
        self.mu = nn.Sequential(
            nn.Linear(obs_size, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, act_size),
            nn.Tanh()
        )
        self.logstd = nn.Parameter(torch.zeros(act_size))
    
    def forward(self, x:torch.Tensor):
        return self.mu(x)
    
class Critic(nn.Module):
    """
    Critic network: Estimates V(s) - state value.
    """
    def __init__(self, obs_size:int):
        super().__init__()

        self.value = nn.Sequential(
            nn.Linear(obs_size, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, 1)
        )

    def forward(self, x:torch.Tensor):
        return self.value(x)