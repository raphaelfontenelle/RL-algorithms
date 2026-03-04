import numpy as np
import torch
from common.networks import Critic
from dataclasses import dataclass


# Hyperparameters
GAMMA = 0.99              # Discount factor: how much future rewards matter
GAE_LAMBDA = 0.95         # GAE smoothing: balances bias vs variance in advantage estimation
TRAJECTORY_SIZE = 2049    # Steps to collect before each training update
LEARNING_RATE_ACTOR = 1e-5   # Learning rate for Actor network (smaller = more stable)
LEARNING_RATE_CRITIC = 1e-4  # Learning rate for Critic network (can be larger)
CLIP_EPS = 0.2             # Clipping range for PPO: limits policy change to ±20%
PPO_EPOCHS = 10           # Number of optimization passes over collected data
PPO_BATCH_SIZE = 64       # Mini-batch size for each gradient update


@dataclass
class Experience:
    """Single transition (s, a, r, done, s')"""
    state: np.ndarray       # Current state observation
    action: np.ndarray      # Action taken
    reward: float           # Reward received
    done: bool              # Episode terminated flag
    new_state: np.ndarray   # Next state observation


def calc_adv_ref(trajectory: list[Experience],
                 net_crt: Critic, states_v: torch.Tensor, gamma: float,
                 gae_lambda: float, device: torch.device):
    """
    σ_t = r_t + γ × V(s_{t+1}) - V(s_t)
           ↓    ↓         ↓          ↓
        reward + gamma × next_val - val = delta
    
    last_gae = delta + gamma * gae_lambda * last_gae
                 ↑                      ↑
         TD error (this step)    discounted advantage from future steps

    Calculate Advantage and Reference values for PPO training.
    
    Returns TWO values for training DIFFERENT networks:
    
    1. Advantage (adv_v) → Trains ACTOR
       - Formula: A = GAE (Generalized Advantage Estimation)
       - Meaning: "Was this action good (+) or bad (-)?"
       - Used in: loss_actor = -min(ratio × A, clip(ratio) × A)
    
    2. Reference (ref_v) → Trains CRITIC  
       - Formula: ref = A + V(s)
       - Meaning: "What is the CORRECT value of this state?"
       - Used in: loss_critic = MSE(V(s), ref)
    
    Args:
        trajectory: List of Experience tuples
        net_crt: Critic network for V(s) estimation
        states_v: States as tensor
        gamma: Discount factor (e.g., 0.99)
        gae_lambda: GAE smoothing factor (e.g., 0.95)
        device: cuda, mps, or cpu
    
    Returns:
        adv_v: Advantages for Actor training, shape (trajectory_size,)
        ref_v: References for Critic training, shape (trajectory_size,)

    """
    values_v = net_crt(states_v) 
    values = values_v.squeeze().detach().cpu().numpy()
    last_gae = 0.0
    result_adv = []
    result_ref = []
    for val, next_val, exp in zip(
            reversed(values[:-1]), reversed(values[1:]), reversed(trajectory[:-1])):
        if exp.done:
            delta = exp.reward - val
            last_gae = delta
        else:
            delta = exp.reward + gamma * next_val - val
            last_gae = delta + gamma * gae_lambda * last_gae
        result_adv.append(last_gae)
        result_ref.append(last_gae + val)

    adv_v = torch.FloatTensor(np.asarray(list(reversed(result_adv))))
    ref_v = torch.FloatTensor(np.asarray(list(reversed(result_ref))))
    return adv_v.to(device), ref_v.to(device)

@torch.no_grad()
def select_action(actor, state, device):
    """Select action using Actor network."""
    state_t = torch.tensor(state, dtype=torch.float32).to(device)
    
    mu = actor(state_t)
    sigma = torch.exp(actor.logstd)
    
    # randn_like: same shape and device as mu
    action = mu + sigma * torch.randn_like(mu)
    action = torch.clamp(action, -1, 1)
    
    return action.cpu().numpy()

@torch.no_grad()
def collect_trajectory(env, actor, device, steps):
    """
    Collect trajectory of experiences.
    
    Returns:
        trajectory: List of Experience
        states: List of states
        episode_rewards: List of total rewards per completed episode
    """
    trajectory = []
    states = []
    episode_rewards = []
    
    state, _ = env.reset()
    current_reward = 0.0
    
    for _ in range(steps):
        states.append(state)
        
        # Select action
        state_t = torch.tensor(state, dtype=torch.float32).to(device)
        mu = actor(state_t)
        sigma = torch.exp(actor.logstd)
        action = mu + sigma * torch.randn_like(mu)
        action = torch.clamp(action, -1, 1).cpu().numpy()
        
        # Step environment
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        current_reward += reward  # Acumula
        
        # Store experience
        trajectory.append(Experience(
            state=state,
            action=action,
            reward=reward,
            done=done,
            new_state=next_state
        ))
        
        # Reset if done
        if done:
            episode_rewards.append(current_reward)  # Salva reward total
            current_reward = 0.0  # Reset
            state, _ = env.reset()
        else:
            state = next_state
    
    return trajectory, states, episode_rewards