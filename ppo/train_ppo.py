import os
import time
import gymnasium as gym
import argparse
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as func 
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.tensorboard.writer import SummaryWriter
from common import utils, networks
import torch.nn.functional as F
#!/usr/bin/env python3

# Discount and GAE
GAMMA = 0.99                    # Discount factor for future rewards
GAE_LAMBDA = 0.95               # GAE smoothing factor

# Training
TRAJECTORY_SIZE = 2049          # Steps to collect before training
LEARNING_RATE_ACTOR = 1e-4      # Actor learning rate
LEARNING_RATE_CRITIC = 1e-3     # Critic learning rate

# PPO specific
PPO_EPS = 0.2                   # Clipping range (±20%)
PPO_EPOCHS = 10                 # Training passes over collected data
PPO_BATCH_SIZE = 64             # Mini-batch size

# Testing
TEST_ITERS = 20490              # Test every N iterations
# ====================================================================================
# GREEK SYMBOLS REFERENCE
# ====================================================================================
#
# | Symbol | Name    | In code     | Meaning                              |
# |--------|---------|-------------|--------------------------------------|
# | δ      | delta   | delta       | TD Error (one-step error)            |
# | γ      | gamma   | GAMMA       | Discount factor for future rewards   |
# | λ      | lambda  | GAE_LAMBDA  | GAE smoothing factor                 |
# | π      | pi      | policy      | Policy (action probability)          |
# | μ      | mu      | mu          | Mean (Actor network output)          |
# | σ      | sigma   | std, sigma  | Standard deviation                   |
# | ε      | epsilon | PPO_EPS     | Clipping range (±20%)                |
#
# Visual guide (don't confuse!):
#   γ (gamma)  ≠  λ (lambda)
#      ↑              ↑
#   curved       has a "leg"
#
# ====================================================================================
# ==================== PPO FORMULA ====================
#
# ratio = π_new(a|s) / π_old(a|s)
#       = exp(log π_new - log π_old)
#
# loss = -min(ratio × A, clip(ratio, 1-ε, 1+ε) × A)
#
# =====================================================
# ====================================================================================
# PPO ALGORITHM - THE 3 KEY FORMULAS
# ====================================================================================
#
# PPO combines 3 formulas that work together:
#
# ┌─────────────────────────────────────────────────────────────────────────────────┐
# │  FORMULA 1: GAE (Generalized Advantage Estimation)                              │
# │  ───────────────────────────────────────────────────                            │
# │  Question: "Was this action good (+) or bad (-)?"                               │
# │                                                                                 │
# │  Step 1 - TD Error (one-step error):                                            │
# │      δ = r + γ × V(s') - V(s)                                                   │
# │      ↑   ↑   ↑     ↑       ↑                                                    │
# │ delta reward │  next_val  current_val                                           │
# │           discount(gamma)                                                              │
# │                                                                                 │
# │  Step 2 - GAE (accumulates future errors):                                      │
# │      A = δ_t + (γλ)×δ_{t+1} + (γλ)²×δ_{t+2} + ...                              │
# │                                                                                 │
# │  In code:                                                                       │
# │      delta = reward + gamma * next_val - val          # TD error                │
# │      last_gae = delta + gamma * gae_lambda * last_gae # Accumulate              │
# │      A = last_gae                                     # Final Advantage!        │
# │                                                                                 │
# │  Output: traj_adv_v (Advantage for each step)                                   │
# └─────────────────────────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────────────────────────┐
# │  FORMULA 2: Log Probability (Gaussian Distribution)                             │
# │  ─────────────────────────────────────────────────────                          │
# │  Question: "What is the probability of taking this action?"                     │
# │                                                                                 │
# │  Actions come from a Gaussian distribution:                                     │
# │      action = μ + σ × noise                                                     │
# │                                                                                 │
# │  Probability of this action:                                                    │
# │      π(a|s) = Gaussian(a; μ, σ)                                                │
# │                                                                                 │
# │  In log space (more stable):                                                    │
# │      log π(a|s) = -0.5 × ((a - μ)² / σ² + log(2π) + 2×log(σ))                  │
# │                                                                                 │
# │  In code:                                                                       │
# │      log_prob = calc_logprob(mu, logstd, action)                               │
# │                                                                                 │
# │  Output: log π(a|s) (log probability of the action)                            │
# └─────────────────────────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────────────────────────┐
# │  FORMULA 3: PPO Loss (combines everything!)                                     │
# │  ──────────────────────────────────────────────                                 │
# │  Question: "How to update the network in a stable way?"                         │
# │                                                                                 │
# │  Step 1 - Ratio (how much did the policy change):                               │
# │      ratio = π_new(a|s) / π_old(a|s)                                           │
# │            = exp(log π_new - log π_old)     ← Uses FORMULA 2!                  │
# │                                                                                 │
# │  Step 2 - Loss with clipping:                                                   │
# │      surr1 = ratio × A                      ← Uses FORMULA 1!                  │
# │      surr2 = clip(ratio, 1-ε, 1+ε) × A                                         │
# │      loss = -min(surr1, surr2)                                                 │
# │                                                                                 │
# │  In code:                                                                       │
# │      ratio = torch.exp(new_logprob - old_logprob)                              │
# │      surr1 = ratio * advantage                         # Without clip          │
# │      surr2 = torch.clamp(ratio, 1-ε, 1+ε) * advantage  # With clip             │
# │      loss = -torch.min(surr1, surr2).mean()            # PPO loss!             │
# │                                                                                 │
# │  Output: loss (to update Actor)                                                 │
# └─────────────────────────────────────────────────────────────────────────────────┘
#
# HOW THE FORMULAS CONNECT:
# ─────────────────────────
#
#          FORMULA 1                FORMULA 2              FORMULA 3
#          ─────────                ─────────              ─────────
#             GAE                   Log Prob               PPO Loss
#              │                       │                       │
#              ▼                       ▼                       ▼
#     ┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
#     │  A = Advantage  │   │ log π(a|s)      │   │ ratio = π_n/π_o │
#     │                 │   │                 │   │                 │
#     │ "Was it good?"  │   │ "Probability"   │   │ loss = clip...  │
#     └────────┬────────┘   └────────┬────────┘   └────────┬────────┘
#              │                     │                     │
#              └──────────┬──────────┘                     │
#                         │                                │
#                         └───────────────┬────────────────┘
#                                         │
#                                         ▼
#                               ┌─────────────────┐
#                               │  UPDATE ACTOR   │
#                               │  loss.backward()│
#                               │  optimizer.step │
#                               └─────────────────┘
#
# SUMMARY:
# ────────
# | # | Formula    | Computes         | Purpose                              |
# |---|------------|------------------|--------------------------------------|
# | 1 | GAE        | Advantage (A)    | "Was the action good or bad?"        |
# | 2 | Log Prob   | log π(a|s)       | "Probability of the action"          |
# | 3 | PPO Loss   | ratio × A + clip | "Update network in a stable way"     |
#
# ====================================================================================

# ==================== HELPER FUNCTIONS ====================
def get_device():
    """Detect best available device: CUDA, MPS (Mac), or CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def test_net(actor, env, device, count=1):
    """
    Test the actor network without exploration noise.
    
    During training: action = μ + σ × noise (exploration)
    During testing:  action = μ only (pure exploitation)
    
    This shows the true performance of the learned policy
    without randomness affecting the results.
    
    Args:
        actor: Actor network
        env: Test environment (separate from training env)
        device: cuda, mps, or cpu
        count: Number of episodes to average over
    
    Returns:
        mean_reward: Average total reward per episode
        mean_steps: Average steps per episode
    """
    total_reward = 0.0
    total_steps = 0
    
    for _ in range(count):
        state, _ = env.reset()
        
        while True:
            # Convert state to tensor and move to device
            state_t = torch.tensor(state, dtype=torch.float32).to(device)
            
            # Get action WITHOUT noise (pure exploitation)
            # Only use μ (mean), ignore σ (no exploration)
            with torch.no_grad():
                mu = actor(state_t)
            
            # Convert to numpy and clip to valid action range
            action = mu.cpu().numpy()
            action = np.clip(action, -1, 1)
            
            # Step environment
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            total_steps += 1
            
            # Episode finished
            if terminated or truncated:
                break
    
    # Return averages
    return total_reward / count, total_steps / count


def calc_logprob(mu, logstd, actions):
    """
    Calculate log probability of actions under Gaussian policy.
    
    For continuous action spaces, each action dimension is independent.
    Example for HalfCheetah (6 actions):
        actions = [a1, a2, a3, a4, a5, a6]
    
    Each action has its own Gaussian distribution:
        π(a1) = Gaussian with μ1, σ1
        π(a2) = Gaussian with μ2, σ2
        ...
        π(a6) = Gaussian with μ6, σ6
    
    Joint probability (independent actions):
        π(a1, a2, ..., a6) = π(a1) × π(a2) × ... × π(a6)
    
    In log space (product becomes SUM):
        log π(all) = log π(a1) + log π(a2) + ... + log π(a6)

    Calculate log probability of actions under Gaussian policy.
    
                     1                    (x - μ)²
    π(x) = ────────────────────── × exp(- ─────────)
            σ × √(2π)                       2σ²
    
    log π(a|s) = log(1 / (σ√(2π))) + log(exp(-(a - μ)² / 2σ²))

    log π(a|s) = -log(σ) - log(√(2π)) - (a - μ)² / 2σ²

    log π(a|s) = -log(σ) - 0.5×log(2π) - 0.5×(a - μ)² / σ²

    log π(a|s) = -0.5 × ((a - μ)² / σ² + log(2π) + 2×log(σ))
            
    Formula: log π(a|s) = -0.5 * ((a - μ)² / σ² + log(2π) + 2*log(σ))

    Args:
        mu: Mean from Actor network, shape (batch, act_size)
        logstd: Log standard deviation, shape (act_size,)
        actions: Actions taken, shape (batch, act_size)
    
    Returns:
        Log probability for each sample, shape (batch,)
    
    """
    var = torch.exp(2 * logstd)  # σ² = exp(2 * log(σ))
    log_prob = -0.5 * (
        ((actions - mu) ** 2) / var + 
        2 * logstd + 
        np.log(2 * np.pi)
    )
    return log_prob.sum(dim=-1)  # Sum over action dimensions -1 means last dim that should be actions

# ==================== MAIN ====================
if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--name", required=True, help="Name of the run")
    parser.add_argument("-e", "--env", default="Pendulum-v1", help="Environment name")
    parser.add_argument("--lra", default=LEARNING_RATE_ACTOR, type=float, help="Actor learning rate")
    parser.add_argument("--lrc", default=LEARNING_RATE_CRITIC, type=float, help="Critic learning rate")
    args = parser.parse_args()
    
    # Setup device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create save directory
    save_path = os.path.join("saves", "ppo-" + args.name)
    os.makedirs(save_path, exist_ok=True)
    
    # Create environments
    env = gym.make(args.env)           # For training
    test_env = gym.make(args.env)      # For testing
    
    obs_size = env.observation_space.shape[0]
    act_size = env.action_space.shape[0]
    
    # Create networks
    net_act = networks.Actor(obs_size, act_size).to(device)
    net_crt = networks.Critic(obs_size).to(device)
    print(net_act)
    print(net_crt)
    
    # Create optimizers
    opt_act = optim.Adam(net_act.parameters(), lr=args.lra)
    opt_crt = optim.Adam(net_crt.parameters(), lr=args.lrc)
    
    # TensorBoard writer
    writer = SummaryWriter(comment="-ppo_" + args.name)
    
    # Training variables
    best_reward = None
    step_idx = 0
    
    best_reward = None
    step_idx = 0
    consecutive_solved = 0        # Counter for early stopping
    # ==================== TRAINING LOOP ====================
    while True:
        # ========== PHASE 1: COLLECT TRAJECTORY ==========
        trajectory, states, episode_rewards = utils.collect_trajectory(
            env, net_act, device, TRAJECTORY_SIZE
        )
        step_idx += TRAJECTORY_SIZE
        
        # Log training rewards
        if episode_rewards:
            mean_reward = np.mean(episode_rewards)
            writer.add_scalar("train/reward_mean", mean_reward, step_idx)
            writer.add_scalar("train/reward_max", max(episode_rewards), step_idx)
            writer.add_scalar("train/episodes", len(episode_rewards), step_idx)
        
        # ========== PHASE 2: TEST (every TEST_ITERS) ==========
        # Test only when step_idx is multiple of TEST_ITERS (e.g., 0, 100k, 200k, ...)
        # This avoids slowing down training with frequent testing
        if step_idx % TEST_ITERS == 0:
            ts = time.time()
            test_reward, test_steps = test_net(net_act, test_env, device)
            print(f"Step {step_idx}: Test done in {time.time()-ts:.2f}s, "
                  f"reward {test_reward:.3f}, steps {test_steps:.0f}")
            
            # Log test results
            writer.add_scalar("test/reward", test_reward, step_idx)
            writer.add_scalar("test/steps", test_steps, step_idx)
            
            # Save best model (only Actor - Critic is only needed for training)
            # We save during TEST because it shows the TRUE performance (no noise)
            if best_reward is None or test_reward > best_reward:
                if best_reward is not None:
                    print(f"  Best reward updated: {best_reward:.3f} -> {test_reward:.3f}")
                best_reward = test_reward
                fname = os.path.join(save_path, f"best_{test_reward:+.3f}_{step_idx}.pt")
                torch.save(net_act.state_dict(), fname)
            # ===== EARLY STOPPING =====
            if test_reward >= REWARD_THRESHOLD:
                consecutive_solved += 1
                print(f"  Solved! ({consecutive_solved}/{PATIENCE})")
                
                if consecutive_solved >= PATIENCE:
                    print(f"\n{'='*50}")
                    print(f"Early stopping: Reached {REWARD_THRESHOLD} for {PATIENCE} consecutive tests!")
                    print(f"Best reward: {best_reward:.3f}")
                    print(f"Total steps: {step_idx}")
                    print(f"{'='*50}\n")
                    
                    # Save final model
                    fname = os.path.join(save_path, f"final_{best_reward:+.3f}_{step_idx}.pt")
                    torch.save(net_act.state_dict(), fname)
                    
                    writer.close()
                    break  # Exit training loop!
            else:
                consecutive_solved = 0  # Reset counter if reward drops
        # ========== PHASE 3: COMPUTE ADVANTAGE ==========

        traj_states_v = torch.FloatTensor(np.array(states)).to(device)
        traj_actions = [exp.action for exp in trajectory]
        traj_actions_v = torch.FloatTensor(np.array(traj_actions)).to(device)
        
        traj_adv_v, traj_ref_v = utils.calc_adv_ref(
            trajectory, net_crt, traj_states_v, GAMMA, GAE_LAMBDA, device
        )
        
        # Calculate old log probabilities (before update)
        with torch.no_grad():
            mu_v = net_act(traj_states_v)
            old_logprob_v = calc_logprob(mu_v, net_act.logstd, traj_actions_v)
        
            # Normalize advantages (zero mean, unit std) for training stability
            # 1e-8 prevents division by zero if std is very small
            traj_adv_v = (traj_adv_v - traj_adv_v.mean()) / (traj_adv_v.std() + 1e-8)

            # Drop last entry: advantage calculation requires V(s') (next state value)
            # The last state has no "next state", so its advantage cannot be computed
            # We align all tensors to the same size for batch training
            traj_states_v = traj_states_v[:-1]
            traj_actions_v = traj_actions_v[:-1]
            old_logprob_v = old_logprob_v[:-1]
        
        # ========== PHASE 4: PPO TRAINING ==========
        # Train for multiple epochs over the collected trajectory
        # Each epoch shuffles and splits data into mini-batches
        
        sum_loss_value = 0.0
        sum_loss_policy = 0.0
        count_steps = 0
        
        for epoch in range(PPO_EPOCHS):
            for batch_ofs in range(0, len(traj_states_v), PPO_BATCH_SIZE):
                batch_end = batch_ofs + PPO_BATCH_SIZE
                
                # Get mini-batch
                states_v = traj_states_v[batch_ofs:batch_end]
                actions_v = traj_actions_v[batch_ofs:batch_end]
                batch_adv_v = traj_adv_v[batch_ofs:batch_end].unsqueeze(-1)
                batch_ref_v = traj_ref_v[batch_ofs:batch_end]
                batch_old_logprob_v = old_logprob_v[batch_ofs:batch_end]
                
                # ----- CRITIC TRAINING -----
                # Loss: MSE between predicted V(s) and reference value
                opt_crt.zero_grad()
                value_v = net_crt(states_v)
                loss_value_v = F.mse_loss(value_v.squeeze(-1), batch_ref_v)
                loss_value_v.backward()
                opt_crt.step()
                
                # ----- ACTOR TRAINING (PPO) -----
                # Formula: loss = -min(ratio × A, clip(ratio) × A)
                opt_act.zero_grad()
                mu_v = net_act(states_v)
                logprob_v = calc_logprob(mu_v, net_act.logstd, actions_v)
                
                # Ratio: π_new / π_old = exp(log π_new - log π_old)
                ratio_v = torch.exp(logprob_v - batch_old_logprob_v)
                
                # Surrogate objectives
                surr1_v = batch_adv_v * ratio_v                                    # Without clip
                surr2_v = batch_adv_v * torch.clamp(ratio_v, 1.0 - PPO_EPS, 1.0 + PPO_EPS)  # With clip
                
                # PPO loss (negative because we minimize, but want to maximize reward)
                loss_policy_v = -torch.min(surr1_v, surr2_v).mean()
                loss_policy_v.backward()
                opt_act.step()
                
                # Accumulate losses for logging
                sum_loss_value += loss_value_v.item()
                sum_loss_policy += loss_policy_v.item()
                count_steps += 1
        
        # Log training metrics
        writer.add_scalar("loss/policy", sum_loss_policy / count_steps, step_idx)
        writer.add_scalar("loss/value", sum_loss_value / count_steps, step_idx)
        writer.add_scalar("advantage/mean", traj_adv_v.mean().item(), step_idx)
        writer.add_scalar("values/mean", traj_ref_v.mean().item(), step_idx)
        
        print(f"Step {step_idx}: policy_loss={sum_loss_policy/count_steps:.4f}, "
              f"value_loss={sum_loss_value/count_steps:.4f}")

