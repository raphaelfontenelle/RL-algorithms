#!/usr/bin/env python3
import argparse
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import numpy as np
import torch

from common.networks import Actor

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True, help="Path to saved model (.pt)")
    parser.add_argument("-e", "--env", default="Pendulum-v1", help="Environment name")
    parser.add_argument("-n", "--episodes", default=3, type=int, help="Number of episodes")
    parser.add_argument("--video", default="videos", help="Video output folder")
    args = parser.parse_args()
    
    device = get_device()
    
    # Create environment
    env = gym.make(args.env, render_mode="rgb_array")
    env = RecordVideo(env, args.video, episode_trigger=lambda x: True)
    
    obs_size = env.observation_space.shape[0]
    act_size = env.action_space.shape[0]
    
    # Load trained model
    actor = Actor(obs_size, act_size).to(device)
    actor.load_state_dict(torch.load(args.model, map_location=device))
    actor.eval()
    print(f"Loaded model: {args.model}")
    
    # Run episodes
    for episode in range(args.episodes):
        state, _ = env.reset()
        total_reward = 0.0
        steps = 0
        
        while True:
            state_t = torch.tensor(state, dtype=torch.float32).to(device)
            with torch.no_grad():
                action = actor(state_t).cpu().numpy()
            action = np.clip(action, -1, 1)
            
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        print(f"Episode {episode + 1}: Reward = {total_reward:.2f}, Steps = {steps}")
    
    env.close()
    print(f"\nVideos saved to: {args.video}/")


if __name__ == "__main__":
    main()