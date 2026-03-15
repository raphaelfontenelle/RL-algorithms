import random
import time
import argparse
import cv2
from collections.abc import Generator as GeneratorType
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard.writer import SummaryWriter

import gymnasium as gym
from gymnasium import spaces
from gymnasium.core import ObsType, ActType
import torchvision.utils as vutils 
import os

log = gym.logger
log.set_level(gym.logger.INFO)

LATENT_DIM = 100 # LATENT_VECTOR_SIZE
DISCRIMINATOR_FILTERS = 64
GENERATOR_FILTERS = 64
B_SIZE = 16 # BATCH_SIZE

IMG_SIZE = 64 # IMAGE_SIZE
LR = 1e-4 # LEARNING_RATE
REPORT_ITERATION = 100 # REPORT_EVERY_ITER
SAVE_IMAGE_ITERATION = 1000
SAVE_CHECKPOINT_ITERATION = 5000

class InputWrapper(gym.ObservationWrapper):

    def __init__(self, *args):
        super().__init__(*args)
        old_obs_space = self.observation_space # (210, 160, 3)
        assert isinstance(old_obs_space, spaces.Box)
        new_low = self.observation(old_obs_space.low)    # (3, 64, 64)
        new_high = self.observation(old_obs_space.high)  # (3, 64, 64)
        self.observation_space = spaces.Box(
            low=new_low,
            high=new_high,
            dtype=np.float32
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        resized_obs = cv2.resize(observation, (IMG_SIZE, IMG_SIZE))
        resized_obs = np.moveaxis(resized_obs, 2, 0)
        resized_obs = np.ascontiguousarray(resized_obs, dtype=np.float32)
        return resized_obs

class Discriminator(nn.Module):

    def __init__(self, input_shape):
        super().__init__()
        self.conv_pipe = nn.Sequential(
            nn.Conv2d(in_channels=input_shape[0], out_channels=DISCRIMINATOR_FILTERS,
                      kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2),
            nn.Conv2d(in_channels=DISCRIMINATOR_FILTERS, out_channels=DISCRIMINATOR_FILTERS*2,
                      kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(DISCRIMINATOR_FILTERS*2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(in_channels=DISCRIMINATOR_FILTERS*2, out_channels=DISCRIMINATOR_FILTERS*4,
                      kernel_size=4, stride=2, padding=1, bias=False), 
            nn.BatchNorm2d(DISCRIMINATOR_FILTERS*4),
            nn.LeakyReLU(0.2),
            nn.Conv2d(in_channels=DISCRIMINATOR_FILTERS*4, out_channels=DISCRIMINATOR_FILTERS*8,
                      kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(DISCRIMINATOR_FILTERS*8),
            nn.LeakyReLU(0.2),
            nn.Conv2d(in_channels=DISCRIMINATOR_FILTERS*8, out_channels=1,
                      kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid()           
        )
    
    def forward(self, x):
        output = self.conv_pipe(x)
        return output.view(-1, 1).squeeze(dim=1)
    
class Generator(nn.Module):

    def __init__(self, output):
        super().__init__()

        self.pipe = nn.Sequential(
            nn.ConvTranspose2d(in_channels=LATENT_DIM, out_channels=GENERATOR_FILTERS*8,
                               kernel_size=4, stride=1, padding=0),
            nn.BatchNorm2d(GENERATOR_FILTERS*8),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=GENERATOR_FILTERS*8, out_channels=GENERATOR_FILTERS*4,
                    kernel_size=4, stride=2, padding=1),           
            nn.BatchNorm2d(GENERATOR_FILTERS*4,),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=GENERATOR_FILTERS*4, out_channels=GENERATOR_FILTERS*2,
                               kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(GENERATOR_FILTERS*2),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=GENERATOR_FILTERS*2, out_channels=GENERATOR_FILTERS,
                               kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(GENERATOR_FILTERS),
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=GENERATOR_FILTERS, out_channels=output[0],
                               kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.pipe(x)

def iterate_batches(envs: list[gym.Env], 
                    batch_size: int = B_SIZE) -> GeneratorType[torch.Tensor, None, None]:
    batch = [env.reset()[0] for env in envs]
    env_generator = iter(lambda: random.choice(envs), None)

    while True:
        environment = next(env_generator)
        action = environment.action_space.sample()
        observation, reward, is_done, is_trunc, _ = environment.step(action)
        if np.mean(observation) > 0.01:
            batch.append(observation)
        if len(batch) == B_SIZE:
            batch_array = np.array(batch, dtype=np.float32)
            yield torch.tensor(batch_array*2.0 / 255.0 - 1.0)
            batch.clear()
        if is_done or is_trunc:
            environment.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", default="cpu", help="Device name, default is cpu")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint to resume training.")
    parser.add_argument("--output_dir", default="output", help="Directory to save images and checkpoints.")
    args = parser.parse_args()

    device = torch.device(args.dev)

    #if torch.backends.mps.is_available():
    #    device = torch.device('mps')

    environment = [
        InputWrapper(gym.make(name))
        for name in ('Pong-v4', 'Breakout-v4', 'AirRaid-v4')
    ]
    shape = environment[0].observation_space.shape

    discriminator = Discriminator(input_shape=shape).to(device)
    generator = Generator(output=shape).to(device)

    loss = nn.BCELoss()

    generation_optimizer = optim.Adam(params=generator.parameters(), lr=LR, 
                                      betas=(0.5, 0.999))
    discriminator_optimizer = optim.Adam(params=discriminator.parameters(), lr=LR,
                                         betas=(0.5, 0.999))

    iteration_num = 0
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(f"{args.output_dir}/images", exist_ok=True)
    os.makedirs(f"{args.output_dir}/checkpoints", exist_ok=True)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        generator.load_state_dict(checkpoint['generator'])
        discriminator.load_state_dict(checkpoint['discriminator'])
        generation_optimizer.load_state_dict(checkpoint['gen_optimizer'])
        discriminator_optimizer.load_state_dict(checkpoint['dis_optimizer'])
        iteration_num = checkpoint['iteration']
        log.info(f"Loaded checkpoint from iteration {iteration_num}")

    writer = SummaryWriter()

    generation_losses = []
    discriminator_losses = []

    true_labels_vector = torch.ones(B_SIZE, device=device)
    fake_labels_vector = torch.zeros(B_SIZE, device=device)
    time_start = time.time()

    for batch_env in iterate_batches(environment):
        generation_input_v = torch.FloatTensor(B_SIZE, LATENT_DIM, 1, 1)
        generation_input_v.normal_(0, 1)
        generation_input_v = generation_input_v.to(device)
        batch_env = batch_env.to(device)
        generation_output_v = generator(generation_input_v)

        # train discriminator
        discriminator_optimizer.zero_grad()
        discriminator_output_true_v = discriminator(batch_env)
        discriminator_output_fake_v = discriminator(generation_output_v.detach())
        discriminator_loss = loss(discriminator_output_true_v, true_labels_vector) + \
                             loss(discriminator_output_fake_v, fake_labels_vector)
        discriminator_loss.backward()
        discriminator_optimizer.step()
        discriminator_losses.append(discriminator_loss.item())

        #train generator 
        generation_optimizer.zero_grad()
        discriminator_output_v = discriminator(generation_output_v)
        generation_losses_v = loss(discriminator_output_v, true_labels_vector)
        generation_losses_v.backward()
        generation_optimizer.step()
        generation_losses.append(generation_losses_v.item())

        iteration_num += 1
        if iteration_num % REPORT_ITERATION == 0:
            delta = time.time() - time_start
            log.info(f"Iter {iteration_num} in {delta:.2f}s: gen_loss = {np.mean(generation_losses):.3e}, dis_loss={np.mean(discriminator_losses):.3e}")
            time_start = time.time()
            writer.add_scalar("generator_loss", np.mean(generation_losses), iteration_num)
            writer.add_scalar("discriminator_loss", np.mean(discriminator_losses), iteration_num)
            generation_losses = []
            discriminator_losses = []
        if iteration_num % SAVE_IMAGE_ITERATION == 0:
            image = vutils.make_grid(generation_output_v.detach()[:64], normalize=True)
            writer.add_image("Fake", image, iteration_num)
            image = vutils.make_grid(batch_env.detach()[:64], normalize=True)
            writer.add_image("Real", image, iteration_num)
            vutils.save_image(generation_output_v.detach()[:64],
                              f"{args.output_dir}/images/fake_{iteration_num:06d}.png", 
                              normalize=True)
            vutils.save_image(batch_env.detach()[:64], 
                              f"{args.output_dir}/images/real_{iteration_num:06d}.png",
                              normalize=True)
        if iteration_num % SAVE_CHECKPOINT_ITERATION == 0:
            checkpoint = {
                'iteration': iteration_num,
                'generator': generator.state_dict(),
                'discriminator': discriminator.state_dict(),
                'gen_optimizer': generation_optimizer.state_dict(),
                'dis_optimizer': discriminator_optimizer.state_dict()
            }    
            torch.save(checkpoint, f"{args.output_dir}/checkpoints/checkpoint_{iteration_num:06d}.pt")
            log.info(f"Saved checkpoint at iteration {iteration_num}")
            