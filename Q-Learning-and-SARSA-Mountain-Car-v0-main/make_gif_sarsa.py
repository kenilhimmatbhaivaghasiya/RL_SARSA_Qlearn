import gymnasium as gym
import numpy as np
import imageio
from auxFunctions import getState, maxAction, load_obj

Q = load_obj('pre-trained-SARSA')

env = gym.make("MountainCar-v0", render_mode="rgb_array")

frames = []

observation, info = env.reset()
state = getState(observation)
done = False

while not done:
    frame = env.render()
    frames.append(frame)

    action = maxAction(Q, state)  # greedy action
    observation_, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    state = getState(observation_)

env.close()
imageio.mimsave("sarsa_optimal.gif", frames, fps=30)
print("GIF saved as sarsa_optimal.gif")