import gymnasium as gym
import numpy as np
import imageio

def greedy_action(Q, state):
    return int(np.argmax(Q[state]))

def make_gif(
    qtable_path="Q_frozenlake_sarsa.npy",   
    out_gif="frozenlake_optimal.gif",
    is_slippery=True,
    max_steps=200,
    seed=42,
    fps=8,
):
    Q = np.load(qtable_path)
    env = gym.make("FrozenLake-v1", is_slippery=is_slippery, render_mode="rgb_array")

    frames = []

    state, info = env.reset(seed=seed)

    for _ in range(max_steps):
        frame = env.render()
        frames.append(frame)

        action = greedy_action(Q, state)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        state = next_state

        if done:
            frames.append(env.render())
            break

    env.close()

    imageio.mimsave(out_gif, frames, fps=fps)
    print(f"Saved GIF: {out_gif}")
    print(f"Used Q-table: {qtable_path}")
    print(f"is_slippery={is_slippery}")

if __name__ == "__main__":
    make_gif(
        qtable_path="Q_frozenlake_sarsa.npy",
        out_gif="frozenlake_sarsa_optimal.gif",
        is_slippery=True,
        seed=42,
    )