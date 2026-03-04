import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

def epsilon_greedy(Q, state, epsilon):
    if np.random.random() < epsilon:
        return np.random.randint(Q.shape[1])
    return int(np.argmax(Q[state]))

def train_qlearning(
    env_name="FrozenLake-v1",
    is_slippery=True,
    episodes=80000,
    alpha=0.6,
    gamma=0.9997,
    epsilon=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.9995,
    seed=42,
):
    env = gym.make(env_name, is_slippery=is_slippery)
    np.random.seed(seed)

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    Q = np.zeros((n_states, n_actions))

    rewards = np.zeros(episodes) 

    for ep in range(episodes):
        state, info = env.reset(seed=seed)
        done = False
        total_reward = 0

        while not done:
            action = epsilon_greedy(Q, state, epsilon)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])

            state = next_state
            total_reward += reward

        rewards[ep] = total_reward
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if ep % 5000 == 0:
            recent = rewards[max(0, ep-1000):ep+1]
            print(f"episode: {ep}, success_rate(last 1000): {recent.mean():.3f}, epsilon: {epsilon:.3f}")

    env.close()
    return Q, rewards

def moving_avg(x, w=1000):
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w)/w, mode="valid")

if __name__ == "__main__":
    Q, rewards = train_qlearning()

    plt.plot(moving_avg(rewards, 1000))
    plt.xlabel("Episode")
    plt.ylabel("Success rate (moving avg, window=1000)")
    plt.title("FrozenLake Q-learning")
    plt.show()
    np.save("Q_frozenlake_qlearning.npy", Q)