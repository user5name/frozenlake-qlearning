import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import gym
import numpy as np


def train_and_evaluate(
    is_slippery=True,
    total_episodes=10000,
    alpha=0.1,
    gamma=0.99,
    epsilon_decay=0.9995,
    eval_episodes=200,
    seed=42,
):
    np.random.seed(seed)
    env = gym.make("FrozenLake-v1", is_slippery=is_slippery)
    env.seed(seed)
    env.action_space.seed(seed)

    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    epsilon = 1.0
    min_epsilon = 0.01

    for _ in range(total_episodes):
        state = env.reset()
        for _ in range(100):
            if np.random.uniform(0, 1) < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(q_table[state, :]))

            next_state, reward, done, _ = env.step(action)
            best_next = np.max(q_table[next_state, :])
            q_table[state, action] += alpha * (
                reward + gamma * best_next - q_table[state, action]
            )
            state = next_state
            if done:
                break
        epsilon = max(min_epsilon, epsilon * epsilon_decay)

    env.close()

    eval_env = gym.make("FrozenLake-v1", is_slippery=is_slippery)
    eval_env.seed(seed + 1000)
    successes = 0.0

    for _ in range(eval_episodes):
        state = eval_env.reset()
        for _ in range(100):
            action = int(np.argmax(q_table[state, :]))
            state, reward, done, _ = eval_env.step(action)
            successes += reward
            if done:
                break

    eval_env.close()
    return successes / eval_episodes


if __name__ == "__main__":
    configs = [
        ("Slippery (default)", True, 10000, 0.1, 0.99, 0.9995),
        ("Non-slippery", False, 5000, 0.2, 0.99, 0.999),
        ("Faster decay / higher alpha", True, 10000, 0.2, 0.99, 0.999),
    ]
    for label, slippery, episodes, lr, disc, decay in configs:
        avg = train_and_evaluate(
            is_slippery=slippery,
            total_episodes=episodes,
            alpha=lr,
            gamma=disc,
            epsilon_decay=decay,
        )
        print(f"{label:28s} | Avg Reward (200 ep): {avg:.3f}")
