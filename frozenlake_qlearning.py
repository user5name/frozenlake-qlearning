import time
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import gym
import numpy as np

env = gym.make("FrozenLake-v1", is_slippery=True)

epsilon = 1.0
min_epsilon = 0.01
epsilon_decay = 0.9995
total_episodes = 10000
max_steps = 100
alpha = 0.1
gamma = 0.99

Q = np.zeros((env.observation_space.n, env.action_space.n))


def choose_action(state, eps):
    if np.random.uniform(0, 1) < eps:
        return env.action_space.sample()
    return int(np.argmax(Q[state, :]))


def update(state, next_state, reward, action):
    predict = Q[state, action]
    target = reward + gamma * np.max(Q[next_state, :])
    Q[state, action] = Q[state, action] + alpha * (target - predict)


for episode in range(total_episodes):
    state = env.reset()
    for _ in range(max_steps):
        action = choose_action(state, epsilon)
        next_state, reward, done, _ = env.step(action)
        update(state, next_state, reward, action)
        state = next_state
        if done:
            break
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

env.close()

eval_episodes = 100
total_reward = 0
env_eval = gym.make("FrozenLake-v1", is_slippery=True)

for _ in range(eval_episodes):
    state = env_eval.reset()
    for _ in range(max_steps):
        action = int(np.argmax(Q[state, :]))
        next_state, reward, done, _ = env_eval.step(action)
        total_reward += reward
        state = next_state
        if done:
            break

env_eval.close()
print(f"Average Reward ({eval_episodes} episodes): {total_reward / eval_episodes:.2f}")

print("\nLearned Q-table:")
print(np.round(Q, 3))

env_vis = gym.make("FrozenLake-v1", is_slippery=True, render_mode="human")
state = env_vis.reset()
env_vis.render()
time.sleep(0.5)

for _ in range(max_steps):
    action = int(np.argmax(Q[state, :]))
    state, reward, done, _ = env_vis.step(action)
    env_vis.render()
    time.sleep(0.35)
    if done:
        print("Demo result:", "Success (1.0)" if reward == 1.0 else "Hole/Fail (0.0)")
        break

time.sleep(2.0)
env_vis.close()
