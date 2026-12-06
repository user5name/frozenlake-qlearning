import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import gym

# Task 2: Initialize the Environment (is_slippery=True par défaut)
env = gym.make('FrozenLake-v1', is_slippery=True)

# Task 3: Define Parameters
epsilon = 1.0            # Exploration initiale
min_epsilon = 0.01       # Exploration minimale
epsilon_decay = 0.9995   # Décroissance par épisode
total_episodes = 10000   # Épisodes d'entraînement
max_steps = 100          # Pas max par épisode
alpha = 0.1              # Taux d'apprentissage
gamma = 0.99             # Facteur d'actualisation

# Task 4: Initialize the Q-table (16 états x 4 actions)
Q = np.zeros((env.observation_space.n, env.action_space.n))

# Task 5: Implement the choose_action Function
def choose_action(state, eps):
    if np.random.uniform(0, 1) < eps:
        return env.action_space.sample()
    return np.argmax(Q[state, :])

# Task 6: Implement the update Function (Q-learning)
def update(state, next_state, reward, action):
    predict = Q[state, action]
    target = reward + gamma * np.max(Q[next_state, :])
    Q[state, action] = Q[state, action] + alpha * (target - predict)

# Task 7: Implement the Training Loop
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

# Task 8: Evaluate the Performance
eval_episodes = 100
total_reward = 0
env_eval = gym.make('FrozenLake-v1', is_slippery=True)

for _ in range(eval_episodes):
    state = env_eval.reset()
    for _ in range(max_steps):
        action = np.argmax(Q[state, :])
        next_state, reward, done, _ = env_eval.step(action)
        total_reward += reward
        state = next_state
        if done:
            break

env_eval.close()
print(f"Average Reward ({eval_episodes} épisodes): {total_reward / eval_episodes:.2f}")

# Additional Task: Visualize the Q-table
print("\nQ-table apprise (lignes = états 0..15, colonnes = Gauche, Bas, Droite, Haut) :")
print(np.round(Q, 3))

# Démonstration visuelle avec Pygame (fenêtre graphique)
env_vis = gym.make('FrozenLake-v1', is_slippery=True, render_mode='human')
state = env_vis.reset()
for _ in range(max_steps):
    action = np.argmax(Q[state, :])
    state, reward, done, _ = env_vis.step(action)
    if done:
        print("Résultat de la démonstration :", "Succès (1.0)" if reward == 1.0 else "Échec (0.0)")
        break
env_vis.close()
