# FrozenLake-v1 — Q-Learning Lab

Tabular Q-learning implementation on OpenAI Gym's `FrozenLake-v1` (4x4 grid world, terminal hole/goal states, sparse reward `+1` at goal and `0` otherwise).

## Repository Contents

- `frozenlake_qlearning.py`: Training loop, off-policy Q-table update, evaluation over 100 episodes, Q-table printout, and Pygame rendering demo.
- `experiments.py`: Side-by-side comparison of `is_slippery=True` vs `is_slippery=False` and hyperparameter settings.
- `requirements.txt`: Exact package versions used in the Conda environment.

## Setup (macOS Apple Silicon osx-arm64)

    conda create -n frozenlake_rl python=3.10 -y
    conda activate frozenlake_rl
    pip install gym==0.25.2 numpy==1.23.5 pygame pyglet==1.5.27 tensorflow-macos==2.12.0 protobuf==3.20.3
    pip install --no-deps keras-rl2==1.0.5

## Usage

    conda activate frozenlake_rl
    python frozenlake_qlearning.py
    python experiments.py
