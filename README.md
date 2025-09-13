# Texas Hold'em AI Agent

A comprehensive Texas Hold'em poker AI agent project implementing multiple reinforcement learning algorithms including MCTS, Deep CFR, PPO, and NFSP.

## Project Structure

```
final_project-1/
├── agents/                    # AI agent implementations
│   ├── agent.py              # Base agent class
│   ├── mcts_agent.py         # Monte Carlo Tree Search agent
│   ├── deepcfr_agent.py      # Deep Counterfactual Regret Minimization
│   ├── ppo_agent.py          # Proximal Policy Optimization
│   ├── joe_agent.py          # Custom agent implementation
│   └── random_player.py      # Random baseline player
├── game/                      # Game engine and logic
│   ├── engine/               # Core game engine components
│   ├── game.py               # Main game interface
│   └── players.py            # Player management
├── train_*.py                # Training scripts for different algorithms
├── start_game.py             # Game launcher
└── requirements.txt          # Python dependencies
```

## Features

- **Multiple AI Algorithms**: Implementation of state-of-the-art poker AI algorithms
- **Complete Game Engine**: Full Texas Hold'em poker game implementation
- **Training Scripts**: Ready-to-use training pipelines for each algorithm
- **Baseline Comparisons**: Pre-trained baseline agents for evaluation
- **Comprehensive Logging**: Detailed training and game logs

## Installation

1. Clone the repository:
```bash
git clone <your-repository-url>
cd final_project-1
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training Agents

Train different AI agents using the provided scripts:

```bash
# Train MCTS agent
python train_mcts.py

# Train Deep CFR agent
python train_deepcfr.py

# Train PPO agent
python train_ppo.py

# Train NFSP agent
python train_nfsp.py
```

### Playing Games

Start a game with trained agents:

```bash
python start_game.py
```

### Evaluation

Evaluate agent performance:

```bash
python evaluate_mcts.py
```

## Algorithms Implemented

- **MCTS (Monte Carlo Tree Search)**: Tree-based search algorithm for decision making
- **Deep CFR**: Deep learning variant of Counterfactual Regret Minimization
- **PPO (Proximal Policy Optimization)**: Policy gradient reinforcement learning
- **NFSP (Neural Fictitious Self-Play)**: Self-play learning algorithm

## Requirements

- Python 3.8+
- PyTorch
- NumPy
- Additional dependencies listed in requirements.txt

## License

This project is licensed under the MIT License - see the LICENSE.md file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
