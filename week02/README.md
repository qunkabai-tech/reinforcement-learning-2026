# Week 2 — Tabular MDP Planning

**Topic:** Markov decision processes, returns and values, Bellman equations, dynamic programming (policy evaluation, policy iteration, value iteration).

**Reading:** Sutton & Barto, *Reinforcement Learning: An Introduction*, Chapters 3–4.

## Lecture
| File | What it is |
|---|---|
| [Week02_Lecture_Tabular_MDP_Planning.pdf](Week02_Lecture_Tabular_MDP_Planning.pdf) | Lecture slides |
| [Week02_Lecture_Notes_EN.pdf](Week02_Lecture_Notes_EN.pdf) | Lecture notes (read after the lecture) |
| [Week02_Agent_Planning_Video.mp4](Week02_Agent_Planning_Video.mp4) | Video (75 s): how an agent plans its path with value iteration |

## Practice
| File | What it is |
|---|---|
| [Week02_Practice_MDP_DP.ipynb](Week02_Practice_MDP_DP.ipynb) | Practice notebook: gridworld, policy evaluation, value iteration, FrozenLake · [Open in Colab](https://colab.research.google.com/github/qunkabai-tech/reinforcement-learning-2026/blob/main/week02/Week02_Practice_MDP_DP.ipynb) |
| [week02_mdp_dp.py](week02_mdp_dp.py) | All code from the lecture slides in one file |

Expected results: random policy — 167 sweeps, values from 0 to −22; value iteration — 4 sweeps; FrozenLake — the value-iteration policy reaches the goal in about **75%** of episodes (random actions: about 1%).

## Assignment
**Assignment 1 (20 points) is due this week.** The task and the notebook are in the [week01](../week01) folder.

## How to run
- **Colab:** click *Open in Colab* above, then run the cells one by one (Shift + Enter).
- **Your computer:** `pip install numpy gymnasium`, then `python week02_mdp_dp.py`.
