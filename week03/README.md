# Week 3 — Tabular RL: Policy Evaluation from Experience

**Topic:** model-free prediction. Monte Carlo (first-visit, every-visit, constant-α), temporal-difference learning TD(0), the TD error, n-step TD; DP vs MC vs TD.

**Reading:** Sutton & Barto, *Reinforcement Learning: An Introduction*, Sections 5.1–5.2, 6.1–6.3, 7.1.

## Lecture
| File | What it is |
|---|---|
| [Week03_Lecture_MC_TD.pdf](Week03_Lecture_MC_TD.pdf) | Lecture slides |
| [Week03_Lecture_Notes_EN.pdf](Week03_Lecture_Notes_EN.pdf) | Lecture notes (read after the lecture) |
| [Week03_MC_vs_TD_Video.mp4](Week03_MC_vs_TD_Video.mp4) | Video (69 s): how Monte Carlo and TD learn the values step by step |

## Practice
| File | What it is |
|---|---|
| [Week03_Practice_MC_TD.ipynb](Week03_Practice_MC_TD.ipynb) | Practice notebook: random walk, MC vs TD(0), Blackjack with first-visit MC · [Open in Colab](https://colab.research.google.com/github/qunkabai-tech/reinforcement-learning-2026/blob/main/week03/Week03_Practice_MC_TD.ipynb) |
| [week03_mc_td.py](week03_mc_td.py) | All code from the lecture slides in one file |

Expected results: after 100 episodes of the random walk, TD(0) with α = 0.05 has an error of about **0.036**, the best Monte Carlo (α = 0.02) about **0.076**. Blackjack (policy “stick on 20 or 21”, 500,000 games): V = +0.44 for sum 20 and +0.89 for sum 21 when the dealer shows 10.

## Self-check questions
1. What is bootstrapping? Which of DP, MC and TD bootstrap?
2. State s is visited at t = 2 and t = 5 with returns 4 and 1. What do first-visit and every-visit MC use?
3. V(S) = 2, R = 1, V(S′) = 3, γ = 0.9, α = 0.1. Compute δ and the new V(S).
4. Why does MC not work for continuing tasks?
5. Why does TD learn faster than MC on the random walk?

## How to run
- **Colab:** click *Open in Colab* above, then run the cells one by one (Shift + Enter). The first cell installs `gymnasium`.
- **Your computer:** `pip install numpy matplotlib gymnasium`, then `python week03_mc_td.py` (about 40 seconds).
