# Week 1 — Introduction to Reinforcement Learning

**Reading:** Sutton & Barto, *Reinforcement Learning: An Introduction*, Chapter 1 and Sections 2.1–2.7

## Materials

- Lecture slides, hour 1 — Introduction to RL: [Week01_Introduction_to_Reinforcement_Learning.pdf](Week01_Introduction_to_Reinforcement_Learning.pdf)
- Lecture slides, hour 2 — 1.1 Multi-armed and contextual bandits: [Week01_Lecture_1.1_Bandits.pdf](Week01_Lecture_1.1_Bandits.pdf)
- Lecture notes (summary of the book chapters, with self-check questions): [Week01_Lecture_Notes_EN.md](Week01_Lecture_Notes_EN.md)
- Code from lecture 1.1 (bandits): [bandits_week1.py](bandits_week1.py) — ε-greedy, UCB, Thompson sampling, replay evaluation, LinUCB

## How to run the code

```bash
pip install numpy
python bandits_week1.py
```

It compares the agents on a simulated banner click log (20,000 visitors, 30 runs) and prints the regret of each one, then the replay CTR of Thompson sampling. Takes about 15 seconds.

## Bandit datasets (optional, for projects)

- **Simulation** — used in our practice: we generate the click log ourselves.
- **Open Bandit Dataset** (ZOZOTOWN fashion e-commerce, ~26M rows): small sample at [st-tech/zr-obp](https://github.com/st-tech/zr-obp), `pip install obp`.
- **Yahoo! R6** (Front Page Today Module news clicks): request through Yahoo Webscope for academic use.
