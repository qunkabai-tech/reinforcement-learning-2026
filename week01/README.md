# Week 1 — Introduction to Reinforcement Learning

**Reading:** Sutton & Barto, *Reinforcement Learning: An Introduction*, Chapter 1 and Sections 2.1–2.7

## Lecture

- Slides, hour 1 — Introduction to RL: [Week01_Introduction_to_Reinforcement_Learning.pdf](Week01_Introduction_to_Reinforcement_Learning.pdf)
- Slides, hour 2 — 1.1 Multi-armed and contextual bandits: [Week01_Lecture_1.1_Bandits.pdf](Week01_Lecture_1.1_Bandits.pdf)
- Lecture notes (summary of the book chapters, with self-check questions): [Week01_Lecture_Notes_EN.md](Week01_Lecture_Notes_EN.md) · [PDF with figures](Week01_Lecture_Notes_EN.pdf)
- Full lecture notes (Lecture 1 of the course notes, PDF): [Week01_Lecture_Notes_Full_EN.pdf](Week01_Lecture_Notes_Full_EN.pdf)
- Code from lecture 1.1: [bandits_week1.py](bandits_week1.py) — ε-greedy, UCB, Thompson sampling, replay evaluation, LinUCB

## Practice — Bandits on a click log

Notebook: [Week01_Practice_Bandits.ipynb](Week01_Practice_Bandits.ipynb)

**[▶ Open in Google Colab](https://colab.research.google.com/github/qunkabai-tech/reinforcement-learning-2026/blob/main/week01/Week01_Practice_Bandits.ipynb)** — no installation needed. Then *File → Save a copy in Drive* to keep your work.

| Session | Parts of the notebook |
|---|---|
| Monday (2 h) | Part 1 — generate and explore a 1M-row click log · Part 2 — code ε-greedy, UCB, Thompson sampling |
| Wednesday (1 h) | Part 3 — compare the agents by regret · Part 4 — replay evaluation on the log · Assignment A1 handed out |

## Assignment A1 — Bandits on a large click log (100 points, deadline: end of Week 2)

- Task, grading criteria and control questions: [A1_Assignment_Bandits.md](A1_Assignment_Bandits.md)
- Starter notebook: [A1_Bandits_Click_Log_STUDENT.ipynb](A1_Bandits_Click_Log_STUDENT.ipynb) · **[▶ Open in Google Colab](https://colab.research.google.com/github/qunkabai-tech/reinforcement-learning-2026/blob/main/week01/A1_Bandits_Click_Log_STUDENT.ipynb)**
- Put the last 4 digits of your student ID in `STUDENT_SEED`, answer the 7 control questions at the end, and submit `A1_<StudentID>.ipynb` to Moodle.

## How to run the lecture code

```bash
pip install numpy
python bandits_week1.py
```

It compares the agents on a simulated banner click log (20,000 visitors, 30 runs) and prints the regret of each one, then the replay CTR of Thompson sampling. Takes about 15 seconds.

## Bandit datasets (optional, for projects)

- **Simulation** — used in our practice: we generate the click log ourselves.
- **Open Bandit Dataset** (ZOZOTOWN fashion e-commerce, ~26M rows): small sample at [st-tech/zr-obp](https://github.com/st-tech/zr-obp), `pip install obp`.
- **Yahoo! R6** (Front Page Today Module news clicks): request through Yahoo Webscope for academic use.
