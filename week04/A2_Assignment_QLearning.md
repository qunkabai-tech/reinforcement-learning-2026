# Assignment A2 — Q-Learning for a Warehouse Robot

**Reinforcement Learning for Big Data** · Astana IT University · Instructor: Maxutova Kundyz, PhD

## Overview

You will teach a warehouse robot to deliver boxes with three temporal-difference control methods — SARSA, Q-learning and Expected SARSA — and then learn the same task **offline** from a log of 1,000,000 random robot steps.

| Item | Details |
|---|---|
| Course | Reinforcement Learning for Big Data, Weeks 3–4 |
| Weight | Graded out of 100 points; counts as 20 points of Attestation I (score × 0.2), i.e. 6% of the final grade |
| Learning outcome | LO2 — learn a control policy from experience with on-policy and off-policy TD methods, online and from logged data |
| Format | Individual; Jupyter notebook (Google Colab is fine) |
| Given | Week 4 |
| Deadline | End of Week 5 |
| Submit | `A2_<StudentID>.ipynb` to Moodle and a link to your GitHub repository |

**Scenario.** A robot works in a 6 × 12 warehouse. It starts at **S** and must reach the packing station **G**. **#** are shelves. The bottom row between S and G is a forklift lane **X**: entering it is a crash. Every step costs −1, a crash costs −100 and ends the episode, reaching G ends it with 0. The discount is γ = 0.99.

**Your warehouse.** The starter notebook `A2_QLearning_Warehouse_STUDENT.ipynb` places the 10 shelves from the last 4 digits of your student ID (`STUDENT_SEED`) and builds your personal 1,000,000-row log from the same seed. Every student has a different map and different numbers, so results cannot be copied.

## Tasks

| Part | Task | Points |
|---|---|---|
| A1 | `run_random(env, n_episodes, seed)`: returns and crash flags of the random policy; mean ± 95% CI and crash share over 2,000 episodes | 5 |
| A2 | Describe the MDP: states, actions, rewards, terminal states, γ; why it is an MDP and not a bandit | 5 |
| B | Implement `sarsa`, `q_learning` and `expected_sarsa` (10 points each); pass the sanity check | 30 |
| C1 | 1,000 episodes × 10 seeds for each method; one chart of the smoothed online returns; table of the last-100 mean ± SE | 10 |
| C2 | Greedy evaluation of all runs (success share, steps); greedy arrows of SARSA and Q-learning; explain the different paths and the different rankings | 10 |
| D1 | Explore the log with pandas: episodes, mean length, crash and delivery shares, coverage of (state, action) pairs | 5 |
| D2 | `offline_q_learning(log, n_passes, alpha, gamma)` on 1,000,000 rows; greedy result | 10 |
| D3 | Data-size table: 10k, 30k, 100k, 300k and 1M rows — coverage, greedy return, delivered, time | 5 |
| D4 | Why Q-learning can learn from random data; what SARSA would learn; what happens with unseen (state, action) pairs | 5 |
| E | Written analysis, ≤ 300 words: on- vs off-policy with your results; recommendation for physical robots; one limitation | 15 |
| | **Total** | **100** |

## Grading criteria (100 points)

Every criterion uses your own numbers from your personal warehouse and log. "Partial" means the part is there but has the problem described.

| Part | Criterion | Max | Full marks | Partial | Zero |
|---|---|---|---|---|---|
| A1 | Random baseline | 5 | `run_random` correct; mean return with 95% CI and crash share printed for 2,000 episodes | 2–3: CI missing or crash share computed from returns instead of the episode end | Missing or wrong |
| A2 | MDP description | 5 | Number of states (and reachable ones), 4 actions, the three rewards, terminal vs truncated, γ; why actions change the future | 2–3: correct but incomplete or generic | Missing |
| B | SARSA | 10 | Chooses a′ with ε-greedy before the update and uses Q(s′, a′); no bootstrap after `terminated`, bootstrap after `truncated`; sanity check OK | 5: runs but has a logic error (e.g. uses max, or ignores `terminated`) | Missing or does not run |
| B | Q-learning | 10 | Target r + γ max Q(s′, ·); correct terminal handling; sanity check OK | 5: runs but has a logic error | Missing or does not run |
| B | Expected SARSA | 10 | Target uses the ε-greedy probabilities of all actions in s′ (ties shared); correct terminal handling; sanity check OK | 5: runs but probabilities are wrong | Missing or does not run |
| C1 | Online experiment | 10 | 1,000 episodes × 10 seeds for each method; one chart with smoothed means, legend and axis labels; last-100 table with SE | 5: fewer runs or episodes, or chart / table incomplete | Missing |
| C2 | Greedy paths | 10 | Success share and mean steps for all three; two maps with arrows; explains why Q-learning's path is shorter but its online return is lower, using the idea of on-/off-policy targets | 5: numbers and maps without a correct explanation | Missing |
| D1 | Log exploration | 5 | All five statistics computed with pandas, coverage as a share of (free state, action) pairs | 2–3: some statistics missing or wrong | Missing |
| D2 | Offline Q-learning | 10 | Correct update over all rows for 3 passes, terminal rows not bootstrapped; runs in well under a minute; greedy result reported | 5: runs but has an error, or uses `iterrows` and only a part of the log | Missing or wrong |
| D3 | Data size | 5 | Full table for the five sizes; comment on where the policy starts to work | 2–3: table incomplete or no comment | Missing |
| D4 | Off-policy from logs | 5 | Off-policy target explained; SARSA would learn the random policy's values; unseen pairs keep the initial value and can mislead the greedy policy | 2–3: one or two of the three points | Missing |
| E1 | On- vs off-policy | 5 | Difference explained with numbers from C and D | 2–3: correct but no numbers | Missing or wrong |
| E2 | Recommendation | 5 | Chooses a method and ε for learning on physical robots and supports it with the online returns | 2–3: choice without numbers | Missing |
| E3 | Limitation | 5 | One relevant limitation and a concrete fix | 2–3: generic limitation | Missing |
| | **Total** | **100** | | | |

**Deductions**

- The notebook does not run from top to bottom (*Runtime → Run all*): −10.
- `STUDENT_SEED` is not the last 4 digits of your student ID: the work is returned and graded only after it is fixed, −20.
- The environment cell or the function signatures were changed: −10.
- Late submission: −10% per day; more than 3 days late gets 0.
- Copied code or text, or code you cannot explain at the oral check: 0 for the whole assignment.

## Control questions (answer in the last cells of the notebook)

Answer each question in 2–4 sentences, using your own numbers where asked. The answers are part of the oral check: the instructor may ask any of them in the practice session. If you cannot explain your answers or your code, the assignment may get 0 (see Rules).

1. Write the Q-learning update and name each term. What makes it off-policy?
2. What is the only difference between the SARSA and Q-learning code? Show the line.
3. Why do we not bootstrap after `terminated`, but we do after `truncated`? What goes wrong if we treat the time limit as terminal?
4. In your C1 chart, which algorithm has the lowest online return and why, although it finds the shortest path?
5. What does Expected SARSA average over, and why does it usually have lower variance than SARSA?
6. Your log has 1,000,000 rows. How many episodes, what share crashed, and what is the coverage? Why does coverage matter for offline learning?
7. With 10,000 rows the offline policy may fail, with 100,000 it works. Give two ways to need less data.

## Rules

- Individual work. Discussion is allowed; code and text must be your own.
- Declare AI tool use in the last cell of the notebook. Uncited code from other sources counts as cheating and gets 0.
- The instructor may ask you to explain your code in the practice session. If you cannot explain it, the assignment may get 0.
- Do not change the environment cell, function names or signatures — they are used for checking.

**Hints.** Part C takes about 15–30 seconds in Colab, Part D about 10–20 seconds. Start from the Week 3 practice notebook (TD(0)) and the Week 4 lecture: the three algorithms differ only in one line, the TD target. Treat `terminated` and `truncated` differently from the start — most mistakes in this assignment come from that.
