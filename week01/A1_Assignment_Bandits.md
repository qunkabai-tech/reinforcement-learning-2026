# Assignment A1 — Bandits on a Large Click Log

**Reinforcement Learning for Big Data** · Astana IT University · Instructor: Maxutova Kundyz, PhD

> 📄 PDF version: [A1_Assignment_Bandits.pdf](A1_Assignment_Bandits.pdf) · Starter notebook: [A1_Bandits_Click_Log_STUDENT.ipynb](A1_Bandits_Click_Log_STUDENT.ipynb) · [▶ Open in Google Colab](https://colab.research.google.com/github/qunkabai-tech/reinforcement-learning-2026/blob/main/week01/A1_Bandits_Click_Log_STUDENT.ipynb)

## Overview

You will compare three bandit algorithms — ε-greedy, UCB1 and Thompson sampling — on a 5-million-row click log, online in simulation and offline with the replay method.

| Item | Details |
|---|---|
| Course | Reinforcement Learning for Big Data, Week 1–2 |
| Weight | Graded out of 100 points; counts as 20 points of Attestation I (score × 0.2), i.e. 6% of the final grade |
| Learning outcome | LO1 — formulate a decision problem as a bandit and evaluate bandit algorithms |
| Format | Individual; Jupyter notebook (Google Colab is fine) |
| Deadline | End of Week 2 |
| Submit | `A1_<StudentID>.ipynb` to Moodle and a link to your GitHub repository |

**Scenario.** An e-commerce site has 20 banners. For one month the old system chose a banner uniformly at random for every impression and logged whether the user clicked. Three banners are strong and close to each other, which makes the problem harder than in class.

**Data.** The starter notebook `A1_Bandits_Click_Log_STUDENT.ipynb` generates your personal log from the last 4 digits of your student ID (`STUDENT_SEED`). Columns: `impression_id`, `day`, `banner`, `click`, `propensity`. Every student has different numbers, so results cannot be copied.

## Tasks

| Part | Task | Points |
|---|---|---|
| A1 | `banner_stats(log)`: impressions, clicks, CTR and 95% CI per banner; bar chart with error bars | 10 |
| A2 | Best banner by the log; do the top CIs overlap; clicks lost by the random policy | 5 |
| B | Implement `EpsilonGreedy`, `UCB` and `ThompsonSampling` (10 points each); pass the sanity check | 30 |
| C1 | `run_experiment`: 50,000 rounds × 10 seeds; plot mean cumulative regret ± 1 SE for the three agents | 15 |
| C2 | Sensitivity table: ε ∈ {0.01, 0.05, 0.1, 0.2}, c ∈ {0.25, 0.5, 1, 2}; explain the best setting | 10 |
| D1 | `replay_evaluate(agent, log)` on the first 2,000,000 rows; compare with the random policy | 10 |
| D2 | Why only ~1/K of rows are usable; what is needed if logging was not uniform | 5 |
| E | Written analysis, ≤ 300 words: formal bandit formulation and what would make it an MDP; which agent to deploy, backed by your numbers; one limitation | 15 |
| | **Total** | **100** |

## Grading criteria (100 points)

Every criterion uses your own numbers from your personal log. "Partial" means the part is there but has the problem described.

| Part | Criterion | Max | Full marks | Partial | Zero |
|---|---|---|---|---|---|
| A1 | `banner_stats` and chart | 10 | Correct impressions, clicks, CTR and 95% CI for all 20 banners, sorted by CTR; bar chart with error bars and labelled axes | 5: small error in the CI or sorting, or chart without error bars or labels | Missing or wrong |
| A2 | Reading the log | 5 | Names the best banner, says whether the top CIs overlap, gives the number of clicks lost by the random policy | 2–3: only part answered, or no numbers | Missing |
| B | ε-greedy | 10 | Random banner with probability ε, otherwise greedy with random tie-breaking; sanity check OK | 5: runs but has a logic error | Missing or does not run |
| B | UCB1 | 10 | Untried banners first, then argmax of Q + c·√(ln t / N); sanity check OK | 5: runs but has a logic error | Missing or does not run |
| B | Thompson sampling | 10 | Samples from Beta(α, β), chooses the largest; updates α on click and β on no click; sanity check OK | 5: runs but has a logic error | Missing or does not run |
| C1 | Online experiment | 15 | `run_experiment` returns shape (10, 50000) with cumulative expected regret; one chart of the three agents with mean ± 1 SE, legend and axis labels | 7–8: regret correct but chart incomplete, or fewer runs or rounds | Missing or wrong regret |
| C2 | Parameter sensitivity | 10 | Table of all 8 settings (mean ± SE); names the best setting; explains why too little and too much exploration both hurt | 5: table incomplete or explanation generic | Missing |
| D1 | Replay evaluation | 10 | Uses a row only when the agent matches the logged banner and updates only then; first 2,000,000 rows; three agents compared with the random CTR | 5: small error, e.g. updates on unmatched rows | Missing or wrong |
| D2 | Limits of replay | 5 | Explains the 1/K share of usable rows; says replay is biased for non-uniform logging; names propensities / IPS as the fix | 2–3: one of the points correct | Missing |
| E1 | Formulation | 5 | Actions, reward, why it is a bandit (no state transitions), one concrete change that makes it an MDP | 2–3: correct but generic | Missing or wrong |
| E2 | Recommendation | 5 | Chooses an algorithm and parameters and supports the choice with numbers from Parts C and D | 2–3: choice without numbers | Missing |
| E3 | Limitation | 5 | One relevant limitation explained, e.g. CTRs that change over the 30 days | 2–3: generic limitation | Missing |
| | **Total** | **100** | | | |

**Deductions**

- The notebook does not run from top to bottom (*Runtime → Run all*): −10.
- `STUDENT_SEED` is not the last 4 digits of your student ID: the work is returned and graded only after it is fixed, −20.
- Late submission: −10% per day; more than 3 days late gets 0.
- Copied code or text, or code you cannot explain at the oral check: 0 for the whole assignment.

## Control questions (answer in the last cells of the notebook)

Answer each question in 2–4 sentences, using your own numbers where asked. The answers are part of the oral check: the instructor may ask any of them in the practice session. If you cannot explain your answers or your code, the assignment may get 0 (see Rules).

1. What are the actions and the reward in your problem? Why is it a bandit and not a full MDP?
2. Write the incremental update Q ← Q + (1/N)(R − Q) and explain each term. Why do we not need to store all past rewards, and why does this matter for a 5-million-row log?
3. In your ε-greedy run, what fraction of the 50,000 rounds went to the best banner? How does this fraction change when ε goes from 0.01 to 0.2, and why?
4. Explain the bonus term c·√(ln t / N(a)) in UCB. What happens to the bonus of a banner that has not been shown for a long time? Why was a small c best on your data?
5. In Thompson sampling, a banner was shown 1,000 times and clicked 50 times. What are its α and β, and what is the posterior mean CTR? Why does a banner with few impressions still get tried?
6. Why does the replay method use only about 1/20 of the log? What would go wrong if the old system had shown one banner in 50% of impressions, and how would you fix it?
7. Your log has a `day` column. How would you check whether the CTRs change during the month, and how would you change your best agent if they do?

## Rules

- Individual work. Discussion is allowed; code and text must be your own.
- Declare AI tool use in the last cell of the notebook. Uncited code from other sources counts as cheating and gets 0.
- The instructor may ask you to explain your code in the practice session. If you cannot explain it, the assignment may get 0.
- Do not change function names or signatures — they are used for checking.

**Hints.** Running Part C takes about 1–2 minutes in Colab; use `T=20_000` for C2. Part D on 2 million rows takes about 1 minute per agent. Start with the Week 1 practice notebook — it uses the same interface.
