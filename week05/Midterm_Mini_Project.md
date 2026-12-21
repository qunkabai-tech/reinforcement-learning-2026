# Midterm Mini-Project — Inventory Control for a Retail Chain

**Reinforcement Learning for Big Data** · Astana IT University · Instructor: Maxutova Kundyz, PhD

## Overview

You will turn three years of sales data from 300 stores into a Markov decision process, solve it with dynamic programming, learn it without a model with Q-learning, scale it with linear function approximation, and compare all of them with the ordering rule that store managers use today.

| Item | Details |
|---|---|
| Course | Reinforcement Learning for Big Data, Weeks 1–5 |
| Weight | Graded out of 100 points; the score × 0.4 gives the **Midterm (40 points) of Attestation I**, i.e. 12% of the final grade |
| Learning outcomes | LO1–LO3 — formulate a business problem as an MDP; solve it with DP when a model is available; learn it from data with TD control; use value function approximation |
| Format | Individual mini-project: Jupyter notebook (Google Colab is fine) + oral defense |
| Given | Week 5 |
| Submission | Before your defense: `Midterm_<StudentID>.ipynb` to Moodle and a link to your GitHub repository |
| Defense | Week 6 practice session, about 10 minutes per student |

**Scenario.** A retail chain sells one product. Every morning a store manager sees the stock on the shelf (0–20 units) and the weekday and decides how many units to order (0–10). The order arrives at once; the shelf holds at most 20 units, and units that do not fit are paid for but wasted. Price +10 per unit sold, purchase cost −6 per unit ordered, a fixed cost −5 for any order, a holding cost per unit left in the evening and a penalty per unit of lost demand. Discount γ = 0.95.

**Your data.** The starter notebook `Midterm_Inventory_RL_STUDENT.ipynb` generates your personal sales log (300 stores × 1,095 days = 328,500 rows: `store, date, weekday, demand`) and your holding and lost-sales costs from the last 4 digits of your student ID (`STUDENT_SEED`). Every student has a different demand pattern and different costs, so results cannot be copied.

## Tasks

| Part | Task | Points |
|---|---|---|
| A1 | Demand statistics per weekday with pandas; bar chart; share of days above 20 | 5 |
| A2 | `demand_distribution(log)`: P(demand \| weekday) as a 7 × 21 array; heatmap | 5 |
| B1 | `build_model(P)`: expected reward R (147 × 11) and transitions T (147 × 11 × 147) | 10 |
| B2 | `value_iteration(R, T)`: V, policy, number of sweeps; policy table; describe the pattern | 10 |
| B3 | Evaluate DP against the rule "order up to S" for S = 8, 10, 12, 14; money gained per store per year | 5 |
| C1 | `q_learning_inventory(log, …)`: Q-learning that samples demand from the log; ε and α schedules; learning curve data | 15 |
| C2 | Learning-curve chart with the DP and best-rule levels | 5 |
| C3 | Profit as % of DP; share of states with the same action as DP; explanation | 5 |
| D1 | `features(stock, weekday)`: 18 features | 5 |
| D2 | `linear_q_learning(log, …)`: semi-gradient Q-learning with a linear model per action | 15 |
| D3 | Summary table of all policies (profit ± SE, % of DP, number of parameters); D4 answer on generalisation | 5 |
| E | Final report for the operations director, ≤ 400 words: results in money, recommendation for 2,000 products, two limitations | 15 |
| | **Total** | **100** |

## Grading criteria (100 points)

Every criterion uses your own numbers. "Partial" means the part is there but has the problem described.

| Part | Criterion | Max | Full marks | Partial | Zero |
|---|---|---|---|---|---|
| A1 | Log statistics | 5 | Mean and std per weekday with `groupby`, labelled bar chart, share of days above 20 | 2–3: chart or a statistic missing; loops over rows | Missing |
| A2 | Demand distribution | 5 | Correct 7 × 21 array, demand above 20 counted as 20, rows sum to 1, heatmap with labels | 2–3: small error (e.g. demand above 20 dropped) | Missing or wrong |
| B1 | Model from data | 10 | R and T correct for all states and actions using `step`; T rows sum to 1 | 5: shape correct but an error in reward or next state | Missing or wrong |
| B2 | Value iteration | 10 | Vectorised sweeps `R + γ T V` until the change is below θ; sweeps reported; policy table; the (s, S) / threshold pattern described with weekday differences | 5: runs but no table or no description | Missing or does not converge |
| B3 | Comparison with the rule | 5 | Table for DP and four rules with ± SE; gain per store per year and for 300 stores | 2–3: table without the money calculation | Missing |
| C1 | Q-learning | 15 | Samples demand only from the log by weekday; ε from 1.0 to 0.05 over half of the steps; α = 1/N^0.6; correct target; 1,000,000 steps; learning-curve points stored | 7–8: runs but one schedule or the target is wrong, or far fewer steps | Missing or uses P / R / T |
| C2 | Learning curve | 5 | Chart with both reference lines, axis labels and legend | 2–3: reference lines or labels missing | Missing |
| C3 | Comparison with DP | 5 | % of DP and agreement share; explains rarely visited states and near-equal actions | 2–3: numbers without explanation | Missing |
| D1 | Features | 5 | Exactly the 18 features in the stated order | 2–3: a feature missing or wrongly scaled | Missing |
| D2 | Linear Q-learning | 15 | Weights (11 × 18); semi-gradient update of the taken action only; target with max over actions; decreasing α; features pre-computed | 7–8: runs but updates all actions, or wrong target | Missing or does not learn |
| D3 | Summary and D4 | 5 | Table with all four policies and parameter counts; D4 explains generalisation, the smoothness assumption and when it fails | 2–3: table or explanation incomplete | Missing |
| E1 | Results in money | 5 | Correct per-store and 300-store figures from own results | 2–3: figures without context | Missing |
| E2 | Recommendation | 5 | Method for 2,000 products justified by scaling, data needs and computing time | 2–3: choice without justification | Missing |
| E3 | Limitations | 5 | Two relevant limitations, each with a concrete fix | 2–3: one limitation, or no fixes | Missing |
| | **Total** | **100** | | | |

**Deductions**

- The notebook does not run from top to bottom (*Runtime → Run all*): −10.
- `STUDENT_SEED` is not the last 4 digits of your student ID: the work is returned and graded only after it is fixed, −20.
- The given cells or the function signatures were changed: −10.
- Late submission: −10% per day; more than 3 days late gets 0.
- Copied code or text: 0 for the whole midterm.

## Oral defense (Week 6 practice)

The defense checks that the work is yours. It takes about 10 minutes:

1. **Run** (2 min): you open your notebook, set `STUDENT_SEED`, and show that Part B runs and prints your policy table.
2. **Explain** (5 min): the instructor points at one function you wrote (for example `build_model` or the update line in C1 or D2) and asks you to explain it line by line.
3. **Questions** (3 min): two or three of the defense questions below.

The defense does not add points; it confirms them. If you cannot explain your own code or results, the instructor may reduce the score of that part to 0 or, in clear cases of copied work, give 0 for the whole midterm.

## Defense questions (prepare short answers)

1. Write your MDP: states, actions, reward, transition, γ. Why is the weekday part of the state?
2. How did you estimate the model from data, and what is this approach called? What can go wrong?
3. Why does value iteration need about 300 sweeps here, but only 4 in the 4 × 4 gridworld?
4. In Q-learning, why does α = 1/N(s, a)^0.6 work better than a constant α here?
5. Your Q-learning agrees with DP in only part of the states but earns almost the same. Explain.
6. What is the semi-gradient update, and why is it called "semi"?
7. Your company has 2,000 products and a shelf of 200 units. Which part of your project still works, and what must change?

## Rules

- Individual work. Discussion of ideas is allowed; code and text must be your own.
- Declare AI tool use in the last cell of the notebook. Uncited code from other sources counts as cheating and gets 0.
- Do not change the given cells, function names or signatures — they are used for checking.

**Hints.** The whole notebook runs in about 1 minute in Colab (Q-learning and linear Q-learning about 15–30 seconds each). Reuse your Week 2 value iteration, the Week 3 TD update and the A2 Q-learning loop: the new parts are building the model from data and the linear model. Test every function on a small number of steps first (for example `n_steps=50_000`).
