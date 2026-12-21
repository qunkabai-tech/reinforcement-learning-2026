# Methodological Guidelines for the Midterm Mini-Project — Inventory Control for a Retail Chain

**Reinforcement Learning for Big Data** · Astana IT University · Instructor: Maxutova Kundyz, PhD

These guidelines explain **how** to complete the midterm step by step: what to read, what each part checks, how to structure your code, how to check your results, how to prepare for the defense and how to submit. They do not contain the solution. Read them together with the task text (`Midterm_Mini_Project.pdf`) and the starter notebook (`Midterm_Inventory_RL_STUDENT.ipynb`).

## 1. Purpose and learning outcomes

The midterm brings Weeks 1–5 together in one business problem. After completing it you should be able to:

- explore a large log with pandas and estimate a probability distribution from data;
- formulate a business decision (how much to order) as an **MDP**: states, actions, rewards, transitions, discount;
- build a **model from data** and solve it with **value iteration** (Week 2);
- learn the same task **without a model** with **Q-learning** that samples from the log (Weeks 3–4);
- replace the Q-table with a **linear function approximator** and explain why this scales (Week 5);
- compare methods fairly and explain the result **in money** to a manager;
- defend your own code orally.

## 2. Preparation (before you start)

| What | Where | Time |
|---|---|---|
| Lecture 2: Bellman equations, value iteration; Week 2 practice (gridworld, FrozenLake) | GitHub `week02` | 1.5 h |
| Lecture 3: TD error, batch TD and the certainty-equivalence model | GitHub `week03` | 1 h |
| Lecture 4 and your Assignment A2: the Q-learning loop | GitHub `week04` | 1 h |
| Lecture 5: linear value function approximation, semi-gradient updates, the deadly triad | GitHub `week05` | 1.5 h |
| Sutton & Barto, Sections 4.4, 6.5, 9.3–9.5, 10.1 | incompleteideas.net/book/RLbook2020.pdf | 2 h |

Most of the code you need already exists in your earlier work: value iteration (Week 2 practice), the Q-learning loop (A2) and the TD update (Week 3 practice). The new parts are **building the model from data** (B1) and the **linear model** (D).

## 3. Recommended timeline (about 20 hours of independent work)

| Day | Work | Parts |
|---|---|---|
| 1 | Set `STUDENT_SEED`, read the given code, explore the log, demand distribution | A |
| 2 | `build_model` and its checks | B1 |
| 3 | Value iteration, policy table, comparison with the rules | B2, B3 |
| 4 | Q-learning from the log, learning curve | C |
| 5 | Features and linear Q-learning, summary table | D |
| 6 | Final report; answers to the defense questions | E, defense |
| 7 | *Runtime → Restart and run all*, final check, submit; practise explaining your code aloud | — |

## 4. Setting up and reading the given code

1. Open the starter notebook in Google Colab (link in `week05/README.md`) and choose *File → Save a copy in Drive*.
2. Set `STUDENT_SEED` to **the last 4 digits of your student ID**. The notebook stops until you do. The given cell prints your personal costs `HOLD` and `LOST` — write them down, you will need them in the report.
3. Read the given cell carefully before you write anything. You must understand three things:
   - `step(stock, weekday, order, demand)` is **one day of the business**. It returns the next stock, the next weekday and the profit. Use it everywhere — in B1, C and D — so that all methods solve exactly the same problem.
   - `state(stock, weekday) = weekday · 21 + stock` turns the pair into one index 0–146 for the tables.
   - `evaluate_policy(policy)` tests any policy on new simulated years with the **true** (hidden) demand. A policy is a function `policy(stock, weekday) -> order`. Use it only for evaluation, never inside learning.

## 5. Part A — the sales log (10 points)

**What it checks:** working with a large table without Python loops, and estimating a distribution.

- **A1.** `log.groupby("weekday")["demand"].agg(["mean", "std"])` gives the statistics in one line. For the chart use `plt.bar` with weekday names and label both axes. The share of days above 20 is `(log["demand"] > 20).mean()`.
- **A2.** For each weekday, count how often each demand value 0–20 occurs. Demand above 20 is put into the last bin (`np.minimum(demand, 20)`). `np.bincount(values, minlength=21)` counts quickly; divide by the total so that each row sums to 1. Show `P` with `plt.imshow` and label the axes.

**Self-check.** The weekday with the highest mean demand must also have its probability mass furthest to the right in the heatmap.

## 6. Part B — model-based: DP on the estimated MDP (25 points)

**What it checks:** that you can turn data into a model and solve it — the planning side of RL.

**B1 — structure of `build_model(P)`:**

    R ← zeros(147, 11);  T ← zeros(147, 11, 147)
    for weekday in 0..6, stock in 0..20:
        s ← state(stock, weekday)
        for order in 0..10:
            for demand in 0..20 with P[weekday, demand] > 0:
                next_stock, next_weekday, profit ← step(stock, weekday, order, demand)
                R[s, order]                                  += P · profit
                T[s, order, state(next_stock, next_weekday)] += P

- R is an **expected** reward: the profit of each possible demand times its probability.
- Check: `np.allclose(T.sum(axis=2), 1)`. If a row sums to less than 1, a demand value was skipped.
- This is the **certainty-equivalence model** from Lecture 3: we act as if the estimated probabilities were the true ones.

**B2 — value iteration.** Do not loop over states: one sweep is one NumPy line, `Q = R + gamma * T @ V` (shape 147 × 11), then `V_new = Q.max(axis=1)`. Stop when `np.abs(V_new - V).max() < theta`. Expect a few hundred sweeps (γ = 0.95, a task without end). Print the policy as a 7 × 21 table (`pi.reshape(7, 21)`).

**How to describe the pattern.** Look at each row: up to which stock does it order, and up to which level does it fill the shelf? Compare the busiest and the quietest weekday. Why does it never order 1 or 2 units? (Think about the fixed cost of 5.) This is the **(s, S) policy** of inventory theory.

**B3.** Write the rule as a function: `lambda stock, wd: min(10, S - stock) if stock < S else 0`. Put all results into one DataFrame. "Per store per year" = (DP profit − best rule) × 365; then × 300 for the chain.

## 7. Part C — model-free: Q-learning from the log (25 points)

**What it checks:** that you can learn a policy from **samples only** and judge how good it is.

**The rule of this part:** do not use `P`, `R`, `T` or `pi_dp` inside `q_learning_inventory`. The agent only sees the log.

**Structure:**

    by_weekday ← seven NumPy arrays of historical demands (prepare BEFORE the loop)
    Q ← zeros(147, 11);  N ← zeros(147, 11);  stock, weekday ← 10, 0
    for i in 0 .. n_steps−1:
        s ← state(stock, weekday)
        ε ← max(0.05, 1 − i / (0.5 · n_steps))
        a ← random order with probability ε, else argmax Q[s]
        demand ← a random element of by_weekday[weekday]
        next_stock, next_weekday, r ← step(stock, weekday, a, demand)
        N[s, a] += 1;  α ← 1 / N[s, a]^0.6
        Q[s, a] += α (r + γ max Q[next state] − Q[s, a])
        move to the next state
        every eval_every steps: store (i + 1, evaluate_policy(greedy, runs=20)[0])

- There is **no terminal state**: the business continues every day, so always bootstrap.
- Why α = 1/N^0.6? Daily profit is noisy; a decreasing step size averages more samples. Compare Lecture 1 (sample averages) and Lecture 3 (constant α).
- Selecting rows from the DataFrame inside the loop (`log[log.weekday == w].sample()`) is far too slow. Seven arrays prepared once make 1,000,000 steps take 15–30 seconds.
- Test first with `n_steps=50_000`: the code must run; the policy will still be poor.

**C2.** Draw the learning curve with `plt.plot` and two `plt.axhline` lines (DP and the best rule). The curve should rise above the rule level and approach DP.

**C3.** Agreement = `(Q.argmax(axis=1) == pi_dp).mean()`. Do not be surprised if it is only 50–80% while the profit is about 98–99% of DP — explain why (rarely visited states; actions with almost equal value).

## 8. Part D — linear function approximation (25 points)

**What it checks:** that you understand how a parametric model replaces a table and how the semi-gradient update works.

**D1.** With u = stock / 20, the 18 features are: [1, u, u², u³] (4), a one-hot weekday (7), and the one-hot weekday multiplied by u (7). Scaling the stock to 0–1 keeps the features of similar size, which makes learning stable.

**D2. The update in words:** compute the features of the current state once; the Q-values of all actions are `W @ f` (11 numbers); after the step, the target is r + γ · the largest Q-value of the next state; change **only the row of the action taken**:

    W[a] += α · (target − q[a]) · f

- Pre-compute `F[weekday, stock]` (7 × 21 × 18) before the loop — computing features 2 million times is slow.
- α decreases linearly from `alpha0` to `alpha0 / 10`. If the weights grow to huge values or NaN, α is too large: try 0.01.
- This is the **semi-gradient** method: the target also depends on W, but we treat it as a constant.

**D3.** One table with four rows (best rule, DP, tabular Q-learning, linear Q-learning). Parameters: 1 for the rule (S), 1,617 for the Q-table, 198 for the linear model; for DP, count what it must know (R and T). If the linear policy is slightly **above** 100% of DP, it is noise or the difference between the discounted objective and the average daily profit — say so, do not hide it.

**D4.** Use the words **generalisation** (one update also changes neighbouring states), **smoothness assumption** (Q is a smooth function of the stock) and the **deadly triad** (function approximation + bootstrapping + off-policy).

## 9. Part E — the final report (15 points)

- Write for a **director**, not a programmer: money, risk, effort. Avoid code and formulas.
- **Use your numbers**: "the new policy earns 1.03 more per day per store, about 376 per year, about 113,000 per year for 300 stores" is strong; "RL is better" earns half marks.
- For the recommendation, think about **2,000 products**: what grows with the shelf size and the number of products — the model (DP), the table (tabular Q), or neither (linear)? How long does training take per product?
- Limitations must be real for this business and come with a fix: delivery delay, changing demand (season, promotions), one truck for many products, prices that change.

## 10. Preparing for the defense

- Be able to run the notebook from the start and explain what every **given** function does.
- Be able to explain **every line** you wrote in `build_model`, `value_iteration`, `q_learning_inventory` and `linear_q_learning`.
- Prepare short answers to the **7 defense questions** in the task text. Practise saying them aloud in 1–2 minutes each.
- Know your own numbers: sweeps, profits, % of DP, agreement, parameter counts.

## 11. Common mistakes

| Mistake | Consequence | How to avoid |
|---|---|---|
| Writing your own profit formula instead of using `step` | Methods solve different problems; comparisons are wrong | Use `step` in B1, C and D |
| Demand above 20 dropped in `P` | Rows do not sum to 1 | Clip to 20 with `np.minimum` |
| Value iteration with Python loops over states | Very slow | `Q = R + gamma * T @ V` |
| Using `P`, `R`, `T` or the true demand inside Q-learning | Part C is not model-free: marked wrong | Sample only from the log |
| Selecting from the DataFrame inside the learning loop | Hours instead of seconds | Seven arrays before the loop |
| Constant large α in Q-learning | Q-values keep jumping; poor policy | α = 1/N^0.6 |
| Updating every action's weights in D2 | Wrong algorithm | Update only `W[a]` of the action taken |
| Features not scaled (u = stock, not stock / 20) | Weights explode | Use u = stock / 20 |
| Default `STUDENT_SEED` | Notebook stops; wrong seed −20 | Set your own digits first |

## 12. Academic integrity and AI tools

- Discussion of ideas is allowed; code and text must be your own.
- If you use an AI tool, say **what for** in the last cell ("explained the semi-gradient update", "fixed a plotting error"). Undeclared or unexplained copied code gets 0.
- Your data and costs are personal (your seed), so copied numbers and tables are easy to detect. The defense checks that you can explain your work.

## 13. Submission checklist

- [ ] `STUDENT_SEED` = last 4 digits of my student ID; my HOLD and LOST are in the report
- [ ] A: statistics, bar chart, P (7 × 21, rows sum to 1), heatmap
- [ ] B: `build_model` checks pass; value iteration sweeps; policy table and description; comparison with four rules and the money gain
- [ ] C: Q-learning without the model; learning curve with reference lines; % of DP and agreement explained
- [ ] D: 18 features; linear Q-learning; summary table with parameter counts; D4 answered
- [ ] E: report ≤ 400 words with my numbers
- [ ] AI-use declaration filled in
- [ ] *Runtime → Restart and run all* works without errors (about 1 minute)
- [ ] File named `Midterm_<StudentID>.ipynb`, uploaded to Moodle and pushed to GitHub **before** my defense
- [ ] I can explain my code and answer the 7 defense questions

## 14. Grading summary

| Part | Points |
|---|---|
| A — the sales log | 10 |
| B — model from data and value iteration | 25 |
| C — Q-learning from the log | 25 |
| D — linear function approximation | 25 |
| E — final report | 15 |
| **Total** | **100** (× 0.4 = the 40-point Midterm of Attestation I) |

## 15. Further reading

- Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed., Sections 4.4 (value iteration), 6.5 (Q-learning), 9.3–9.5 (linear methods), 10.1 (semi-gradient control).
- Porteus (2002), *Foundations of Stochastic Inventory Theory* — the (s, S) policy.
- Gijsbrechts et al. (2022), "Can Deep Reinforcement Learning Improve Inventory Management?", *Manufacturing & Service Operations Management* 24(3).
