# Methodological Guidelines for Assignment A2 — Q-Learning for a Warehouse Robot

**Reinforcement Learning for Big Data** · Astana IT University · Instructor: Maxutova Kundyz, PhD

These guidelines explain **how** to complete Assignment A2 step by step: what to read, what each part checks, how to structure your code, how to check your results and how to submit. They do not contain the solution. Read them together with the assignment text (`A2_Assignment_QLearning.md`) and the starter notebook (`A2_QLearning_Warehouse_STUDENT.ipynb`).

## 1. Purpose and learning outcomes

After completing A2 you should be able to:

- describe a control task as an **MDP**: states, actions, rewards, terminal states, discount;
- implement three **temporal-difference control** methods from scratch: **SARSA**, **Q-learning** and **Expected SARSA**;
- explain the difference between **on-policy** and **off-policy** learning with your own experimental evidence;
- run a fair experiment (several seeds, mean ± standard error) and read learning curves;
- learn a policy **offline** from a large log of another policy's experience, and explain what the data must contain;
- write a short, evidence-based recommendation.

## 2. Preparation (before you start)

| What | Where | Time |
|---|---|---|
| Lecture 3 slides and notes (MC, TD(0), TD error) | GitHub `week03` | 1 h |
| Lecture 4 notes (SARSA, Q-learning, Expected SARSA) | GitHub `week04` | 1 h |
| Sutton & Barto, Sections 6.4–6.6 (including Example 6.6, Cliff Walking) | incompleteideas.net/book/RLbook2020.pdf | 1.5 h |
| Week 3 practice notebook — the `td0` function runs | GitHub `week03` → Open in Colab | 1 h |

The warehouse in A2 is a version of **Cliff Walking** (Example 6.6 in the book): read it first, it shows the effect you will reproduce on your own map.

## 3. Recommended timeline (about 15 hours of independent work)

| Day | Work | Parts |
|---|---|---|
| 1 | Set `STUDENT_SEED`, look at your map, random baseline, MDP description | A |
| 2 | Q-learning first (simplest), then SARSA and Expected SARSA; pass the sanity check | B |
| 3 | Online experiment, chart and table | C1 |
| 4 | Greedy evaluation, arrows, explanation | C2 |
| 5 | Explore the log, offline Q-learning, data-size table | D |
| 6 | Part E and the 7 control questions | E, questions |
| 7 | *Runtime → Restart and run all*, final check, submit | — |

## 4. Setting up

1. Open the starter notebook in Google Colab (link in `week04/README.md`) and choose *File → Save a copy in Drive*.
2. In the first code cell, set `STUDENT_SEED` to **the last 4 digits of your student ID**. The notebook stops with an error until you do.
3. Run the environment cell and look at your map. **Do not change this cell.**
4. The environment works like Gymnasium: `s = env.reset()` and `s2, r, terminated, truncated = env.step(a)`. States are numbers `row * 12 + column`; actions are 0 = up, 1 = down, 2 = left, 3 = right. `env.render(Q)` prints the greedy arrow of a Q-table in every free cell.

## 5. Part A — the MDP and a random baseline (10 points)

**What it checks:** that you can read an environment as an MDP and measure a baseline correctly.

- In `run_random`, play each episode from S until `terminated or truncated`, sum the rewards, and record whether the **last reward** was −100 (a crash). Do not decide "crash" from the return alone: a long walk can also sum to −100.
- 95% confidence interval of the mean: mean ± 1.96 · std / √n (use `ddof=1`).
- For A2, count the cells: 72 numbers in total, but only the free cells (`len(env.free)`) are states the robot can be in. Say what is terminal (crash, delivery) and what is not (the time limit).

## 6. Part B — three control algorithms (30 points)

**What it checks:** that you understand the TD target of each method well enough to code it.

All three have the same structure; only the **target** differs:

    for each episode:
        s ← env.reset()
        (SARSA only: a ← ε-greedy(Q, s))
        repeat until terminated or truncated:
            (Q-learning, Expected SARSA: a ← ε-greedy(Q, s))
            s′, r, terminated, truncated ← env.step(a)
            target ← r                         if terminated
                     r + γ · (next value)      otherwise
            Q[s, a] ← Q[s, a] + α (target − Q[s, a])
            move on: s ← s′  (SARSA: also a ← a′)
        store the episode return

| Method | Next value |
|---|---|
| SARSA | Q[s′, a′], where a′ = ε-greedy(Q, s′) is chosen **before** the update and then really taken |
| Q-learning | max over a′ of Q[s′, a′] |
| Expected SARSA | Σ π(a′ \| s′) · Q[s′, a′]: every action gets ε / 4; the greedy action(s) share the extra 1 − ε |

**Tips**

- Use the given `eps_greedy(Q, s, eps, rng)` and the given `rng` — then your results depend only on the seed.
- **Terminated vs truncated.** After a crash or delivery there is no future: the target is just r. After the 200-step time limit the robot could continue, so you still bootstrap. Mixing them up makes the greedy policy loop.
- Write Q-learning first and run the sanity check; SARSA and Expected SARSA are small changes of it.
- If the sanity check fails, print the return of every 50th episode. Returns around −200 mean the robot is wandering; returns around −100 mean it crashes every time.

## 7. Part C — online experiment and greedy paths (20 points)

**What it checks:** sound experimental method and the ability to explain a result with theory.

**C1.** For each method, run seeds 0–9 with 1,000 episodes each (α = 0.1, ε = 0.1, γ = 0.99). Average the episode returns over the 10 seeds, smooth with a moving average of 50 (`np.convolve(x, np.ones(50) / 50, mode="valid")`) and plot the three curves in one chart. The table uses the mean of the **last 100 episodes** of each run; report mean ± SE over the 10 runs (SE = std / √10).

**C2.** "Greedy" means ε = 0: use `greedy_run(env, Q)`. Report the share of the 10 runs that deliver and the mean steps of the successful ones. Print `env.render(Q)` for one SARSA and one Q-learning run and compare the arrows along the lane.

**Theory for the explanation.** Q-learning's target uses max, so it learns the value of the greedy policy, even while it explores. SARSA's target uses the action really taken, so it learns the value of the ε-greedy policy, including the random moves. Next to the lane a random "down" costs −100. Ask yourself which method "knows" this, and how that shows up (a) in the online returns while learning and (b) in the greedy path after learning.

If a greedy run does not deliver, do not hide it: report it and explain it (constant α, a cell next to a shelf where "bump and stay" is almost as good as the best move).

## 8. Part D — off-policy Q-learning from a 1,000,000-row log (25 points)

**What it checks:** working with a large log and understanding what off-policy learning needs from the data.

**D1.** Use pandas, not loops: `log.groupby("episode").size()` for episode lengths; the rows with `terminated == True` tell you how episodes ended (r = −100 crash, r = 0 delivery); `log[["s", "a"]].drop_duplicates()` gives the observed pairs. Coverage = observed pairs / (number of free cells × 4).

**D2.** Convert the columns to Python lists or NumPy arrays first, then loop once over all rows per pass:

    for pass in 1 … n_passes:
        for each row (s, a, r, s′, terminated):
            target ← r if terminated else r + γ · max Q[s′]
            Q[s, a] ← Q[s, a] + α (target − Q[s, a])

`log.iterrows()` is about 50 times slower — 3 passes over 1,000,000 rows would take many minutes. With lists the whole run takes a few seconds.

**D3.** Use `log.iloc[:n]` for the first n rows. Look at the row where "delivered" changes from no to yes and connect it to the coverage column: all pairs may be present early, but are they updated **often enough** for the values to travel back from G to S?

**D4.** Three points: (1) why the max target makes the behaviour policy irrelevant, as long as pairs are visited; (2) what SARSA's target would estimate if a′ comes from the random log; (3) what Q = 0 means for a pair that never appears, when every real value is negative.

## 9. Part E and the control questions (15 points + oral check)

- Keep Part E within **300 words**. Structure: (1) on- vs off-policy with your numbers, (2) recommendation, (3) limitation.
- **Use your numbers**: "Q-learning had a last-100 online return of X ± Y, against Z for SARSA" is strong; "SARSA is safer" without numbers earns half marks.
- For the recommendation, think about **physical** robots: every crash during learning is real damage.
- Answer each of the **7 control questions** in 2–4 sentences at the end of the notebook. The instructor may ask any of them orally, together with questions about your code.

## 10. Common mistakes

| Mistake | Consequence | How to avoid |
|---|---|---|
| Bootstrapping after a crash or delivery | Values of terminal moves are wrong | `target = r if terminated` |
| Treating the time limit as terminal | Greedy policy loops in a corner | Bootstrap after `truncated` |
| SARSA choosing a′ after the update, or not taking a′ | It becomes a different algorithm | Choose a′ first, update, then `a ← a′` |
| Expected SARSA giving 1 − ε to one greedy action when there are ties | Wrong probabilities, sanity check may still pass | Share 1 − ε among all greedy actions |
| Using `np.random` instead of `rng` | Results not reproducible | Pass and use `rng` |
| One seed only | No SE, unreliable ranking | 10 seeds, mean ± SE |
| `iterrows()` over the 1M-row log | Part D takes too long | Lists / NumPy arrays |
| Default `STUDENT_SEED` | Notebook stops; wrong seed −20 | Set your own digits first |

## 11. Academic integrity and AI tools

- Discussion of ideas is allowed; code and text must be your own.
- If you use an AI tool, say **what for** in the last cell ("explained Expected SARSA", "fixed a plotting error"). Undeclared or unexplained copied code gets 0.
- Your map and log are personal (your seed), so copied numbers, maps or plots are easy to detect.

## 12. Submission checklist

- [ ] `STUDENT_SEED` = last 4 digits of my student ID
- [ ] Sanity check prints OK for all three methods
- [ ] C1 chart and table; C2 table and two maps
- [ ] D1 statistics, D2 greedy result, D3 table
- [ ] All **Your answer** cells filled, Part E ≤ 300 words
- [ ] 7 control questions answered
- [ ] AI-use declaration filled in
- [ ] *Runtime → Restart and run all* works without errors
- [ ] File named `A2_<StudentID>.ipynb`, uploaded to Moodle; pushed to my GitHub repository

## 13. Grading summary

| Part | Points |
|---|---|
| A — MDP and random baseline | 10 |
| B — SARSA, Q-learning, Expected SARSA | 30 |
| C — online experiment and greedy paths | 20 |
| D — off-policy Q-learning from the log | 25 |
| E — written analysis | 15 |
| **Total** | **100** (× 0.2 = 20 points of Attestation I) |

## 14. Further reading

- Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed., Sections 6.4–6.6 and 6.7 (maximization bias, Double Q-learning).
- Watkins & Dayan (1992), "Q-learning", *Machine Learning* 8.
- van Seijen et al. (2009), "A theoretical and empirical analysis of Expected Sarsa".
- Levine, Kumar, Tucker & Fu (2020), "Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems" — background for Part D and Lecture 10.
