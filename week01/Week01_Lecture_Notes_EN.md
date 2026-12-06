# Week 1 Lecture Notes — Introduction to RL and Multi-Armed Bandits

Reinforcement Learning for Big Data · 3rd year, BDA-2401–2407 · Astana IT University

> **Based on:** R. S. Sutton & A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018. Chapter 1 and Sections 2.1–2.7. Free copy: [incompleteideas.net/book/RLbook2020.pdf](http://incompleteideas.net/book/RLbook2020.pdf)  
> **Prepared by:** Maxutova Kundyz, PhD, Assistant Professor. These notes summarise the book in our own words. Read the original chapters as well; they are short.

> 📄 A PDF version with figures: [Week01_Lecture_Notes_EN.pdf](Week01_Lecture_Notes_EN.pdf)

**Contents.** Part A — Chapter 1: what RL is, examples, the four elements, the tic-tac-toe example, history. Part B — Chapter 2: the k-armed bandit, action-value methods, the 10-armed testbed, incremental updates, non-stationary problems, optimistic initial values, UCB. Part C: link to lecture 1.1, key formulas, self-check questions.

## Part A · Chapter 1: The Reinforcement Learning Problem

### 1.1 What is reinforcement learning?

Reinforcement learning (RL) is learning **what to do** — how to map situations to actions — so as to maximise a numerical **reward**. Nobody tells the learner which action is correct. It must try actions and discover which ones pay off.

Two features set RL apart from other kinds of learning:

- **Trial-and-error search.** The learner finds good actions by trying them.
- **Delayed reward.** An action can affect not only the next reward but also the next situation, and through it all later rewards. Credit for a win may belong to a move made much earlier.

The word "reinforcement learning" names three things at once: a **problem**, a **class of solution methods**, and the **field** that studies them. The problem is formalised later in the book (Chapter 3) as a Markov decision process. Its core is simple: an agent **senses** the state of its environment, **acts** on it, and has a **goal** about that state.

| Paradigm                   | What the learner gets                                                 | What it tries to do                       |
|----------------------------|-----------------------------------------------------------------------|-------------------------------------------|
| Supervised learning        | Labelled examples: the correct answer for each input                  | Generalise the labels to new inputs       |
| Unsupervised learning      | Unlabelled data                                                       | Find hidden structure (clusters, factors) |
| **Reinforcement learning** | A reward signal after its own actions — a score, not the right answer | Maximise total reward over time           |

Supervised learning is not enough for interactive problems: in new territory there is no teacher who can label the correct action for every situation. The agent must learn from its own experience.

> **The exploration–exploitation dilemma**
>
> To get much reward, the agent should **exploit**: choose actions that worked well before. But to find such actions it must **explore**: try actions it has not tried enough. Doing only one of the two fails. This trade-off does not arise in pure supervised or unsupervised learning, and it is the central topic of Chapter 2.

### 1.2 Examples

The book gives everyday examples. In each one an agent interacts with an environment, is uncertain about it, and has a goal:

- A **chess player** chooses a move using both planning and an intuitive feel for which positions are good.
- An **adaptive controller** tunes a petroleum refinery in real time to balance yield, cost and quality.
- A **newborn gazelle** struggles to stand and within half an hour is running.
- A **mobile robot** decides whether to search a new room for rubbish or return to its charger, based on its battery level and past experience.
- A person **preparing breakfast** performs a chain of small goal-directed decisions.

Common features: actions change the future state; their effects cannot be fully predicted; the agent can judge progress by what it senses; and it uses experience to improve over time.

### 1.3 Four elements of an RL system

| Element              | Meaning                                                                                                                                                                                                   | Banner example                     |
|----------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------|
| **Policy**           | The agent's way of behaving: a rule from states to actions. It may be a table, a function or a probability distribution.                                                                                  | "Show banner B to this visitor"    |
| **Reward signal**    | A number sent by the environment at every step. It defines the goal: what is good *right now*.                                                                                                            | 1 if clicked, 0 if not             |
| **Value function**   | How much total reward the agent can expect from a state (or action) onwards. It defines what is good *in the long run*.                                                                                   | Expected click rate of each banner |
| **Model** (optional) | The agent's imitation of the environment: it predicts the next state and reward. Used for **planning**. Methods with a model are **model-based**; trial-and-error methods without one are **model-free**. | A simulator of visitor behaviour   |

> **Reward vs value**
>
> Rewards are given directly by the environment. Values are predictions that the agent must **estimate** from experience. We choose actions by value, not by immediate reward, because a low reward now can lead to high rewards later. The book calls efficient value estimation probably the most important component of almost all RL algorithms.

### 1.4 Limitations and scope

The book treats the **state** as whatever information the agent has about its environment and does not study how the state is built. Most methods in the book estimate **value functions**. Evolutionary methods (genetic algorithms, simulated annealing) can also solve RL problems without value functions: they try many fixed policies and keep the best. They ignore the detail of individual interactions, so they are usually less efficient when the agent can sense the state.

### 1.5 Extended example: tic-tac-toe

Suppose we play against an **imperfect** opponent who sometimes makes mistakes, and we want to win as often as possible. Classical minimax assumes a perfect opponent, so it cannot exploit mistakes. Dynamic programming would need a full model of the opponent. RL learns from games instead.

1.  Make a table with one number per board position: **V(s)**, the current estimate of the probability of winning from position s.
2.  Initialise: 1 for positions where we have three in a row, 0 for lost or drawn positions, 0.5 for all others.
3.  Usually make a **greedy** move — the one leading to the position with the highest value. Sometimes make a random **exploratory** move to see positions we would never visit otherwise.
4.  After each greedy move, move the value of the earlier position a little towards the value of the later one:

> **V(S<sub>t</sub>) ← V(S<sub>t</sub>) + α \[ V(S<sub>t+1</sub>) − V(S<sub>t</sub>) \]**

Here α is a small positive **step-size parameter**. This is a **temporal-difference (TD)** update: it learns from the difference between estimates at two successive times. If α is reduced properly over time, the values converge to the true winning probabilities against this opponent, and the greedy policy becomes optimal against it.

What the example shows: learning happens **while playing**; there is a clear goal; the effects of moves are **delayed** (a set-up move pays off later); and **no model** of the opponent is needed.

### 1.6–1.7 Summary and short history

RL is a computational approach to goal-directed learning from interaction. It uses the framework of states, actions and rewards, and value functions are the key to searching efficiently in the space of policies. Modern RL joined three earlier threads:

| Thread                       | Key ideas                                                                                                                                                   |
|------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Trial-and-error learning     | Animal learning psychology; Thorndike's "Law of Effect" (1911): actions followed by satisfaction become more likely.                                        |
| Optimal control              | Bellman (1950s): the Bellman equation, dynamic programming, Markov decision processes.                                                                      |
| Temporal-difference learning | Samuel's checkers program (1959); Sutton's TD methods (1988); Watkins' Q-learning (1989); Tesauro's TD-Gammon (1992), a backgammon program at master level. |

## Part B · Chapter 2: Multi-Armed Bandits (2.1–2.7)

RL uses **evaluative** feedback: it tells how good the chosen action was, not which action was best. Supervised learning uses **instructive** feedback: it gives the correct action whatever you did. Chapter 2 studies evaluative feedback in the simplest setting: one situation only (a **non-associative** problem), so actions do not change future situations.

### 2.1 The k-armed bandit problem

You repeatedly choose among **k** options (actions, "arms"). After each choice you get a numerical reward drawn from a probability distribution that depends on the chosen action. The goal is to maximise the total reward over, say, 1000 choices. The name comes from a slot machine ("one-armed bandit") with k levers.

| Symbol                       | Meaning                                                                                                                         |
|------------------------------|---------------------------------------------------------------------------------------------------------------------------------|
| A<sub>t</sub>, R<sub>t</sub> | Action chosen at step t and the reward received                                                                                 |
| q<sub>\*</sub>(a)            | True value of action a: its expected reward, q<sub>\*</sub>(a) = E\[R<sub>t</sub> \| A<sub>t</sub> = a\]. Unknown to the agent. |
| Q<sub>t</sub>(a)             | The agent's estimate of q<sub>\*</sub>(a) at step t                                                                             |
| N<sub>t</sub>(a)             | How many times action a was chosen before step t                                                                                |

At any step, an action with the largest estimate is **greedy**. Choosing it is **exploiting**. Choosing another action is **exploring**: it may give less reward now but improves the estimates, which can pay off later. You cannot do both in one step — this is the conflict.

### 2.2 Action-value methods

The natural estimate of an action's value is the average of the rewards it has given so far, the **sample-average** method:

> **Q<sub>t</sub>(a) = (sum of rewards when a was taken before t) / (number of times a was taken before t)**

If the action was never taken, Q<sub>t</sub>(a) is set to a default such as 0. By the law of large numbers, Q<sub>t</sub>(a) → q<sub>\*</sub>(a) as N<sub>t</sub>(a) → ∞.

**Greedy selection**: A<sub>t</sub> = argmax<sub>a</sub> Q<sub>t</sub>(a), with ties broken at random. It never explores.

**ε-greedy selection**: with probability 1 − ε act greedily; with small probability ε choose any action uniformly at random. In the limit every action is tried infinitely often, so all estimates converge, and the optimal action is chosen with probability greater than 1 − ε.

### 2.3 The 10-armed testbed

To compare methods, the book uses 2000 randomly generated 10-armed bandit problems. In each, the true values q<sub>\*</sub>(a) are drawn from a normal distribution with mean 0 and variance 1. Each reward is drawn from a normal distribution with mean q<sub>\*</sub>(A<sub>t</sub>) and variance 1. Every method runs for 1000 steps on each problem, and the results are averaged. We re-ran this experiment (seed 0):

*(Figure: see the PDF version of these notes.)*

| Method         | Average reward, last 100 steps | % optimal action, last 100 steps |
|----------------|--------------------------------|----------------------------------|
| Greedy (ε = 0) | 1.04                           | 37%                              |
| ε = 0.01       | 1.32                           | 59% (still rising)               |
| ε = 0.1        | 1.37                           | 80%                              |

- **Greedy** improves fastest at the very start, then gets **stuck** on a suboptimal action in about two thirds of the problems.
- **ε = 0.1** explores more and finds the optimal action sooner, but it can never choose it more than about 91% of the time, because it keeps exploring 10% of the time.
- **ε = 0.01** improves slowly but would eventually beat ε = 0.1 on both measures.
- The best amount of exploration depends on the task: with noisier rewards more exploration is needed; with deterministic rewards greedy could work. Exploration is also needed when the task is **non-stationary**.

### 2.4 Incremental implementation

Storing all past rewards to compute averages would need growing memory. Instead, let Q<sub>n</sub> be the average of the first n − 1 rewards of an action. After the n-th reward R<sub>n</sub>:

> **Q<sub>n+1</sub> = Q<sub>n</sub> + (1/n) \[ R<sub>n</sub> − Q<sub>n</sub> \]   *(S&B eq. 2.3)***

Only Q<sub>n</sub> and n are stored, and each update takes constant time. This pattern appears throughout the book:

> **NewEstimate ← OldEstimate + StepSize · \[ Target − OldEstimate \]**

The bracket is the **error** of the estimate. Each step moves the estimate a part of the way towards the target.

    Simple bandit algorithm (ε-greedy, sample averages)
    Initialise, for a = 1..k:   Q(a) ← 0,  N(a) ← 0
    Loop forever:
        A ← argmax_a Q(a)        with probability 1 − ε  (ties at random)
            a random action      with probability ε
        R ← bandit(A)
        N(A) ← N(A) + 1
        Q(A) ← Q(A) + (1 / N(A)) · [R − Q(A)]

### 2.5 Tracking a non-stationary problem

If the true values change over time, recent rewards should count more than old ones. Use a **constant** step size α ∈ (0, 1\]:

> **Q<sub>n+1</sub> = Q<sub>n</sub> + α \[ R<sub>n</sub> − Q<sub>n</sub> \]**

Unrolling this gives a weighted average in which the weight of a reward received i steps ago decays like (1 − α)<sup>i</sup>. It is called an **exponential recency-weighted average**.

Sample averages (α = 1/n) are guaranteed to converge to the true values. In general, a step-size sequence α<sub>n</sub> guarantees convergence if Σ α<sub>n</sub> = ∞ (steps are large enough to overcome initial conditions) and Σ α<sub>n</sub><sup>2</sup> \< ∞ (steps become small enough to settle). A constant α breaks the second condition, so the estimates keep moving — which is exactly what we want in a non-stationary problem.

### 2.6 Optimistic initial values

All methods so far depend on the initial estimates Q<sub>1</sub>(a); they are **biased** by them. This can be used on purpose. If we start with Q<sub>1</sub>(a) = +5 on the testbed, where true values are around 0, every action looks disappointing after it is tried. So even a purely greedy agent switches to other actions and explores all of them several times.

*(Figure: see the PDF version of these notes.)*

In our run the optimistic greedy method chose the optimal action 86% of the time in the last 100 steps, against 77% for the realistic ε-greedy method. It is worse at the beginning because it explores more. This is a simple trick for **stationary** problems only: the exploration happens once, at the start, so it does not help when the task changes later.

### 2.7 Upper-Confidence-Bound (UCB) action selection

ε-greedy explores without preference: it may try an action already known to be bad. It would be better to prefer actions whose estimates are uncertain or close to the best. UCB does this:

> **A<sub>t</sub> = argmax<sub>a</sub> \[ Q<sub>t</sub>(a) + c · √( ln t / N<sub>t</sub>(a) ) \]   *(S&B eq. 2.10)***

- The square-root term measures the **uncertainty** in the estimate of a. An action with N<sub>t</sub>(a) = 0 is treated as maximising and is chosen first.
- Each time a is chosen, N<sub>t</sub>(a) grows and its uncertainty shrinks. Each time another action is chosen, ln t grows, so the uncertainty of a grows slowly. Every action is tried eventually, but rarely if it looks bad.
- **c \> 0** controls the degree of exploration.

In our run UCB (c = 2) reached an average reward of 1.48 against 1.37 for ε-greedy. UCB is harder to extend beyond bandits: it does not handle non-stationary problems well and is impractical for large state spaces.

## Part C · Link to lecture 1.1, key formulas, self-check

> **From the book to our banner example (lecture 1.1)**
>
> - **Arms** = banners, **reward** = click (1) or no click (0), **q<sub>\*</sub>(a)** = true CTR of banner a.
> - Click rewards are **Bernoulli**, not normal as on the testbed, and CTRs are small (1–8%). This is why UCB with c = 2 explored far too much in our code; c = 0.1 suited the reward scale.
> - **Thompson sampling** (lecture 1.1) is only briefly mentioned at the end of Chapter 2 as a Bayesian approach (posterior sampling).
> - **Contextual bandits** and LinUCB correspond to "associative search" (Section 2.9): the best action depends on the situation, here the user.
> - Code for all methods: [`week01/bandits_week1.py`](bandits_week1.py) in the course GitHub repository.

### Key formulas

| Idea                                | Formula                                                                          |
|-------------------------------------|----------------------------------------------------------------------------------|
| True action value                   | q<sub>\*</sub>(a) = E\[R<sub>t</sub> \| A<sub>t</sub> = a\]                      |
| Greedy action                       | A<sub>t</sub> = argmax<sub>a</sub> Q<sub>t</sub>(a)                              |
| ε-greedy                            | random action with probability ε, otherwise greedy                               |
| Incremental sample average          | Q<sub>n+1</sub> = Q<sub>n</sub> + (1/n)\[R<sub>n</sub> − Q<sub>n</sub>\]         |
| Constant step size (non-stationary) | Q<sub>n+1</sub> = Q<sub>n</sub> + α\[R<sub>n</sub> − Q<sub>n</sub>\]             |
| Convergence conditions              | Σ α<sub>n</sub> = ∞, Σ α<sub>n</sub><sup>2</sup> \< ∞                            |
| UCB                                 | argmax<sub>a</sub> \[Q<sub>t</sub>(a) + c·√(ln t / N<sub>t</sub>(a))\]           |
| TD update (tic-tac-toe)             | V(S<sub>t</sub>) ← V(S<sub>t</sub>) + α\[V(S<sub>t+1</sub>) − V(S<sub>t</sub>)\] |

### Self-check questions

1.  Name two features that distinguish RL from supervised learning.  
    *Trial-and-error search and delayed reward; the feedback is evaluative (a score), not instructive (the right answer).*
2.  What is the difference between a reward and a value?  
    *A reward is the immediate signal from the environment; a value is the expected total future reward, which must be estimated.*
3.  Why would minimax not be the best approach against an imperfect tic-tac-toe opponent?  
    *It assumes the opponent plays perfectly, so it never exploits the opponent's mistakes.*
4.  With ε = 0.1 and k = 10 arms, what is the probability of choosing the greedy action?  
    *0.9 + 0.1 · (1/10) = 0.91, because a random choice can also pick the greedy action.*
5.  An action has Q = 0.40 after 4 rewards. The 5th reward is 0. What is the new sample-average estimate?  
    *0.40 + (1/5)(0 − 0.40) = 0.32.*
6.  Why use a constant α instead of 1/n?  
    *When the true values change over time; a constant α gives more weight to recent rewards.*
7.  Why do optimistic initial values cause exploration, and when do they not help?  
    *Every tried action looks worse than the untried ones, so the agent switches. They do not help in non-stationary tasks, because the effect is only at the start.*
8.  In UCB, what happens to the bonus of an action that is not chosen for a long time?  
    *ln t keeps growing while N<sub>t</sub>(a) stays the same, so the bonus grows until the action is tried again.*

Lecture notes for Week 1, Reinforcement Learning for Big Data, Astana IT University, 2026–2027. Summary in our own words of Sutton & Barto (2018), Ch. 1 and §2.1–2.7; figures and numbers are from our own simulations.
