"""Week 1 (lecture 1.1) — Multi-armed and contextual bandits.
All code from the slides in one file. Run: python bandits_week1.py
Reinforcement Learning for Big Data · Maxutova Kundyz, Astana IT University
"""
import numpy as np
rng = np.random.default_rng(42)

# 10 banners, true CTRs between 1% and 8%
TRUE_CTR = rng.uniform(0.01, 0.08, size=10)  # hidden

def pull(a):                     # one visitor sees banner a
    return int(rng.random() < TRUE_CTR[a])   # 1 = click

def run(agent, T=20_000):        # T visitors
    best, regret = TRUE_CTR.max(), 0.0
    for t in range(T):
        a = agent.select()       # 1. choose a banner
        r = pull(a)              # 2. see click / no click
        agent.update(a, r)       # 3. learn
        regret += best - TRUE_CTR[a]   # clicks lost
    return regret

class EpsGreedy:
    def __init__(self, K, eps=0.1):
        self.eps = eps
        self.N = np.zeros(K)     # times each banner shown
        self.Q = np.zeros(K)     # estimated CTR of each banner

    def select(self):
        if rng.random() < self.eps:
            return rng.integers(len(self.Q))   # explore
        return np.argmax(self.Q)               # exploit

    def update(self, a, r):
        self.N[a] += 1
        self.Q[a] += (r - self.Q[a]) / self.N[a]

class UCB(EpsGreedy):            # reuse N, Q and update()
    def __init__(self, K, c=0.1):
        super().__init__(K)
        self.c, self.t = c, 0

    def select(self):
        self.t += 1
        if (self.N == 0).any():              # try every banner once
            return np.argmin(self.N)
        bonus = self.c * np.sqrt(np.log(self.t) / self.N)
        return np.argmax(self.Q + bonus)     # optimistic choice

class Thompson:
    def __init__(self, K):
        self.alpha = np.ones(K)   # clicks + 1
        self.beta = np.ones(K)    # no-clicks + 1

    def select(self):
        theta = rng.beta(self.alpha, self.beta)  # one guess per banner
        return np.argmax(theta)

    def update(self, a, r):
        self.alpha[a] += r        # click
        self.beta[a] += 1 - r     # no click

K = 10
agents = {
    "eps 0.1":   lambda: EpsGreedy(K, eps=0.1),
    "eps 0.01":  lambda: EpsGreedy(K, eps=0.01),
    "UCB c=0.1": lambda: UCB(K, c=0.1),
    "UCB c=2":   lambda: UCB(K, c=2),
    "Thompson":  lambda: Thompson(K),
}
for name, make in agents.items():
    runs = [run(make()) for _ in range(30)]  # 30 repeats
    print(name, round(np.mean(runs)))

def replay(agent, log):          # log rows: (banner shown, click)
    clicks = used = 0
    for shown, click in log:
        if agent.select() != shown:
            continue             # agent disagrees: no feedback, skip
        agent.update(shown, click)
        clicks += click
        used += 1
    return clicks / used         # estimated CTR of the agent

# log from a random policy, 200,000 rows
arms = rng.integers(0, 10, size=200_000)
clicks = (rng.random(200_000) < TRUE_CTR[arms]).astype(int)
print(replay(Thompson(10), zip(arms, clicks)))

class LinUCB:
    def __init__(self, K, d, alpha=1.0):
        self.A = [np.eye(d) for _ in range(K)]   # d x d, per banner
        self.b = [np.zeros(d) for _ in range(K)]
        self.alpha = alpha

    def select(self, x):                 # x = user feature vector
        scores = []
        for A, b in zip(self.A, self.b):
            A_inv = np.linalg.inv(A)
            theta = A_inv @ b            # learned weights
            bonus = self.alpha * np.sqrt(x @ A_inv @ x)
            scores.append(theta @ x + bonus)
        return int(np.argmax(scores))

    def update(self, a, x, r):
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x
