"""Week 3 - Model-free prediction: Monte Carlo and TD(0).
Random walk A-E (Sutton & Barto, Example 6.2) and Blackjack (gymnasium).
Run: pip install numpy gymnasium; python week03_mc_td.py   (about 40 seconds)
Reinforcement Learning for Big Data · Maxutova Kundyz, Astana IT University
"""
import numpy as np

# ---------- 1. Random walk environment ----------
N = 5                       # states A..E = 1..5, terminals 0 and 6
START = 3                   # start in C
TRUE_V = np.arange(1, 6) / 6  # 1/6 ... 5/6

def episode(rng):
    """Follow the random policy; return list of (state, reward, next_state)."""
    s, traj = START, []
    while 0 < s < N + 1:
        s2 = s + rng.choice([-1, 1])
        r = 1.0 if s2 == N + 1 else 0.0
        traj.append((s, r, s2))
        s = s2
    return traj

# ---------- 2. Monte Carlo (constant-alpha, every-visit) ----------
def mc(n_episodes, alpha, rng, gamma=1.0):
    V = np.full(N + 2, 0.5); V[0] = V[-1] = 0.0
    errs = []
    for _ in range(n_episodes):
        G = 0.0
        for s, r, _ in reversed(episode(rng)):   # go backwards
            G = gamma * G + r                     # return from s
            V[s] += alpha * (G - V[s])            # move toward G
        errs.append(np.sqrt(np.mean((V[1:-1] - TRUE_V) ** 2)))
    return V, errs

# ---------- 3. TD(0) ----------
def td0(n_episodes, alpha, rng, gamma=1.0):
    V = np.full(N + 2, 0.5); V[0] = V[-1] = 0.0
    errs = []
    for _ in range(n_episodes):
        for s, r, s2 in episode(rng):
            delta = r + gamma * V[s2] - V[s]      # TD error
            V[s] += alpha * delta                 # update every step
        errs.append(np.sqrt(np.mean((V[1:-1] - TRUE_V) ** 2)))
    return V, errs

if __name__ == "__main__":
    runs, eps = 100, 100
    for name, f, alphas in [("MC", mc, [0.01, 0.02, 0.03]), ("TD", td0, [0.05, 0.1, 0.15])]:
        for a in alphas:
            E = np.mean([f(eps, a, np.random.default_rng(k))[1] for k in range(runs)], axis=0)
            print(f"{name} alpha={a}: RMS after 10 ep {E[9]:.3f}, after 100 ep {E[-1]:.3f}")
    V, _ = td0(1000, 0.02, np.random.default_rng(0))
    print("TD values after 1000 ep:", np.round(V[1:-1], 2), "true:", np.round(TRUE_V, 2))

    # ---------- 4. Blackjack: first-visit MC ----------
    import gymnasium as gym
    from collections import defaultdict
    env = gym.make("Blackjack-v1", sab=True)
    policy = lambda obs: 0 if obs[0] >= 20 else 1    # stick on 20, 21
    G_sum, G_n = defaultdict(float), defaultdict(int)
    for i in range(500_000):
        obs, _ = env.reset(seed=i); traj, done = [], False
        while not done:                              # play one hand
            obs2, r, term, trunc, _ = env.step(policy(obs))
            traj.append((obs, r)); obs, done = obs2, term or trunc
        G = 0
        for t in reversed(range(len(traj))):         # returns, backwards
            o, r = traj[t]; G += r
            if o not in [x for x, _ in traj[:t]]:    # first visit
                G_sum[o] += G; G_n[o] += 1
    V = {o: G_sum[o] / G_n[o] for o in G_n}
    for s in [13, 18, 19, 20, 21]:
        print(f"sum {s}, dealer 10, no ace: V = {V[(s, 10, 0)]:+.2f}")
