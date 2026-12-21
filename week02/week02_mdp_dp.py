"""Week 2 — Tabular MDP planning: policy evaluation and value iteration.
All code from the Lecture 2 slides in one file. Run: pip install numpy gymnasium; python week02_mdp_dp.py
Reinforcement Learning for Big Data · Maxutova Kundyz, Astana IT University
"""
import numpy as np
N, A = 4, 4                    # 4x4 grid, 4 actions
S = N * N                      # 16 states: 0..15
TERMINAL = {0, 15}
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up down left right

def step(s, a):                # the model: p(s', r | s, a)
    if s in TERMINAL:
        return s, 0
    r, c = divmod(s, N)
    r2, c2 = r + MOVES[a][0], c + MOVES[a][1]
    if not (0 <= r2 < N and 0 <= c2 < N):
        r2, c2 = r, c          # hit the wall: stay
    return r2 * N + c2, -1     # every step costs -1


def policy_evaluation(policy, gamma=1.0, theta=1e-6):
    V = np.zeros(S)
    sweeps = 0
    while True:
        delta = 0
        for s in range(S):
            v = sum(policy[s, a] * (r + gamma * V[s2])
                    for a in range(A) for s2, r in [step(s, a)])
            delta = max(delta, abs(v - V[s]))
            V[s] = v           # in-place update
        sweeps += 1
        if delta < theta:      # values stopped changing
            return V, sweeps

random_policy = np.full((S, A), 0.25)
V, sweeps = policy_evaluation(random_policy)
print("Random policy, sweeps:", sweeps)
print(V.reshape(N, N).round(1))


def value_iteration(gamma=1.0, theta=1e-9):
    V = np.zeros(S)
    while True:
        delta = 0
        for s in range(S):
            q = [r + gamma * V[s2]                 # one-step look-ahead
                 for a in range(A) for s2, r in [step(s, a)]]
            delta = max(delta, abs(max(q) - V[s]))
            V[s] = max(q)                          # Bellman optimality
        if delta < theta:
            break
    policy = [int(np.argmax([r + gamma * V[s2]     # greedy policy
                             for a in range(A) for s2, r in [step(s, a)]]))
              for s in range(S)]
    return V, policy

V_opt, pi_opt = value_iteration()
print("Optimal values:")
print(V_opt.reshape(N, N))

# ---- FrozenLake (Gymnasium) -------------------------------------

import gymnasium as gym
env = gym.make("FrozenLake-v1", is_slippery=True)
P = env.unwrapped.P      # P[s][a] = [(prob, s_next, reward, done), ...]
nS, nA = env.observation_space.n, env.action_space.n

def value_iteration_P(P, gamma=0.99, theta=1e-8):
    V = np.zeros(nS)
    while True:
        Q = np.array([[sum(p * (r + gamma * V[s2] * (not d))
                           for p, s2, r, d in P[s][a])
                       for a in range(nA)] for s in range(nS)])
        if np.max(np.abs(Q.max(axis=1) - V)) < theta:
            return Q.max(axis=1), Q.argmax(axis=1)
        V = Q.max(axis=1)

V, policy = value_iteration_P(P)    # then test policy with env.step()

wins = 0
for ep in range(1000):                 # test the policy in the environment
    s, _ = env.reset(seed=ep)
    done = False
    while not done:
        s, r, term, trunc, _ = env.step(int(policy[s]))
        done = term or trunc
    wins += r
print("FrozenLake success rate:", wins / 1000)
