import numpy as np
import matplotlib.pyplot as plt

# Parameters
N = 2026
M = 10000  # Number of paths for the graph
states = np.array([-2, -1, 0, 1, 2])
n_states = len(states)
P = np.zeros((n_states, n_states))
for i in range(n_states):
    P[i, (i - 1) % n_states] = 0.5
    P[i, (i + 1) % n_states] = 0.5

fixed_paths, var_paths = [], []

for s in range(M):
    curr_idx, belief = 2, np.ones(n_states) / n_states
    f_p, v_p = [0], [0]
    total_f, total_v = 0, 0
    
    for t in range(N):
        curr_idx = np.random.choice(n_states, p=P[curr_idx])
        A_next = states[curr_idx]
        D_next = A_next + np.random.choice([-1, 1])
        
        pi_tilde = belief @ P
        m_n = np.sum(states * pi_tilde)
        
        # Decisions
        q_f = 1 if m_n > 0 else 0
        total_f += q_f * D_next
        q_v = max(m_n / 2, 0)
        total_v += (q_v * D_next) - (q_v**2)
        
        f_p.append(total_f); v_p.append(total_v)
        
        # Bayes
        likelihood = np.array([0.5 if (D_next == a + 1 or D_next == a - 1) else 0 for a in states])
        num = likelihood * pi_tilde
        belief = num / np.sum(num) if np.sum(num) > 0 else np.ones(n_states)/5
                
    fixed_paths.append(f_p); var_paths.append(v_p)

# Plotting Average vs. All Paths
fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# Fixed Plot
for p in fixed_paths: ax[0].plot(p, color='blue', alpha=0.1)
ax[0].plot(np.mean(fixed_paths, axis=0), color='darkblue', lw=3, label=f'Avg: {np.mean(fixed_paths, axis=0)[-1]:.2f}')
ax[0].set_title('Fixed Stake MC Paths'); ax[0].legend()

# Variable Plot
for p in var_paths: ax[1].plot(p, color='orange', alpha=0.1)
ax[1].plot(np.mean(var_paths, axis=0), color='darkred', lw=3, label=f'Avg: {np.mean(var_paths, axis=0)[-1]:.2f}')
ax[1].set_title('Variable Stake MC Paths'); ax[1].legend()

plt.show()
