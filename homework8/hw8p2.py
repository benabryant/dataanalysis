import numpy as np
import matplotlib.pyplot as plt

# load data
close = np.loadtxt('close.csv', delimiter=',')
tickers = open('tickers.csv').read().strip().split('\n')

# loss_t(i) = -(C_{t+1}(i) - C_t(i)) / C_t(i)
losses = -(close[1:] - close[:-1]) / close[:-1]
T, N = losses.shape


def run_mw(losses, eps):
    # returns cumulative return and max probability per day
    T, N = losses.shape
    w = np.ones(N)
    cum_return = np.zeros(T)
    max_prob = np.zeros(T)
    for t in range(T):
        p = w / w.sum()
        max_prob[t] = p.max()
        cum_return[t] = (cum_return[t-1] if t > 0 else 0) - (p @ losses[t])
        w = w * np.exp(-eps * losses[t])
    return cum_return, max_prob


# top-k variant for part f
# instead of using raw MW probs, invest equally in top K stocks by weight each day
def run_mw_topk(losses, eps, K=10):
    T, N = losses.shape
    w = np.ones(N)
    cum_return = np.zeros(T)
    for t in range(T):
        p_mw = w / w.sum()
        top_k_idx = np.argsort(p_mw)[-K:]
        p = np.zeros(N)
        p[top_k_idx] = 1.0 / K
        cum_return[t] = (cum_return[t-1] if t > 0 else 0) - (p @ losses[t])
        w = w * np.exp(-eps * losses[t])
    return cum_return


epsilons = [0, 0.01, 0.1, 1, 2, 4, 8]

# run MW for all epsilons
results = {}
for eps in epsilons:
    cr, mp = run_mw(losses, eps)
    results[eps] = (cr, mp)


# 2a: cumulative returns
fig, ax = plt.subplots(figsize=(12, 6))
for eps in epsilons:
    ax.plot(results[eps][0], label=f'eps={eps}')
ax.set_xlabel('day')
ax.set_ylabel('cumulative return')
ax.set_title('2a: MW cumulative returns')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('p2a_cumulative_returns.png', dpi=150)
plt.close()

best_eps = max(epsilons, key=lambda e: results[e][0][-1])
print(f"2a best eps: {best_eps}, return: {results[best_eps][0][-1]:.4f}")


# 2b: max probability per day
fig, axes = plt.subplots(len(epsilons), 1, figsize=(12, 14), sharex=True)
for i, eps in enumerate(epsilons):
    mp = results[eps][1]
    axes[i].plot(mp, linewidth=0.8, color=f'C{i}')
    axes[i].set_ylabel(f'eps={eps}', fontsize=9)
    axes[i].grid(True, alpha=0.3)
    # auto scale so small values are visible (esp for low eps)
    ymin = mp.min() * 0.9
    ymax = mp.max() * 1.1
    axes[i].set_ylim([max(0, ymin), min(1.05, ymax)])
axes[-1].set_xlabel('day')
fig.suptitle('2b: max probability assigned by MW each day', fontsize=12)
plt.tight_layout()
plt.savefig('p2b_max_prob.png', dpi=150)
plt.close()

# which stock does eps=8 concentrate on?
w = np.ones(N)
for t in range(T):
    w = w * np.exp(-8 * losses[t])
p_final = w / w.sum()
top_idx = np.argmax(p_final)
print(f"2b eps=8 dominant stock: {tickers[top_idx]}")


# 2c: remove best performing stock and redo
total_returns = (close[-1] - close[0]) / close[0]
best_stock_idx = np.argmax(total_returns)
print(f"2c best stock: {tickers[best_stock_idx]}, total return: {total_returns[best_stock_idx]:.2f}x")

close_mod = close.copy()
close_mod[:, best_stock_idx] = close[0, best_stock_idx]  # zero out by keeping price constant
losses_mod = -(close_mod[1:] - close_mod[:-1]) / close_mod[:-1]

results_mod = {}
for eps in epsilons:
    cr, mp = run_mw(losses_mod, eps)
    results_mod[eps] = (cr, mp)

# redo 2a with best stock removed
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (res, title) in zip(axes, [
    (results, 'original'),
    (results_mod, f'{tickers[best_stock_idx]} removed')
]):
    for eps in epsilons:
        ax.plot(res[eps][0], label=f'eps={eps}')
    ax.set_xlabel('day')
    ax.set_ylabel('cumulative return')
    ax.set_title(f'2c: MW returns ({title})')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('p2c_returns.png', dpi=150)
plt.close()

# redo 2b with best stock removed
fig, axes = plt.subplots(len(epsilons), 2, figsize=(14, 16), sharex=True)
for i, eps in enumerate(epsilons):
    for j, (res, title) in enumerate([(results, 'original'), (results_mod, f'{tickers[best_stock_idx]} removed')]):
        mp = res[eps][1]
        axes[i][j].plot(mp, linewidth=0.7, color=f'C{i}')
        axes[i][j].grid(True, alpha=0.3)
        ymin = mp.min() * 0.9
        ymax = mp.max() * 1.1
        axes[i][j].set_ylim([max(0, ymin), min(1.05, ymax)])
        if i == 0:
            axes[i][j].set_title(title)
        axes[i][j].set_ylabel(f'eps={eps}', fontsize=8)
axes[-1][0].set_xlabel('day')
axes[-1][1].set_xlabel('day')
fig.suptitle(f'2c: max probability ({tickers[best_stock_idx]} removed vs original)', fontsize=12)
plt.tight_layout()
plt.savefig('p2c_max_prob.png', dpi=150)
plt.close()

print("2c final returns (best stock removed):")
for eps in epsilons:
    print(f"  eps={eps}: {results_mod[eps][0][-1]:.4f}")


# 2f: modified MW (top-k)
cr_topk_orig = run_mw_topk(losses, eps=2, K=10)
cr_topk_mod = run_mw_topk(losses_mod, eps=2, K=10)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (res, cr_topk, title) in zip(axes, [
    (results, cr_topk_orig, 'original'),
    (results_mod, cr_topk_mod, f'{tickers[best_stock_idx]} removed')
]):
    ax.plot(res[0][0], 'k--', label='equal weight (eps=0)', alpha=0.8)
    ax.plot(res[8][0], 'r--', label='standard MW eps=8', alpha=0.8)
    ax.plot(cr_topk, 'b-', linewidth=2, label='top-10 MW (eps=2, K=10)')
    ax.set_xlabel('day')
    ax.set_ylabel('cumulative return')
    ax.set_title(f'2f: modified MW ({title})')
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('p2f_modified_mw.png', dpi=150)
plt.close()

print(f"2f top-10 MW (eps=2, K=10):")
print(f"  original: {cr_topk_orig[-1]:.4f}")
print(f"  {tickers[best_stock_idx]} removed: {cr_topk_mod[-1]:.4f}")
print(f"  equal weight: {results[0][0][-1]:.4f} orig / {results_mod[0][0][-1]:.4f} removed")
print(f"  MW eps=8: {results[8][0][-1]:.4f} orig / {results_mod[8][0][-1]:.4f} removed")