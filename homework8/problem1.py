import numpy as np
import matplotlib.pyplot as plt

# load data
close = np.loadtxt('close.csv', delimiter=',')
tickers = open('tickers.csv').read().strip().split('\n')

# loss_t(i) = -(C_{t+1}(i) - C_t(i)) / C_t(i)
losses = -(close[1:] - close[:-1]) / close[:-1]
T, N = losses.shape

daily_returns = 1 - losses


total_returns = (close[-1] - close[0]) / close[0]
best_stock_idx = np.argmax(total_returns)
print(f"Best stock: {tickers[best_stock_idx]} with total return {total_returns[best_stock_idx]:.2%}")

best_holdings = 0.0
portfolio_holdings = np.zeros(N) 

best_cumulative = np.zeros(T)
portfolio_cumulative = np.zeros(T)

for t in range(T):
    best_holdings += 1.0
    portfolio_holdings += 1.0 / N 

    best_holdings *= daily_returns[t, best_stock_idx]
    portfolio_holdings *= daily_returns[t]

    best_cumulative[t] = best_holdings
    portfolio_cumulative[t] = np.sum(portfolio_holdings)

x = np.arange(1, T + 1)

plt.figure()
plt.plot(x, best_cumulative, label=f"Best Stock ({tickers[best_stock_idx]})")
plt.plot(x, portfolio_cumulative, label="Equal-Weight Portfolio")
plt.xlabel("Day")
plt.ylabel("Total Portfolio Value")
plt.title("Best Performing Stock vs Equal-Weight Portfolio")
plt.legend()
plt.tight_layout()
plt.savefig("returns.png")

print(f"Best stock final value:  ${best_cumulative[-1]:.4f}")
print(f"Portfolio final value:   ${portfolio_cumulative[-1]:.4f}")
print(f"T = {T}, N = {N}")


print("part e")

prices = np.ones((T + 1, N))
for t in range(T):
    increases = np.random.randint(0, 2, size=N)
    prices[t + 1] = prices[t] + increases

# Compute losses: l_t(i) = -(C_{t+1}(i) - C_t(i)) / C_t(i)
losses = -(prices[1:] - prices[:-1]) / prices[:-1]

cumulative_losses = np.sum(losses, axis=0)
best_stock_idx = np.argmin(cumulative_losses)


best_cumulative_loss = np.cumsum(losses[:, best_stock_idx])

plt.figure()
plt.plot(np.arange(1, T + 1), best_cumulative_loss)
plt.xlabel("Day")
plt.ylabel("Cumulative Loss")
plt.title("Cumulative Loss of Best Stock in Hindsight\n(Prices +1 or +0)")
plt.tight_layout()
plt.savefig("part_1e.png")

print(f"Best stock cumulative loss: {best_cumulative_loss[-1]:.4f}")

print("part f")

prices = np.ones(((T // 12) + 1, N))
for t in range((T // 12)):
    doubles = np.random.choice([2.0, 0.0], size=N, p=[0.75, 0.25])
    prices[t + 1] = prices[t] * doubles


with np.errstate(invalid='ignore', divide='ignore'):
    losses = -(prices[1:] - prices[:-1]) / prices[:-1]
    losses = np.nan_to_num(losses, nan=0.0)

cumulative_losses = np.sum(losses, axis=0)
best_stock_idx = np.argmin(cumulative_losses)

best_cumulative_loss = np.cumsum(losses[:, best_stock_idx])

plt.figure()
plt.plot(np.arange(1, (T // 12) + 1), best_cumulative_loss)
plt.xlabel("Day")
plt.ylabel("Cumulative Loss")
plt.title("Cumulative Loss of Best Stock in Hindsight\n(Prices double or go to zero)")
plt.tight_layout()
plt.savefig("part_1f.png")

print(f"Best stock cumulative loss: {best_cumulative_loss[-1]:.4f}")