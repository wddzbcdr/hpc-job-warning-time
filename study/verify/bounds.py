"""Numerical check of the two bounds that the appendices of the paper prove. Random cases, no data. usage: bounds.py

1. Saving of checkpoint intervals adapted to risk classes: 1 - sum sqrt(p q) <= 1 - sqrt(2 (1 - A)), A = AUROC of a score that orders the classes by q / p.
2. False alarms of test 1: P(H >= h) <= P(Poisson(sum p) >= h) for h > sum p + 1, H a sum of independent indicators. For h = 1 the exact value is at most
   sum p, and the Poisson value is less than 3% too low while it stays below 0.05."""
import numpy as np
from scipy.stats import poisson

rng = np.random.default_rng(0)
CASES = 20_000

worst = np.inf
for _ in range(CASES):
    n = rng.integers(2, 30)
    p, q = rng.dirichlet(np.full(n, rng.choice([0.1, 1, 10]))), rng.dirichlet(np.full(n, rng.choice([0.1, 1, 10])))
    p = np.maximum(p, 1e-12)
    p, r = p / p.sum(), q / p
    r = r / (p @ r)
    q = p * r
    auroc = q @ ((r[:, None] > r) + 0.5 * (r[:, None] == r)) @ p
    worst = min(worst, 1 - np.sqrt(max(2 * (1 - auroc), 0)) - (1 - np.sqrt(p * q).sum()))
print(f"bound on the saving: {CASES} cases, smallest distance to the bound {worst:.2e}")
assert worst > -1e-9

broken, checked = 0, 0
for _ in range(CASES):
    p = rng.beta(rng.choice([0.2, 1, 5]), rng.choice([2, 10, 100]), rng.integers(1, 40))
    d = np.ones(1)                                      # exact distribution of the number of warned incidents
    for x in p:
        d = np.convolve(d, [1 - x, x])
    tail = d[::-1].cumsum()[::-1]
    h = np.arange(len(tail))
    ok = h > p.sum() + 1
    checked += int(ok.sum())
    broken += int((tail[ok] > poisson.sf(h[ok] - 1, p.sum()) * (1 + 1e-9) + 1e-14).sum())
print(f"tail of test 1: {CASES} cases, {checked} tails, above the Poisson value {broken}")
assert broken == 0

x = np.linspace(1e-6, -np.log(0.95), 1000)
print(f"one hit: the exact value is at most {100 * (x / -np.expm1(-x) - 1).max():.1f}% above the Poisson value")
