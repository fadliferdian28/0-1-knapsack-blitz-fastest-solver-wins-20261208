"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads the single .in file in /input and writes answers to
/output/<same stem>.out, one line per case.

Per case the cheapest exact method is picked:
  * all usable items fit -> their total value
  * meet-in-the-middle when the usable count is small
  * DP over capacities when n * W is small
  * DP over values (min weight per value) when n * total value is small
  * Pareto-frontier merge otherwise, with a cap and a DP fallback
Per weight class only the items that could ever be taken are kept
(at most W//w of weight w). Every method is exact.
"""

import os
from bisect import bisect_right

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

INF = 1 << 62
CAP = 2_000_000          # cell budget for either DP
FRONTIER_CAP = 4000      # Pareto frontier size cap


def dp_capacity(items, W):
    """0/1 DP over capacities. dp[c] = best value with weight at most c.
    Returns dp[W]. The update range must run to W every round: dp is
    flat beyond the running total weight, not zero there."""
    dp = [0] * (W + 1)
    hi = W + 1
    for w, v in items:
        # dp[c] = max(dp[c], dp[c-w] + v) for w <= c <= W
        shifted = [x + v for x in dp[:hi - w]]
        dp[w:hi] = [a if a >= b else b for a, b in zip(dp[w:hi], shifted)]
    return dp[W]


def dp_value(items, W, totv):
    """0/1 DP over values: dp[x] = min weight achieving value x."""
    dp = [INF] * (totv + 1)
    dp[0] = 0
    lim = 0
    for w, v in items:
        lim += v
        if lim > totv:
            lim = totv
        hi = lim + 1
        shifted = [x + w for x in dp[:hi - v]]
        dp[v:hi] = [a if a <= b else b for a, b in zip(dp[v:hi], shifted)]
    ans = lim
    while dp[ans] > W:
        ans -= 1
    return ans


def _prune_frontier(pairs):
    """pairs sorted by weight asc (value asc for equal weights).
    Keep only pairs with strictly increasing value, so for each
    weight only the best value survives."""
    out = []
    best = -1
    ap = out.append
    for w, v in pairs:
        if v > best:
            ap((w, v))
            best = v
    return out


def _half_frontier(part, W):
    # Halves have at most 15 items, so the unpruned subset list caps at
    # 32768 pairs: build it by doubling, then sort and prune once.
    cur = [(0, 0)]
    for w, v in part:
        cur += [(ww + w, vv + v) for ww, vv in cur if ww + w <= W]
    return _prune_frontier(sorted(cur))


def meet_in_middle(items, W):
    h = len(items) // 2
    fa = _half_frontier(items[:h], W)
    fb = _half_frontier(items[h:], W)
    bw = [p[0] for p in fb]
    bv = [p[1] for p in fb]
    best = 0
    for w, v in fa:
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            s = v + bv[i]
            if s > best:
                best = s
    return best


def pareto(items, W, cap=FRONTIER_CAP):
    """Pareto frontier merge. Returns best value, or None if the
    frontier outgrows cap."""
    front = [(0, 0)]
    for w, v in items:
        add = [(ww + w, vv + v) for ww, vv in front if ww + w <= W]
        front = _prune_frontier(sorted(front + add))
        if len(front) > cap:
            return None
    return front[-1][1]


def solve_case(items, W):
    """items: list of (weight, value) usable items (w <= W, v > 0).
    Returns the exact maximum total value."""
    n = len(items)
    if n == 0:
        return 0
    tw = 0
    tv = 0
    for w, v in items:
        tw += w
        tv += v
    if tw <= W:
        return tv
    # Sound prune: for each weight w, at most W//w items of that weight
    # can ever be taken, so keep only the W//w highest-value ones.
    # (Pairwise "dominance" pruning is NOT sound for 0/1 knapsack:
    # e.g. (2,10),(3,10) with W=5 has optimum 20 using both, yet
    # (2,10) dominates (3,10) by weight and value.)
    items.sort(key=lambda p: (p[0], -p[1]))
    kept = []
    kap = kept.append
    i = 0
    while i < n:
        w = items[i][0]
        k = W // w
        j = i
        while j < n and items[j][0] == w and j - i < k:
            kap(items[j])
            j += 1
        while j < n and items[j][0] == w:
            j += 1
        i = j
    items = kept
    n = len(items)
    tw = 0
    tv = 0
    for w, v in items:
        tw += w
        tv += v
    if tw <= W:
        return tv
    if n == 1:
        return items[0][1]
    cap_cost = n * W
    val_cost = n * tv
    mitm_cost = 1 << (n // 2 + 1)
    if n <= 30 and mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return meet_in_middle(items, W)
    if cap_cost <= CAP and cap_cost <= val_cost:
        return dp_capacity(items, W)
    if val_cost <= CAP:
        return dp_value(items, W, tv)
    if cap_cost <= CAP:
        return dp_capacity(items, W)
    ans = pareto(items, W)
    if ans is not None:
        return ans
    # Unreachable for inputs meeting the stated bounds (one of the two
    # DPs is then within budget). Guard the DP array sizes so a
    # pathological input degrades instead of crashing on allocation.
    if tv <= CAP:
        return dp_value(items, W, tv)
    if W <= CAP:
        return dp_capacity(items, W)
    ans = pareto(items, W, cap=200000)
    if ans is not None:
        return ans
    return pareto(items, W, cap=1 << 62)


def solve_all(nums):
    """nums: flat list of ints for the whole file. Returns answers."""
    t = nums[0]
    i = 1
    out = []
    ap = out.append
    for _ in range(t):
        n = nums[i]
        W = nums[i + 1]
        i += 2
        if n == 0:
            ap(0)
            continue
        items = []
        iap = items.append
        end = i + 2 * n
        while i < end:
            w = nums[i]
            v = nums[i + 1]
            i += 2
            if w <= W and v:
                iap((w, v))
        ap(solve_case(items, W))
    return out


def main():
    names = [f for f in os.listdir(INPUT_DIR) if f.endswith(".in")]
    names.sort()
    name = names[0]
    with open(os.path.join(INPUT_DIR, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    answers = solve_all(nums)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = name[:-3]
    with open(os.path.join(OUTPUT_DIR, stem + ".out"), "w") as fh:
        fh.write("\n".join(map(str, answers)))
        fh.write("\n")


if __name__ == "__main__":
    main()
