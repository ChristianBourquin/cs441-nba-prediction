"""Paired comparisons; pure Python so tests can run without ML packages."""
import math
import random
from collections import defaultdict
from datetime import date, timedelta

from core import require


def exact_mcnemar(y, pred_a, pred_b):
    require(len(y) == len(pred_a) == len(pred_b) and len(y) > 0, "Mismatched comparison lengths.")
    a_only = sum(a == t and b != t for t, a, b in zip(y, pred_a, pred_b))
    b_only = sum(b == t and a != t for t, a, b in zip(y, pred_a, pred_b))
    n = a_only + b_only
    # Exact two-sided Binomial(n, 0.5) test on discordant pairs.
    # Python integers avoid overflow; ratio is converted to float only at the end.
    numerator = 2 * sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1)) if n else 1
    p = min(1.0, numerator / (2 ** n)) if n else 1.0
    return {"a_only_correct": a_only, "b_only_correct": b_only, "mcnemar_p": p}


def holm_adjust(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, previous = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted


def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] * (hi - position) + values[hi] * (position - lo) if hi != lo else values[lo]


def block_bootstrap_difference(dates, y, pred_a, pred_b, repetitions=5000, block_days=7, seed=441):
    """Resample paired accuracy differences in moving blocks of calendar days.

    Keeps games on the same date together and short-range chronology within blocks.
    This is an approximate sensitivity analysis, not a proof of independence.
    """
    require(len(dates) == len(y) == len(pred_a) == len(pred_b) and bool(dates), "Length mismatch.")
    by_day = defaultdict(list)
    for day, t, a, b in zip(dates, y, pred_a, pred_b):
        by_day[date.fromisoformat(day)].append(int(a == t) - int(b == t))
    first, last = min(by_day), max(by_day)
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    require(len(days) >= block_days >= 1, "Not enough calendar days for the chosen block length.")
    daily = [(sum(by_day[d]), len(by_day[d])) for d in days]
    rng, samples = random.Random(seed), []
    for _ in range(repetitions):
        total_diff = total_n = used_days = 0
        while used_days < len(days):
            start = rng.randrange(len(days) - block_days + 1)
            take = min(block_days, len(days) - used_days)
            for difference, n in daily[start:start + take]:
                total_diff += difference
                total_n += n
            used_days += take
        if total_n:
            samples.append(total_diff / total_n)
    require(len(samples) >= repetitions * 0.9, "Too few nonempty bootstrap samples.")
    point = sum(int(a == t) - int(b == t) for t, a, b in zip(y, pred_a, pred_b)) / len(y)
    return {"accuracy_difference": point, "block_ci_low": quantile(samples, 0.025),
            "block_ci_high": quantile(samples, 0.975), "block_days": block_days}
