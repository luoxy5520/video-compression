"""Exact, order-averaged contrasts; does not assume additive error energies."""
from itertools import permutations
from math import factorial

def shapley_contrasts(values, factors):
    """values maps frozenset(active factors) to a scalar loss."""
    result = dict.fromkeys(factors, 0.0)
    for order in permutations(factors):
        active = frozenset()
        for factor in order:
            after = active | {factor}
            result[factor] += (values[after] - values[active]) / factorial(len(factors))
            active = after
    baseline = values[frozenset()]
    endpoint = values[frozenset(factors)]
    if abs(sum(result.values()) - (endpoint-baseline)) > 1e-9 * max(1, abs(endpoint), abs(baseline)):
        raise ArithmeticError('contrast decomposition does not close')
    return dict(baseline=baseline, endpoint=endpoint, contributions=result)
