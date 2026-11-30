"""CPU-only scaling fits. N is a parameter count and D is a token count.

Without audited compute, C = 6 N D is the analytical convention. Points with C
use their measured cost curve and constrain allocation to observed sizes.
For MoE, supply effective N explicitly when desired;
this statistical N is not the active parameter count used to estimate FLOPs.
The coupled law is E + A N^-alpha + B D^-beta + G N^-alpha D^-beta.
Its interaction is a phenomenological model, not a reproduction of Farseer.
"""
from __future__ import annotations

from typing import Any
import math
import numpy as np


def moe_effective_params(n_active: float, n_total: float) -> float:
    """Geometric-mean capacity proxy, in the same units as the inputs."""
    if not (math.isfinite(n_active) and math.isfinite(n_total)
            and 0 < n_active <= n_total):
        raise ValueError("Require finite 0 < n_active <= n_total")
    return math.sqrt(n_active) * math.sqrt(n_total)


def _value(point: dict, keys: tuple[str, ...]) -> float:
    for key in keys:
        if key in point:
            return float(point[key])
    raise ValueError(f"Point is missing {keys[0]} (accepted aliases: {keys})")


def _data(points: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.array([_value(p, ('N', 'n', 'params', 'n_params')) for p in points])
    d = np.array([_value(p, ('D', 'd', 'tokens', 'n_tokens')) for p in points])
    y = np.array([_value(p, ('loss', 'L', 'l')) for p in points])
    if not len(n) or not all(np.all(np.isfinite(x) & (x > 0)) for x in (n, d, y)):
        raise ValueError("N, D, and loss must be finite and positive")
    return n, d, y


def _fit(points: list[dict], fixed_E: float | None, coupled: bool) -> dict[str, Any]:
    n, d, y = _data(points)
    count = 4 + int(fixed_E is None) + int(coupled)
    if len(y) < count:
        raise ValueError(f"At least {count} observations are required")
    if fixed_E is not None and not (math.isfinite(fixed_E) and 0 <= fixed_E < y.min()):
        raise ValueError("fixed_E must be finite, nonnegative, and below every loss")
    if np.ptp(np.log(n)) == 0 or np.ptp(np.log(d)) == 0:
        raise ValueError("Both N and D must vary to identify their exponents")
    ln0, ld0 = float(np.mean(np.log(n))), float(np.mean(np.log(d)))
    x, z = np.log(n) - ln0, np.log(d) - ld0
    free = fixed_E is None
    scale = float(np.mean(y))

    def evaluate(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, b, alpha, beta = np.exp(t[:4])
        u = a * np.exp(np.clip(-alpha * x, -100, 100))
        v = b * np.exp(np.clip(-beta * z, -100, 100))
        w = np.exp(np.clip(t[4] - alpha * x - beta * z, -100, 100)) if coupled else np.zeros_like(x)
        e = t[-1] if free else fixed_E
        jac = [u, v, -alpha * x * (u + w), -beta * z * (v + w)]
        if coupled:
            jac.append(w)
        if free:
            jac.append(np.ones_like(x))
        return e + u + v + w, np.stack(jac, axis=1)

    def bound(t: np.ndarray) -> np.ndarray:
        t = t.copy()
        t[:2] = np.clip(t[:2], -40, 40)
        t[2:4] = np.clip(t[2:4], math.log(.001), math.log(3.0))
        if coupled:
            t[4] = np.clip(t[4], -40, 40)
        if free:
            t[-1] = np.clip(t[-1], 0, float(y.min()) * (1 - 1e-10))
        return t

    best = None
    for exponent, e_fraction in ((.3, .5), (.1, .1), (.6, .8)):
        e0 = float(y.min()) * e_fraction if free else float(fixed_E)
        amplitude = max((scale - e0) / (3 if coupled else 2), 1e-8)
        t = np.array([math.log(amplitude), math.log(amplitude),
                      math.log(exponent), math.log(exponent)]
                     + ([math.log(amplitude)] if coupled else []) + ([e0] if free else []))
        damping = 1e-3
        iterations = 0
        for iterations in range(160):
            pred, jac = evaluate(t)
            residual = (pred - y) / scale
            j = jac / scale
            cost = float(residual @ residual)
            h = j.T @ j
            try:
                delta = np.linalg.solve(h + damping * np.diag(np.maximum(np.diag(h), 1e-10)),
                                        -j.T @ residual)
            except np.linalg.LinAlgError:
                damping *= 10
                continue
            candidate = bound(t + delta)
            rnew = (evaluate(candidate)[0] - y) / scale
            newcost = float(rnew @ rnew)
            if newcost < cost:
                t = candidate
                damping = max(damping / 3, 1e-12)
                if cost - newcost < 1e-16 or np.linalg.norm(delta) < 1e-9:
                    break
            else:
                damping = min(damping * 10, 1e12)
        pred, jac = evaluate(t)
        cost = float(np.sum((pred - y) ** 2))
        if best is None or cost < best[0]:
            best = (cost, t, pred, jac, iterations + 1)
    assert best is not None
    sse, t, pred, jac, iterations = best
    a, b, alpha, beta = map(float, np.exp(t[:4]))
    e = float(t[-1]) if free else float(fixed_E)
    log_a, log_b = math.log(a) + alpha * ln0, math.log(b) + beta * ld0
    params = {'E': e, 'A': math.exp(log_a), 'B': math.exp(log_b), 'alpha': alpha, 'beta': beta}
    log_g = float(t[4] + alpha * ln0 + beta * ld0) if coupled else None
    if coupled:
        params['G'] = math.exp(log_g)

    audited = any("C" in point for point in points)
    if audited and not all("C" in point for point in points):
        raise ValueError("Audited compute must be supplied for every fit point")
    observed_c = np.array([float(point["C"]) for point in points]) if audited else 6 * n * d
    if not np.all(np.isfinite(observed_c) & (observed_c > 0)):
        raise ValueError("Audited compute must be finite and positive")
    unique_n = np.unique(n)
    cost_curve = np.array([np.mean((observed_c / d)[n == size]) for size in unique_n])

    def optimal(compute: float) -> dict[str, float]:
        if not math.isfinite(compute) or compute < 6:
            raise ValueError("Compute budget must be finite and >= 6 FLOPs")
        if audited:
            # T0 data cannot support extrapolation to single-parameter models.
            # Interpolate the audited per-token cost across observed model sizes.
            def allocation(log_n):
                log_cost = float(np.interp(log_n, np.log(unique_n), np.log(cost_curve)))
                return math.log(compute) - log_cost

            def audited_loss(log_n):
                log_d = allocation(log_n)
                return (e + math.exp(log_a - alpha * log_n) + math.exp(log_b - beta * log_d)
                        + (math.exp(log_g - alpha * log_n - beta * log_d) if coupled else 0.))

            grid = np.linspace(float(np.log(n.min())), float(np.log(n.max())), 513)
            index = min(range(len(grid)), key=lambda i: audited_loss(float(grid[i])))
            log_n = float(grid[index])
            return {"C": compute, "N": math.exp(log_n), "D": math.exp(allocation(log_n)),
                    "loss": audited_loss(log_n)}
        log_product = math.log(compute / 6)

        def loss_at(log_n: float) -> float:
            log_d = log_product - log_n
            return (e + math.exp(log_a - alpha * log_n) + math.exp(log_b - beta * log_d)
                    + (math.exp(log_g - alpha * log_n - beta * log_d) if coupled else 0.))

        if coupled:
            lo, hi = 0., log_product
            ratio = (math.sqrt(5) - 1) / 2
            left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
            fl, fr = loss_at(left), loss_at(right)
            for _ in range(72):
                if fl < fr:
                    hi, right, fr = right, left, fl
                    left = hi - ratio * (hi - lo)
                    fl = loss_at(left)
                else:
                    lo, left, fl = left, right, fr
                    right = lo + ratio * (hi - lo)
                    fr = loss_at(right)
            log_n = (lo + hi) / 2
        else:
            log_n = (log_a + math.log(alpha) - log_b - math.log(beta) + beta * log_product) / (alpha + beta)
            log_n = min(max(log_n, 0.), log_product)
        return {'C': compute, 'N': math.exp(log_n), 'D': math.exp(log_product - log_n),
                'loss': loss_at(log_n)}

    rank = int(np.linalg.matrix_rank(jac))
    warnings = []
    if len(y) <= count:
        warnings.append('No residual degrees of freedom; the fit does not establish predictive validity.')
    if rank < count:
        warnings.append('Rank-deficient fit: parameters are not identifiable from these observations.')
    if audited:
        warnings.append("Allocation is bounded to observed model sizes using interpolated audited FLOPs/token; no extrapolation claim.")
    if free:
        warnings.append('Free E can be weakly identified; fix E or validate on held-out scaling rungs.')
    if coupled:
        warnings.append('Interaction is phenomenological; compare held-out errors before selecting it.')
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = (1 - sse / sst) if sst > 0 else (1.0 if sse < 1e-20 else 0.0)
    budgets = np.geomspace(max(6., float(observed_c.min())), max(6., float(observed_c.max())), 20)
    return {'params': params, **params, 'r2': r2, 'R2': r2,
            'mape': float(np.mean(np.abs((pred - y) / y)) * 100), 'mape_units': 'percent',
            'predicted_losses': pred.tolist(), 'residuals': (pred - y).tolist(),
            'frontier': [optimal(float(c)) for c in budgets], 'optimal_allocation': optimal,
            'rank': rank, 'n_points': len(y), 'n_fit_parameters': count,
            'iterations': iterations, 'warnings': warnings,
            'compute_convention': ('C = interpolated audited FLOPs/token * D; observed N support' if audited
                                   else 'C = 6 N D; N and D are absolute counts'),
            'law': 'E + A*N**(-alpha) + B*D**(-beta)' + (' + G*N**(-alpha)*D**(-beta)' if coupled else '')}


def fit_chinchilla_power_law(points: list[dict], fixed_E: float | None = None) -> dict[str, Any]:
    """Fit positive coefficients/exponents by deterministic damped Gauss–Newton.

    MAPE is a percentage. ``optimal_allocation(C)`` evaluates arbitrary budgets;
    ``frontier`` is a ready-to-plot list spanning observed training compute.
    Fits are descriptive; rank and warnings expose weak experimental designs.
    """
    return _fit(points, fixed_E, False)


def fit_coupled_nd_law(points: list[dict], fixed_E: float | None = None) -> dict[str, Any]:
    """Fit the positive shared-exponent interaction G*N^-alpha*D^-beta."""
    return _fit(points, fixed_E, True)


def verify_scaling_ladder(rungs: list[dict]) -> dict[str, Any]:
    """Check >=3 rungs, >=2x compute spacing, and strictly decreasing loss.

    Rungs accept C/compute/flops, or N and D to derive C=6ND. Sorting is by
    compute; spacing is compute spacing, not a claim about individual N or D.
    """
    rows = []
    for rung in rungs:
        if any(k in rung for k in ('C', 'compute', 'flops')):
            c = _value(rung, ('C', 'compute', 'flops'))
        elif "flops_per_token" in rung:
            d = _value(rung, ('D', 'd', 'tokens', 'n_tokens'))
            c = float(rung["flops_per_token"]) * d
        else:
            n = _value(rung, ('N', 'n', 'params', 'n_params'))
            d = _value(rung, ('D', 'd', 'tokens', 'n_tokens'))
            if not (math.isfinite(n) and math.isfinite(d) and n > 0 and d > 0):
                raise ValueError('Rung N and D must be finite and positive')
            c = 6 * n * d
        loss = _value(rung, ('loss', 'L', 'l'))
        if not (math.isfinite(c) and c > 0 and math.isfinite(loss) and loss > 0):
            raise ValueError('Rung compute and loss must be finite and positive')
        rows.append({'compute': c, 'loss': loss})
    rows.sort(key=lambda r: r['compute'])
    ratios = [b['compute'] / a['compute'] for a, b in zip(rows, rows[1:])]
    gains = [a['loss'] - b['loss'] for a, b in zip(rows, rows[1:])]
    checks = {'at_least_three_rungs': len(rows) >= 3,
              'at_least_2x_spacing': all(r >= 2 - 1e-12 for r in ratios),
              'monotonic_gain': all(g > 0 for g in gains)}
    warnings = [name for name, valid in checks.items() if not valid]
    return {'valid': all(checks.values()), 'passed': all(checks.values()),
            'checks': checks, 'warnings': warnings, 'rungs': rows,
            'spacing_ratios': ratios, 'loss_gains': gains}
