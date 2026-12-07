"""Scalar summaries recorded during sampling for convergence diagnostics.

Label-invariant quantities (mixture moments, densities, occupied components,
log likelihood, co-clustering, aggregate trends) are the diagnostic targets.
Indexed component coordinates are recorded as well but are not identified.
"""
import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import beta

DENSITY_GRID = np.linspace(.05, .55, 21)


def summaries(model, data, years):
    mu, phi = expit(model.theta['m']), model.theta['phi']
    mixture = model.w @ mu
    variance = model.w @ (mu * (1 - mu) / (phi + 1) + mu ** 2) - mixture ** 2
    values = {'occupied_global': float(len(np.unique(np.concatenate(model.s))))}
    a, b = mu * phi, (1 - mu) * phi
    valid = (a >= 1e-6) & (b >= 1e-6) & (a <= 1e6) & (b <= 1e6)
    log_likelihood = 0.
    for t, year in enumerate(years):
        values[f'mixture_mean_{year}'] = mixture[t]
        values[f'mixture_variance_{year}'] = variance[t]
        values[f'occupied_{year}'] = float(len(np.unique(model.s[t])))
        lp = beta.logpdf(np.asarray(data[t])[:, None], a, b)
        lp = np.where(valid & np.isfinite(lp), lp, -1e10)
        log_likelihood += logsumexp(lp + np.log(np.maximum(model.w[t], 1e-300)), axis=1).sum()
        for j in range(model.J):
            values[f'weight_{year}_j{j}'] = model.w[t, j]
        for j in range(model.J - 1):
            values[f'epsilon_{year}_j{j}'] = model.epsilon[t, j]
    values['log_likelihood'] = float(log_likelihood)
    for j in range(model.J):
        values[f'mu_j{j}'] = mu[j]
        values[f'phi_j{j}'] = phi[j]
    return values


def coclustering_pairs(n, max_pairs=100):
    """Evenly spaced subset of observation pairs of the first year."""
    pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)], dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        pairs = pairs[np.linspace(0, len(pairs) - 1, max_pairs, dtype=int)]
    return pairs


def metrics(model, data, years, pairs):
    values = summaries(model, data, years)
    mu, phi = expit(model.theta['m']), model.theta['phi']
    densities = beta.pdf(DENSITY_GRID[None, :, None], (mu * phi)[None, None, :],
                         ((1 - mu) * phi)[None, None, :])[0]
    for t, year in enumerate(years):
        for k, g in enumerate(DENSITY_GRID):
            values[f'density_{year}_{g:.3f}'] = float(densities[k] @ model.w[t])
    z = np.asarray(model.s[0])
    together = z[pairs[:, 0]] == z[pairs[:, 1]]
    for k, (a, b) in enumerate(pairs):
        values[f'coclust_pair_{a}_{b}'] = float(together[k])
    values['coclust_pair_average'] = together.mean()
    for j in range(model.J - 1):
        values[f'epsilon_projection_stick_{j}'] = float(model.epsilon[0, j])
    return values


class TrendPlan:
    """Per-draw series trends implied by the allocated component means.

    For every series observed in at least two years: the OLS slope of its
    allocated component means over time and its rate of component changes
    between adjacent years.
    """

    def __init__(self, labels, years):
        calendar = np.asarray(years, dtype=float)
        if len(labels) != len(calendar) or np.any(np.diff(calendar) <= 0):
            raise ValueError('Need aligned labels and increasing years')
        groups = {}
        offset = 0
        for t, names in enumerate(labels):
            names = list(map(str, names))
            for i, name in enumerate(names):
                groups.setdefault(name, []).append((offset + i, calendar[t]))
            offset += len(names)
        self.labels = np.array(sorted(k for k, g in groups.items() if len(g) >= 2))
        width = max(len(groups[k]) for k in self.labels)
        self.indices = np.zeros((len(self.labels), width), dtype=int)
        self.adjacent = np.zeros((len(self.labels), width - 1), dtype=bool)
        self.centered_times, self.denominators, self.lengths = [], [], []
        for row, name in enumerate(self.labels):
            idx = np.array([a for a, _ in groups[name]])
            times = np.array([b for _, b in groups[name]])
            x = times - times.mean()
            self.indices[row] = idx[0]
            self.indices[row, :len(idx)] = idx
            self.centered_times.append(x)
            self.denominators.append(np.dot(x, x))
            self.lengths.append(len(idx))
            self.adjacent[row, :len(idx) - 1] = np.isclose(np.diff(times), 1.)
        self.n_adjacent = self.adjacent.sum(axis=1)

    def evaluate(self, allocations, theta):
        z = np.concatenate(allocations).astype(int, copy=False)
        fitted = expit(theta['m'])[z[self.indices]]
        slopes = np.empty(len(self.labels))
        for i, (x, den, n) in enumerate(zip(self.centered_times, self.denominators, self.lengths)):
            values = fitted[i, :n][None, :]
            slopes[i] = ((values - values[:, [0]]) @ x / den)[0]
        zz = z[self.indices]
        changes = (zz[:, 1:] != zz[:, :-1]) & self.adjacent
        rates = np.divide(changes.sum(axis=1), self.n_adjacent,
                          out=np.full(len(self.labels), np.nan), where=self.n_adjacent > 0)
        return dict(positive_slope_fraction=float(np.mean(slopes > 0)), mean_slope=float(slopes.mean()),
                    mean_transition_rate=float(np.nanmean(rates)) if np.any(self.n_adjacent > 0) else np.nan)
