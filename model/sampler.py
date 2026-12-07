"""Allocation-marginalised Gibbs sampler for the AR1-DP Beta mixture.

One iteration (MarginalizedMixture.step):
  1. component parameters (m_j, phi_j) | allocations, y      adaptive univariate MH
  2. stick variables eps | theta, y, allocations integrated out
                                                              coordinate-wise random-walk MH
  3. allocations s | theta, weights, y                        exact Gibbs draw

Proposal scales of step 2 start from the local curvature of the log posterior,
are adapted during warm-up only and are fixed afterwards.
"""
import numpy as np
from scipy.special import expit
from scipy.stats import beta

from model.ar1dp_model import AR1DP, AR1DPMixtureBeta, AdaptiveTuner


def precision(T, psi):
    """Precision matrix of a stationary AR(1) process with unit marginal variance."""
    if T == 1:
        return np.ones((1, 1))
    Q = np.diag([1.] + [1. + psi ** 2] * (T - 2) + [1.])
    for t in range(T - 1):
        Q[t, t + 1] = Q[t + 1, t] = -psi
    return Q / (1 - psi ** 2)


def scales_from_curvature(model):
    """Initial proposal SDs 2.4 / sqrt(curvature) for every stick coordinate."""
    Q = precision(model.T, model.psi)
    scales = np.zeros_like(model.epsilon)
    counts = np.array([np.bincount(s, minlength=model.J) for s in model.s])
    h = 1e-3
    for t in range(model.T):
        def log_likelihood(row):
            w = AR1DP.weights_from_epsilon(row[None, :], model.M)[0]
            return np.dot(counts[t], np.log(np.maximum(w, 1e-300)))
        row = model.epsilon[t].copy()
        base = log_likelihood(row)
        for j in range(model.J - 1):
            plus, minus = row.copy(), row.copy()
            plus[j] += h
            minus[j] -= h
            curvature = Q[t, t] - (log_likelihood(plus) - 2 * base + log_likelihood(minus)) / h ** 2
            scales[t, j] = np.clip(2.4 / np.sqrt(max(curvature, Q[t, t] * .1)), .01, 5.)
    return scales


def likelihood_kernels(data, theta):
    """Per-observation Beta densities of all components, scaled by their row maximum."""
    mu = np.clip(expit(theta['m']), 1e-8, 1 - 1e-8)
    phi = np.array(theta['phi'])
    a, b = mu * phi, (1 - mu) * phi
    valid = (a >= 1e-6) & (b >= 1e-6) & (a <= 1e6) & (b <= 1e6)
    output = []
    for y in data:
        logpdf = beta.logpdf(np.asarray(y)[:, None], a, b)
        logpdf = np.where(valid & np.isfinite(logpdf), logpdf, -1e10)
        shift = logpdf.max(axis=1)
        output.append((np.exp(logpdf - shift[:, None]), shift))
    return output


def row_log_likelihood(kernel, weights):
    scaled, shift = kernel
    return float((np.log(scaled @ weights) + shift).sum())


def marginal_log_likelihood(data, theta, weights):
    """log p(y | theta, w) with the allocations summed out."""
    return sum(row_log_likelihood(k, w) for k, w in zip(likelihood_kernels(data, theta), weights))


def marginalized_update(model, data, scales):
    """One sweep of coordinate-wise random-walk MH on p(eps | theta, y)."""
    kernels = likelihood_kernels(data, model.theta)
    Q = precision(model.T, model.psi)
    weights = AR1DP.weights_from_epsilon(model.epsilon, model.M)
    likelihood = np.array([row_log_likelihood(k, w) for k, w in zip(kernels, weights)])
    accepted = np.zeros_like(model.epsilon)
    for t in range(model.T):
        for j in range(model.J - 1):
            current = model.epsilon[t, j]
            proposal = np.random.normal(current, scales[t, j])
            delta = proposal - current
            row = model.epsilon[t:t + 1].copy()
            row[0, j] = proposal
            proposed = AR1DP.weights_from_epsilon(row, model.M)[0]
            proposed_likelihood = row_log_likelihood(kernels[t], proposed)
            prior = -delta * np.dot(Q[t], model.epsilon[:, j]) - .5 * Q[t, t] * delta ** 2
            if np.log(np.random.rand()) < proposed_likelihood - likelihood[t] + prior:
                model.epsilon[t, j] = proposal
                weights[t] = proposed
                likelihood[t] = proposed_likelihood
                accepted[t, j] = 1
    model.w = weights
    return accepted


class MarginalizedMixture(AR1DPMixtureBeta):
    """AR1-DP Beta mixture sampled with the allocation-marginalised weight update."""

    def __init__(self, J=15, base_dist=None, psi=.85, M=.4, mh_steps_theta=5):
        super().__init__(J=J, base_dist=base_dist, psi=psi, M=M, mh_steps_theta=mh_steps_theta)

    def initialize(self, data_list):
        super().initialize(data_list)
        scales = scales_from_curvature(self)
        self._coordinate_tuners = [[AdaptiveTuner(init_sd=scales[t, j], target=.44, sd_min=.01,
                                                  sd_max=5., window_size=50)
                                    for j in range(self.J - 1)] for t in range(self.T)]
        self._coordinate_accepts = np.zeros_like(self.epsilon)
        self._coordinate_totals = np.zeros_like(self.epsilon)
        self._coordinate_frozen = False

    def weight_proposal_scales(self):
        return np.array([[t.sd for t in row] for row in self._coordinate_tuners])

    def freeze_weight_tuners(self):
        for row in self._coordinate_tuners:
            for tuner in row:
                tuner.freeze()
        self._coordinate_frozen = True

    def freeze_all_tuners(self):
        self.freeze_weight_tuners()
        self.base_dist.freeze_tuners()

    def step(self, data, burnin_phase=False):
        if burnin_phase and self._coordinate_frozen:
            raise RuntimeError('Cannot adapt frozen proposal scales')
        if not burnin_phase and not self._coordinate_frozen:
            self.freeze_weight_tuners()
        self.sample_theta(data, burnin_phase=burnin_phase)
        accepted = marginalized_update(self, data, self.weight_proposal_scales())
        self.sample_allocations(data)
        self._coordinate_accepts += accepted
        self._coordinate_totals += 1
        self._mh_accepts += int(accepted.sum())
        self._mh_total += accepted.size
        if burnin_phase:
            for t, j in np.ndindex(accepted.shape):
                self._coordinate_tuners[t][j].update(bool(accepted[t, j]))
        return accepted

    def fit(self, data_list, n_iter=50000, burnin=25000, thin=10, random_state=None):
        """Run one chain in memory and return the retained draws."""
        if not 0 < burnin < n_iter or thin < 1:
            raise ValueError('Invalid sampling schedule')
        if random_state is not None:
            np.random.seed(random_state)
        self.initialize(data_list)
        self.sample_allocations(data_list)
        result = dict(data=data_list, s=[], w=[], theta=[], epsilon=[])
        for it in range(n_iter):
            self.step(data_list, burnin_phase=it < burnin)
            if it == burnin - 1:
                self.freeze_all_tuners()
            if it >= burnin and (it - burnin) % thin == 0:
                result['s'].append([z.copy() for z in self.s])
                result['w'].append(self.w.copy())
                result['theta'].append({k: v.copy() for k, v in self.theta.items()})
                result['epsilon'].append(self.epsilon.copy())
        return result
