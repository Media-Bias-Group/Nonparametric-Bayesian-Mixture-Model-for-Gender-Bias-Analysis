"""AR1-DP Beta mixture model.

    Y_ti | s_ti = j  ~  Beta(mu_j * phi_j, (1 - mu_j) * phi_j),   logit(mu_j) = m_j
    (m_j, phi_j)     ~  G_0 = Normal(m_0, sigma_m^2) x Gamma(alpha_0, beta_0)
    G_t              ~  AR1-DP(psi, M, G_0), truncated at J components

The stick-breaking variables are xi_tj = 1 - (1 - Phi(eps_tj))^(1/M), where each
eps_.j follows a stationary Gaussian AR(1) process with coefficient psi.

This module contains the process, the base distribution with its adaptive
Metropolis-Hastings updates and the shared parts of the Gibbs sampler
(initialisation, allocation and component-parameter updates). The weight update
is in sampler.py.
"""
from typing import List, Optional, Tuple

import numpy as np
from scipy import stats
from scipy.special import expit, logit


class AR1DP:
    """Truncated AR1-DP stick-breaking construction."""

    def __init__(self, psi: float, M: float, J: int = 30):
        self.psi = psi
        self.M = M
        self.J = J

    def sample_epsilon(self, T: int) -> np.ndarray:
        epsilon = np.zeros((T, self.J - 1))
        epsilon[0] = np.random.randn(self.J - 1)
        sigma = np.sqrt(1.0 - self.psi ** 2)
        for t in range(1, T):
            epsilon[t] = self.psi * epsilon[t - 1] + sigma * np.random.randn(self.J - 1)
        return epsilon

    @staticmethod
    def epsilon_to_xi(epsilon: np.ndarray, M: float) -> np.ndarray:
        u = np.clip(stats.norm.cdf(epsilon), 1e-12, 1 - 1e-12)
        xi = 1.0 - (1.0 - u) ** (1.0 / M)
        return np.clip(xi, 1e-12, 1 - 1e-12)

    @staticmethod
    def xi_to_weights(xi: np.ndarray) -> np.ndarray:
        T, Jm1 = xi.shape
        weights = np.zeros((T, Jm1 + 1))
        stick = np.ones(T)
        for j in range(Jm1):
            weights[:, j] = xi[:, j] * stick
            stick *= 1.0 - xi[:, j]
            stick = np.maximum(stick, 1e-15)
        weights[:, -1] = stick
        return np.maximum(weights, 1e-15)

    @staticmethod
    def weights_from_epsilon(epsilon: np.ndarray, M: float) -> np.ndarray:
        return AR1DP.xi_to_weights(AR1DP.epsilon_to_xi(epsilon, M))

    def sample_weights(self, T: int) -> Tuple[np.ndarray, np.ndarray]:
        epsilon = self.sample_epsilon(T)
        return self.weights_from_epsilon(epsilon, self.M), epsilon


class AdaptiveTuner:
    """Robbins-Monro adaptation of a random-walk proposal SD towards a target acceptance rate."""

    def __init__(self, init_sd: float, target: float = 0.44, sd_min: float = 1e-4,
                 sd_max: float = 10.0, C: float = 1.0, alpha: float = 0.6, window_size: int = 100):
        self.log_sd = np.log(init_sd)
        self.target = target
        self.log_sd_min = np.log(sd_min)
        self.log_sd_max = np.log(sd_max)
        self.C = C
        self.alpha = alpha
        self.window_size = window_size
        self._n_updates = 0
        self._win_accepts = 0
        self._win_total = 0
        self._frozen = False

    def update(self, accepted: bool):
        if self._frozen:
            return
        self._win_accepts += int(accepted)
        self._win_total += 1
        if self._win_total >= self.window_size:
            self._n_updates += 1
            gamma = self.C / (self._n_updates ** self.alpha)
            rate = self._win_accepts / self._win_total
            self.log_sd = np.clip(self.log_sd + gamma * (rate - self.target),
                                  self.log_sd_min, self.log_sd_max)
            self._win_accepts = 0
            self._win_total = 0

    def freeze(self):
        self._frozen = True

    @property
    def sd(self) -> float:
        return np.exp(self.log_sd)


def estimate_prior_hyperparams(data_list: List[np.ndarray], beta_0_scale: float = 0.3) -> dict:
    """Empirical Bayes moment matching for the base-distribution hyperparameters."""
    all_y = np.clip(np.concatenate(data_list), 0.001, 0.999)
    logit_y = logit(all_y)
    mu = float(np.mean(all_y))
    var = float(np.var(all_y))
    phi_mom = max(mu * (1.0 - mu) / max(var, 1e-6) - 1.0, 2.0)
    alpha_0 = 4.0
    return dict(m_0=float(np.median(logit_y)), sigma_m=float(np.std(logit_y) * 1.5),
                alpha_0=alpha_0, beta_0=(beta_0_scale * alpha_0) / phi_mom)


class BetaBase:
    """Normal x Gamma base distribution with per-component adaptive univariate MH updates."""

    _SD_M_INIT = 0.20
    _SD_LOGPHI_INIT = 0.05
    _WINDOW = 100
    _SD_M_MIN, _SD_M_MAX = 1e-3, 2.0
    _SD_LOGPHI_MIN, _SD_LOGPHI_MAX = 1e-4, 1.0

    def __init__(self, m_0: float = 0.0, sigma_m: float = 2.0, alpha_0: float = 4.0,
                 beta_0: float = 0.5, J: int = 15):
        self.m_0 = m_0
        self.sigma_m = sigma_m
        self.alpha_0 = alpha_0
        self.beta_0 = beta_0
        self.J = J

    def init_adaptive(self, J: int):
        self.J = J
        self._tuner_m = [AdaptiveTuner(self._SD_M_INIT, sd_min=self._SD_M_MIN,
                                       sd_max=self._SD_M_MAX, window_size=self._WINDOW)
                         for _ in range(J)]
        self._tuner_logphi = [AdaptiveTuner(self._SD_LOGPHI_INIT, sd_min=self._SD_LOGPHI_MIN,
                                            sd_max=self._SD_LOGPHI_MAX, window_size=self._WINDOW)
                              for _ in range(J)]
        self._accepts_m = [0] * J
        self._total_m = [0] * J
        self._accepts_logphi = [0] * J
        self._total_logphi = [0] * J

    def freeze_tuners(self):
        for j in range(self.J):
            self._tuner_m[j].freeze()
            self._tuner_logphi[j].freeze()

    def sample(self, n: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        m = np.random.normal(self.m_0, self.sigma_m, size=n)
        phi = np.maximum(np.random.gamma(self.alpha_0, 1.0 / self.beta_0, size=n), 0.1)
        return m, phi

    @staticmethod
    def beta_log_likelihood(y: np.ndarray, m: float, phi: float) -> float:
        if phi <= 0 or not np.isfinite(m):
            return -np.inf
        mu = np.clip(expit(m), 1e-8, 1 - 1e-8)
        a = mu * phi
        b = (1.0 - mu) * phi
        if a < 1e-6 or b < 1e-6 or a > 1e6 or b > 1e6:
            return -np.inf
        value = np.sum(stats.beta.logpdf(y, a, b))
        return float(value) if np.isfinite(value) else -np.inf

    def log_prior_m(self, m: float) -> float:
        return float(stats.norm.logpdf(m, self.m_0, self.sigma_m))

    def log_prior_phi(self, phi: float) -> float:
        if phi <= 0:
            return -np.inf
        return float(stats.gamma.logpdf(phi, self.alpha_0, scale=1.0 / self.beta_0))

    def sample_posterior_mh(self, y: np.ndarray, m_cur: float, phi_cur: float, n_steps: int = 10,
                            cluster_idx: int = 0, burnin_phase: bool = True) -> Tuple[float, float]:
        """Alternating random-walk MH updates of m (phi fixed) and log phi (m fixed).

        Empty components are drawn from the base distribution.
        """
        if len(y) == 0:
            m_s, phi_s = self.sample(1)
            return float(m_s[0]), float(phi_s[0])

        log_phi_cur = np.log(max(phi_cur, 1e-10))
        j = cluster_idx
        for _ in range(n_steps):
            m_prop = float(np.random.normal(m_cur, self._tuner_m[j].sd))
            self._total_m[j] += 1
            accepted_m = False
            if abs(m_prop) <= 20:
                log_a = (self.beta_log_likelihood(y, m_prop, phi_cur) + self.log_prior_m(m_prop)
                         - self.beta_log_likelihood(y, m_cur, phi_cur) - self.log_prior_m(m_cur))
                accepted_m = np.log(np.random.rand()) < log_a
                if accepted_m:
                    m_cur = m_prop
                    self._accepts_m[j] += 1
            if burnin_phase:
                self._tuner_m[j].update(accepted_m)

            log_phi_prop = float(np.random.normal(log_phi_cur, self._tuner_logphi[j].sd))
            phi_prop = np.exp(log_phi_prop)
            self._total_logphi[j] += 1
            accepted_lp = False
            if 1e-4 < phi_prop < 1e6:
                log_a = (self.beta_log_likelihood(y, m_cur, phi_prop)
                         + self.log_prior_phi(phi_prop) + log_phi_prop
                         - self.beta_log_likelihood(y, m_cur, phi_cur)
                         - self.log_prior_phi(phi_cur) - log_phi_cur)
                accepted_lp = np.log(np.random.rand()) < log_a
                if accepted_lp:
                    phi_cur = phi_prop
                    log_phi_cur = log_phi_prop
                    self._accepts_logphi[j] += 1
            if burnin_phase:
                self._tuner_logphi[j].update(accepted_lp)
        return m_cur, phi_cur


class AR1DPMixtureBeta:
    """Shared state and Gibbs steps of the AR1-DP Beta mixture with fixed psi and M."""

    def __init__(self, J: int = 15, base_dist: Optional[BetaBase] = None, psi: float = 0.85,
                 M: float = 0.4, mh_steps_theta: int = 25):
        self.J = J
        self.base_dist = base_dist or BetaBase(J=J)
        self.psi = psi
        self.M = M
        self.mh_steps_theta = mh_steps_theta

    def initialize(self, data_list: List[np.ndarray]):
        """Place up to five components at data quantiles and draw the rest from the prior."""
        self.T = len(data_list)
        self.n = [len(y) for y in data_list]
        all_y = np.concatenate(data_list)
        y_var = np.var(all_y)
        m_init, phi_init = self.base_dist.sample(self.J)
        n_init = min(5, self.J)
        for k, q in enumerate(np.linspace(0.1, 0.9, n_init)):
            yq = np.clip(np.quantile(all_y, q), 0.01, 0.99)
            m_init[k] = logit(yq)
            phi_init[k] = np.clip(max(yq * (1 - yq) / max(y_var, 1e-6) - 1.0, 2.0), 2.0, 200.0)
        self.theta = {'m': m_init, 'phi': phi_init}
        self.s = []
        for t in range(self.T):
            distances = np.column_stack([(data_list[t] - expit(m_init[k])) ** 2 for k in range(n_init)])
            self.s.append(distances.argmin(axis=1).astype(int))
        self.w, self.epsilon = AR1DP(self.psi, self.M, self.J).sample_weights(self.T)
        self.base_dist.init_adaptive(self.J)
        self._mh_accepts = 0
        self._mh_total = 0

    def sample_allocations(self, data_list: List[np.ndarray]):
        for t in range(self.T):
            ll = np.zeros((self.n[t], self.J))
            for j in range(self.J):
                mu_j = np.clip(expit(self.theta['m'][j]), 1e-8, 1 - 1e-8)
                a_j = mu_j * self.theta['phi'][j]
                b_j = (1 - mu_j) * self.theta['phi'][j]
                if a_j < 1e-6 or b_j < 1e-6 or a_j > 1e6 or b_j > 1e6:
                    ll[:, j] = -1e10
                else:
                    v = stats.beta.logpdf(data_list[t], a_j, b_j)
                    ll[:, j] = np.where(np.isfinite(v), v, -1e10)
            log_post = ll + np.log(np.maximum(self.w[t], 1e-300))
            log_post -= log_post.max(axis=1, keepdims=True)
            probs = np.exp(log_post)
            probs /= probs.sum(axis=1, keepdims=True)
            cum = probs.cumsum(axis=1)
            self.s[t] = (np.random.rand(self.n[t], 1) > cum).sum(axis=1).clip(0, self.J - 1)

    def _mh_steps(self, n_obs: int) -> int:
        """Number of MH steps per component, proportional to sqrt(n_obs / 10) within [base, 5 x base]."""
        scale = np.sqrt(max(n_obs, 1) / 10.0)
        return int(np.clip(self.mh_steps_theta * scale, self.mh_steps_theta, 5 * self.mh_steps_theta))

    def sample_theta(self, data_list: List[np.ndarray], burnin_phase: bool = True):
        for j in range(self.J):
            mask = [self.s[t] == j for t in range(self.T)]
            if any(m.any() for m in mask):
                y = np.concatenate([data_list[t][mask[t]] for t in range(self.T) if mask[t].any()])
            else:
                y = np.array([])
            self.theta['m'][j], self.theta['phi'][j] = self.base_dist.sample_posterior_mh(
                y, self.theta['m'][j], self.theta['phi'][j], n_steps=self._mh_steps(len(y)),
                cluster_idx=j, burnin_phase=burnin_phase)
