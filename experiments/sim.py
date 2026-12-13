"""Heston--jump simulator and hedging environment (vectorised, PyTorch-friendly)."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import norm


@dataclass
class HestonJump:
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.5
    rho: float = -0.7
    lam: float = 6.0 / 252.0   # daily jump probability
    mu_j: float = -0.02
    sigma_j: float = 0.04
    r: float = 0.02
    q: float = 0.015
    cost: float = 2e-4
    fixed_cost: float = 0.0


def simulate_paths(B: int, T: int, p: HestonJump, seed: int = 0,
                   dt: float = 1.0 / 252.0):
    """Simulate B paths of the Heston--jump model over T steps.

    The jump intensity is heterogeneous across paths: each path draws
    lambda_i = lambda * exp(0.5 Z_i), clipped to [0.2, 3] lambda.  This makes
    the jump-intensity feature informative for the hedging policy and gives
    the random-process ablation a fair test.
    """
    rng = np.random.default_rng(seed)
    shape = 2.0 * p.kappa * p.theta / p.xi ** 2
    scale = p.xi ** 2 / (2.0 * p.kappa)
    v0 = rng.gamma(shape, scale, size=B)
    v = np.clip(v0, 1e-4, 1.0)
    lam_path = np.clip(p.lam * np.exp(0.5 * rng.standard_normal(B)),
                       0.2 * p.lam, 3.0 * p.lam)
    S = np.full(B, 100.0)
    S_path = np.empty((B, T + 1)); S_path[:, 0] = S
    v_path = np.empty((B, T + 1)); v_path[:, 0] = v
    m = np.exp(p.mu_j + 0.5 * p.sigma_j ** 2) - 1.0
    for t in range(T):
        z_v = rng.standard_normal(B)
        z_perp = rng.standard_normal(B)
        z_s = p.rho * z_v + np.sqrt(1.0 - p.rho ** 2) * z_perp
        v_pos = np.maximum(v, 0.0)
        v = v + p.kappa * (p.theta - v_pos) * dt + p.xi * np.sqrt(v_pos * dt) * z_v
        v = np.maximum(v, 1e-6)
        jump = (rng.random(B) < lam_path).astype(float)
        j = rng.normal(p.mu_j, p.sigma_j, size=B) * jump
        S = S * np.exp((p.r - p.q - lam_path * m - 0.5 * v_pos) * dt
                       + np.sqrt(v_pos * dt) * z_s + j)
        S_path[:, t + 1] = S
        v_path[:, t + 1] = v
    return S_path, v_path, lam_path


# ---------------------------------------------------------------------------
# Black-Scholes utilities (numpy and torch)
# ---------------------------------------------------------------------------
def bs_price_delta_gamma_vega(S, K, tau, r, q, sigma):
    eps = 1e-8
    tau = np.maximum(tau, eps)
    sigma = np.maximum(sigma, 1e-4)
    sqt = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / sqt
    d2 = d1 - sqt
    price = S * np.exp(-q * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
    delta = np.exp(-q * tau) * norm.cdf(d1)
    gamma = np.exp(-q * tau) * norm.pdf(d1) / (S * sqt)
    vega = S * np.exp(-q * tau) * norm.pdf(d1) * np.sqrt(tau)
    return price, delta, gamma, vega


def bs_price_torch(S, K, tau, r, q, sigma):
    tau = torch.clamp(tau, min=1e-6)
    sigma = torch.clamp(sigma, min=1e-4)
    sqt = sigma * torch.sqrt(tau)
    d1 = (torch.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / sqt
    d2 = d1 - sqt
    return S * np.exp(-q * tau) * torch.distributions.Normal(0, 1).cdf(d1) \
        - K * np.exp(-r * tau) * torch.distributions.Normal(0, 1).cdf(d2)


def bs_greeks_torch(S, K, tau, r, q, sigma):
    tau = torch.clamp(tau, min=1e-6)
    sigma = torch.clamp(sigma, min=1e-4)
    sqt = sigma * torch.sqrt(tau)
    d1 = (torch.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / sqt
    delta = torch.exp(-q * tau) * torch.distributions.Normal(0, 1).cdf(d1)
    gamma = torch.exp(-q * tau) * torch.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) / (S * sqt)
    vega = S * torch.exp(-q * tau) * torch.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) * torch.sqrt(tau)
    return delta, gamma, vega


def build_state_torch(S, v, K, tau, r, q, prev_h, rv_hat, H, lam, use_stack=True, use_rp=True):
    sigma = torch.sqrt(torch.clamp(v, min=1e-6))
    delta, gamma, vega = bs_greeks_torch(S, K, tau, r, q, sigma)
    feats = [torch.log(S / K), tau, sigma, delta, gamma * S, vega / S, prev_h]
    if use_stack:
        feats.append(rv_hat)
    if use_rp:
        lam_arr = lam if isinstance(lam, torch.Tensor) else torch.full_like(S, lam)
        feats += [torch.full_like(S, H), lam_arr * 252.0, v - rv_hat]
    return torch.stack(feats, dim=1)


def build_state_numpy(S, v, K, tau, r, q, prev_h, rv_hat, H, lam, use_stack=True, use_rp=True):
    sigma = np.sqrt(np.maximum(v, 1e-6))
    price, delta, gamma, vega = bs_price_delta_gamma_vega(S, K, tau, r, q, sigma)
    feats = [np.log(S / K), tau, sigma, delta, gamma * S, vega / S, prev_h]
    if use_stack:
        feats.append(rv_hat)
    if use_rp:
        lam_arr = lam if np.ndim(lam) > 0 else np.full_like(S, lam)
        feats += [np.full_like(S, H), lam_arr * 252.0, v - rv_hat]
    return np.stack(feats, axis=1), price, delta, gamma, vega


def rollout_torch(policy, S, v, K, T, p: HestonJump, H=0.02, rv_std=0.8,
                  use_stack=True, use_rp=True, dt=1.0 / 252.0, lam_path=None):
    """Pathwise rollout for a differentiable policy. Returns total P&L per path."""
    B = S.shape[0]
    device = S.device
    prev_h = torch.zeros(B, device=device)
    total = torch.zeros(B, device=device)
    tau = torch.full((B,), T * dt, device=device)
    if lam_path is None:
        lam_path = torch.clamp(p.lam * torch.exp(0.5 * torch.randn(B, device=device)),
                               0.2 * p.lam, 3.0 * p.lam)
    elif not torch.is_tensor(lam_path):
        lam_path = torch.tensor(lam_path, dtype=torch.float32, device=device)
    rv_hat = torch.exp(torch.log(torch.clamp(v[:, 0], min=1e-6))
                       + rv_std * torch.randn(B, device=device))
    for t in range(T):
        tau_t = torch.full((B,), (T - t) * dt, device=device)
        state = build_state_torch(S[:, t], v[:, t], K, tau_t, p.r, p.q, prev_h,
                                  rv_hat, H, lam_path, use_stack, use_rp)
        h = policy(state)
        price_t = bs_price_torch(S[:, t], K, tau_t, p.r, p.q, torch.sqrt(torch.clamp(v[:, t], min=1e-6)))
        if t < T - 1:
            tau_n = torch.full((B,), (T - t - 1) * dt, device=device)
            price_n = bs_price_torch(S[:, t + 1], K, tau_n, p.r, p.q,
                                     torch.sqrt(torch.clamp(v[:, t + 1], min=1e-6)))
        else:
            price_n = torch.clamp(S[:, t + 1] - K, min=0.0)
        trade = torch.abs(h - prev_h)
        dpi = -(price_n - price_t) + h * (S[:, t + 1] - S[:, t]) \
            - p.cost * trade * S[:, t] - p.fixed_cost * (trade > 1e-4).float()
        total = total + dpi
        prev_h = h
    return total


def cvar_loss(pnl: torch.Tensor, alpha: float = 0.05) -> torch.Tensor:
    """CVaR of the loss (-pnl): average of the worst alpha fraction."""
    loss = -pnl
    k = max(1, int(alpha * len(loss)))
    return torch.topk(loss, k).values.mean()


def eval_numpy(policy_fn, S, v, K, T, p: HestonJump, H=0.02, rv_std=0.8,
               use_stack=True, use_rp=True, dt=1.0 / 252.0, lam_path=None):
    """Evaluate a numpy policy on pre-simulated paths; returns per-path P&L, turnover."""
    B = S.shape[0]
    prev_h = np.zeros(B)
    total = np.zeros(B)
    turnover = np.zeros(B)
    actions = []
    rng = np.random.default_rng(123)
    if lam_path is None:
        lam_path = np.full(B, p.lam)
    rv_hat = np.exp(np.log(np.maximum(v[:, 0], 1e-6))
                    + rv_std * rng.standard_normal(B))
    for t in range(T):
        tau_t = np.full(B, (T - t) * dt)
        state, price_t, _, _, _ = build_state_numpy(
            S[:, t], v[:, t], K, tau_t, p.r, p.q, prev_h, rv_hat, H, lam_path,
            use_stack, use_rp)
        with torch.no_grad():
            h = np.asarray(policy_fn(state)).reshape(-1)
        h = np.clip(h, 0.0, 1.5)
        if t < T - 1:
            price_n, _, _, _ = bs_price_delta_gamma_vega(
                S[:, t + 1], K, np.full(B, (T - t - 1) * dt), p.r, p.q,
                np.sqrt(np.maximum(v[:, t + 1], 1e-6)))[:4]
        else:
            price_n = np.maximum(S[:, t + 1] - K, 0.0)
        trade = np.abs(h - prev_h)
        dpi = -(price_n - price_t) + h * (S[:, t + 1] - S[:, t]) \
            - p.cost * trade * S[:, t] - p.fixed_cost * (trade > 1e-4)
        total += dpi
        turnover += np.abs(h - prev_h)
        prev_h = h
        actions.append(h)
    return total, turnover, np.stack(actions, axis=1)


def metrics(pnl: np.ndarray, turnover: np.ndarray):
    loss = -pnl
    q95 = np.quantile(loss, 0.95)
    q99 = np.quantile(loss, 0.99)
    cvar95 = loss[loss >= q95].mean()
    cvar99 = loss[loss >= q99].mean()
    return {
        "mean_pnl": float(pnl.mean()),
        "std_pnl": float(pnl.std()),
        "cvar95": float(cvar95),
        "cvar99": float(cvar99),
        "turnover": float(turnover.mean()),
        "rmse": float(np.sqrt(np.mean(pnl ** 2))),
    }
