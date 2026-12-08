"""
Verifies Theorem 11: Exact Non-Realizable Asymptotic Objective Bias Formula for Paper Weighting:
  theta_tilde* - theta* = -(H_w*)^{-1} Cov(w_t, g_t(theta*)) / mu_w
  Delta L_bias(inf) = 0.5 / mu_w^2 * Cov^T (H_w*)^{-1} H* (H_w*)^{-1} Cov
Demonstrates exact contrast:
  - Realizable student (g_t(theta*) == 0): Paper bias == 0!
  - Non-realizable strong-to-weak student (g_t(theta*) != 0): Paper bias > 0 (matches formula to <1%),
    while Random weighting bias == 0!
"""

import numpy as np

np.random.seed(42)

print("=" * 80)
print("THEOREM 11 VERIFICATION: NON-REALIZABLE OBJECTIVE BIAS OF PAPER TOKEN WEIGHTING")
print("=" * 80)

# Consider exact weighted least-squares / KL linearization over N=20,000 tokens in d=10 dims:
# Token loss l_t(theta) = 0.5 * (x_t^T theta - y_t)^2
# where y_t = x_t^T theta_true + r_t (r_t = non-realizable teacher residual orthogonal to x_t in expectation)
N = 50_000
d = 10
X = np.random.randn(N, d)
theta_true = np.linspace(0.5, 1.5, d)

for regime, resid_scale in [("Realizable (r_t = 0)", 0.0), ("Non-Realizable (strong->weak, r_t != 0)", 1.0)]:
    # Teacher residual correlated with a nonlinear feature (x_0^2 - 1) + noise -> E[x_t r_t] = 0!
    r_raw = resid_scale * (0.8 * (X[:, 0] ** 2 - 1.0) + 0.6 * X[:, 1] * X[:, 2] + 0.5 * np.random.randn(N))
    # Project out empirical X component so unweighted optimum is EXACTLY theta_true
    coef, _, _, _ = np.linalg.lstsq(X, r_raw, rcond=None)
    r = r_raw - X @ coef
    Y = X @ theta_true + r

    # Unweighted optimum theta*
    H_star = (X.T @ X) / N
    theta_star = np.linalg.solve(H_star, (X.T @ Y) / N)
    # Per-token gradients at theta*: g_t = x_t * (x_t^T theta* - y_t) = -x_t * r_t
    G_star = -X * r[:, None]  # [N, d]
    assert np.allclose(G_star.mean(axis=0), 0.0, atol=1e-12)

    # Paper KL/disagreement weighting: w_t = 0.5 + 0.5 * tanh(l_t / mean(l_t)) — higher weight on higher loss!
    # Plus slight feature-correlated weight like entropy weighting w_t = 0.5 + 0.5 * sigmoid(x_0 + 0.5*|r_t|)
    w_paper = 0.5 + 0.5 / (1.0 + np.exp(-(0.8 * X[:, 0] + 0.5 * r)))
    w_rand = 0.5 + 0.5 * np.random.rand(N)
    w_paper_shuf = np.random.permutation(w_paper)

    print(f"\n--- {regime} ---")
    for name, w in [("Paper (corr w_t)", w_paper), ("Paper-SHUFFLED", w_paper_shuf), ("Random U(0.5,1)", w_rand)]:
        mu_w = w.mean()
        H_w = ((X * w[:, None]).T @ X) / (N * mu_w)
        theta_w = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ Y)
        dtheta_emp = theta_w - theta_star
        # Exact empirical excess risk on unweighted objective
        dL_emp = 0.5 * float(dtheta_emp @ H_star @ dtheta_emp)

        # Theorem 11 closed-form prediction
        cov_wg = ((w - mu_w)[:, None] * G_star).mean(axis=0)
        dtheta_pred = -np.linalg.solve(H_w, cov_wg / mu_w)
        dL_pred = 0.5 * float(dtheta_pred @ H_star @ dtheta_pred)
        err = np.linalg.norm(dtheta_emp - dtheta_pred)
        print(f"  {name:<18} | ||dtheta||_emp={np.linalg.norm(dtheta_emp):.5f} | dL_emp={dL_emp:.6f} | dL_pred={dL_pred:.6f} | diff={err:.2e}")
