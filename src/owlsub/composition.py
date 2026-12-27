"""R3 'CONCH composition' risk model: PANTHER one-step EM on 32 fixed k-means prototypes -> CLR(pi) + PCA16(mu) -> ridge-Cox linear risk.
Mirrors scripts/night_repcv_build.py (panther_embed) and scripts/night_repcv_heads.py (build/fit_pred) of the repeated-CV harness.
Everything is linear after the EM statistics, so the exact first-order effect of removing a tile on the risk is available in closed form
(attribution: responsibility x prototype coefficient on CLR(pi), plus the mu term)."""
import numpy as np
import torch

EPS_CLR = 1e-4


class Composition:
    def __init__(self, npz_path):
        d = np.load(npz_path)
        self.protos = d["protos"].astype(np.float32)               # (C,768)
        self.C, self.D = self.protos.shape
        self.m0, self.s0 = d["pi_mean"].astype(np.float64), d["pi_sd"].astype(np.float64)   # z-score of CLR(pi)
        self.mu_mean = d["mu_mean"].astype(np.float64)            # (C*D,)
        self.P = d["mu_proj"].astype(np.float64)                  # (C*D,16)  = V / sd_mu / sd_pc * w
        self.beta = d["beta"].astype(np.float64)                  # (C+16,)
        self.tau = float(d["tau"])
        self.t_pi = torch.tensor(self.beta[:self.C] / self.s0)    # CLR coefficient in raw units
        self.t_m0 = torch.tensor(self.m0)
        self.Wmu = torch.tensor(self.P @ self.beta[self.C:])      # (C*D,) risk gradient w.r.t. raw mu
        self.cmu = float(self.mu_mean @ self.P @ self.beta[self.C:])
        self.pm = torch.tensor(self.protos, dtype=torch.float64)

    # ---- E-step ----
    def responsibilities(self, x, chunk=8192):
        """x (N,768) float32 -> q (N,C) float32, identical to night_repcv_build.panther_embed's E-step."""
        m = self.protos; m2 = (m ** 2).sum(1)[None]
        out = np.empty((len(x), self.C), np.float32)
        for i in range(0, len(x), chunk):
            xb = np.asarray(x[i:i + chunk], np.float32)
            jll = -0.5 * ((xb ** 2).sum(1, keepdims=True) + m2 - 2 * xb @ m.T)
            jll -= jll.max(1, keepdims=True); q = np.exp(jll); out[i:i + chunk] = q / q.sum(1, keepdims=True)
        return out

    def stats(self, x, q):
        ws = q.sum(0, dtype=np.float64)
        num = q.T.astype(np.float64) @ np.asarray(x, np.float64) if len(x) < 20000 else sum(
            q[i:i + 8192].T.astype(np.float64) @ np.asarray(x[i:i + 8192], np.float64) for i in range(0, len(x), 8192))
        return ws, num

    # ---- risk as a function of the EM sufficient statistics ----
    def risk_from_stats(self, ws, num, n_full=None, n_used=None):
        """ws (C,), num (C,D) torch/numpy float64. prior strength tau is scaled by n_used/n_full as in the harness (=1 when all tiles are used)."""
        ws = torch.as_tensor(ws, dtype=torch.float64); num = torch.as_tensor(num, dtype=torch.float64)
        t = self.tau * (1.0 if n_full is None else n_used / n_full)
        wr = ws + t
        pi = wr / wr.sum(); mu = (num + t * self.pm) / wr[:, None]
        l = torch.log(pi + EPS_CLR); clr = l - l.mean()
        return (self.t_pi * (clr - self.t_m0)).sum() + (mu.reshape(-1) * self.Wmu).sum() - self.cmu

    def risk(self, x, n_full=None):
        q = self.responsibilities(x)
        ws, num = self.stats(x, q)
        return float(self.risk_from_stats(ws, num, n_full, len(x)))

    def attribution(self, x, n_full=None):
        """Per-tile first-order effect on the risk of keeping the tile vs dropping it (weight 1 -> 0):
        a_i = sum_c q_ic * ( dR/dws_c + x_i . dR/dnum_c ).  a_i > 0: the tile raises the risk (removing it lowers the risk by ~a_i).
        Splits as a_i = pi-term (responsibility x prototype CLR coefficient through pi) + mu-term. Returns (risk, a, a_pi, a_mu)."""
        q = self.responsibilities(x)
        ws, num = self.stats(x, q)
        ws_t = torch.tensor(ws, requires_grad=True); num_t = torch.tensor(num, requires_grad=True)
        r = self.risk_from_stats(ws_t, num_t, n_full, len(x))
        r.backward()
        g_ws = ws_t.grad.numpy(); g_num = num_t.grad.numpy()
        # pi-only and mu-only parts
        ws_p = torch.tensor(ws, requires_grad=True)
        t = self.tau * (1.0 if n_full is None else len(x) / n_full)
        wr = ws_p + t; pi = wr / wr.sum(); l = torch.log(pi + EPS_CLR)
        (self.t_pi * (l - l.mean())).sum().backward(); g_pi = ws_p.grad.numpy()
        q64 = q.astype(np.float64)
        a_pi = q64 @ g_pi
        a_mu = np.empty(len(x)); a_all = np.empty(len(x))
        for i in range(0, len(x), 8192):
            xb = np.asarray(x[i:i + 8192], np.float64); qb = q64[i:i + 8192]
            a_all[i:i + 8192] = (qb * (g_ws[None] + xb @ g_num.T)).sum(1)
        a_mu = a_all - a_pi
        return float(r), a_all, a_pi, a_mu
