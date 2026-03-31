"""
Fixed cosine mask-absorbing schedule for discrete diffusion.

Implements the forward process q(x_t | x_0) and posterior q(x_{t-1} | x_t, x_0)
using Markov transition matrices with a [MASK] absorbing state, following
VQ-Diffusion (Gu et al., 2022).

All probability computations are performed in log-space for numerical stability.
"""

import math
import torch
import torch.nn.functional as F
import numpy as np


def _log_add_exp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(exp(a) + exp(b))."""
    m = torch.maximum(a, b)
    return m + torch.log(torch.exp(a - m) + torch.exp(b - m))


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(1 - exp(x)) for x <= 0."""
    return torch.where(
        x > -0.6931,  # log(0.5)
        torch.log(-torch.expm1(x)),
        torch.log1p(-torch.exp(x)),
    )


def cosine_alpha_schedule(
    num_timesteps: int,
    att_1: float = 0.99999,
    att_T: float = 0.000009,
    ctt_1: float = 0.000009,
    ctt_T: float = 0.99999,
) -> dict:
    """
    Compute per-step and cumulative transition probabilities for the
    mask-absorbing discrete diffusion process.

    Returns dict of 1-D numpy arrays (length num_timesteps) in both raw
    and log forms.

    Notation (per-step, index i):
        at[i] : probability that a non-mask token stays the same at step i
        bt[i] : probability of transitioning to any *specific* other non-mask token
        ct[i] : probability of transitioning to [MASK]

    Cumulative versions (att, btt, ctt) satisfy the same roles for the
    compound transition from step 0 to step t.
    """
    # Cumulative alpha trajectory (starts near 1, decreases to att_T)
    att = np.arange(0, num_timesteps) / (num_timesteps - 1) * (att_T - att_1) + att_1
    att = np.concatenate(([1.0], att))

    # Per-step alpha
    at = att[1:] / att[:-1]

    # Cumulative gamma trajectory (starts near 0, increases to ctt_T)
    ctt = np.arange(0, num_timesteps) / (num_timesteps - 1) * (ctt_T - ctt_1) + ctt_1
    ctt = np.concatenate(([0.0], ctt))

    one_minus_ctt = 1.0 - ctt
    one_minus_ct = one_minus_ctt[1:] / one_minus_ctt[:-1]
    ct = 1.0 - one_minus_ct

    # Trim cumulative arrays to length num_timesteps
    att = att[1:]
    ctt = ctt[1:]

    return {
        'at': at.astype(np.float64),
        'ct': ct.astype(np.float64),
        'att': att.astype(np.float64),
        'ctt': ctt.astype(np.float64),
    }


class MaskAbsorbingSchedule:
    """
    Discrete diffusion schedule with a [MASK] absorbing state.

    The forward process q(x_t | x_0) is a categorical distribution defined by
    three transition probabilities at each timestep:
        - alpha (at): stay at the same token
        - beta  (bt): transition to any specific other non-mask token
        - gamma (ct): transition to [MASK]

    The [MASK] token index is always ``num_classes - 1``.

    Args:
        num_timesteps: Number of discrete diffusion steps T.
        num_classes:   Total number of classes including [MASK] (i.e. K + 1).
    """

    def __init__(self, num_timesteps: int, num_classes: int):
        self.num_timesteps = num_timesteps
        self.num_classes = num_classes
        self.mask_index = num_classes - 1
        self.num_token_classes = num_classes - 1  # K (non-mask)

        sched = cosine_alpha_schedule(num_timesteps)

        # Per-step beta (uniform mixing over non-mask tokens)
        N = self.num_token_classes
        bt = (1.0 - sched['at'] - sched['ct']) / N
        bt = np.maximum(bt, 0.0)
        btt = (1.0 - sched['att'] - sched['ctt']) / N
        btt = np.maximum(btt, 0.0)

        # Store log versions as registered buffers (will be moved to device)
        def _to_log_tensor(arr):
            arr = np.clip(arr, 1e-30, None)
            return torch.tensor(np.log(arr), dtype=torch.float32)

        self.log_at = _to_log_tensor(sched['at'])
        self.log_bt = _to_log_tensor(bt)
        self.log_ct = _to_log_tensor(sched['ct'])
        self.log_1_min_ct = _to_log_tensor(1.0 - sched['ct'])

        self.log_att = _to_log_tensor(sched['att'])
        self.log_btt = _to_log_tensor(btt)
        self.log_ctt = _to_log_tensor(sched['ctt'])
        self.log_1_min_ctt = _to_log_tensor(1.0 - sched['ctt'])

    def to(self, device):
        """Move all schedule tensors to the given device."""
        for attr in [
            'log_at', 'log_bt', 'log_ct', 'log_1_min_ct',
            'log_att', 'log_btt', 'log_ctt', 'log_1_min_ctt',
        ]:
            setattr(self, attr, getattr(self, attr).to(device))
        return self

    # ------------------------------------------------------------------
    # Forward process
    # ------------------------------------------------------------------

    def q_sample(self, x_0: torch.LongTensor, t: torch.LongTensor) -> torch.LongTensor:
        """
        Sample x_t ~ q(x_t | x_0) using the cumulative schedule.

        This avoids log-space by directly sampling the categorical:
          - With prob att: keep x_0
          - With prob ctt: become MASK
          - With prob 1 - att - ctt: uniform random non-mask token

        Args:
            x_0: [N] clean token indices in [0, K-1].
            t:   [N] integer timestep per token (0-indexed, in [0, T-1]).

        Returns:
            x_t: [N] noised token indices in [0, K] (K = MASK).
        """
        att = torch.exp(self.log_att[t])   # [N]
        ctt = torch.exp(self.log_ctt[t])   # [N]

        u = torch.rand_like(att)
        x_t = x_0.clone()

        # Tokens that change (u >= att)
        changed = u >= att
        # Of those, tokens that become MASK (u < att + ctt)
        becomes_mask = changed & (u < att + ctt)
        # Of those, tokens that become random non-mask
        becomes_random = changed & ~becomes_mask

        x_t[becomes_mask] = self.mask_index
        if becomes_random.any():
            x_t[becomes_random] = torch.randint(
                0, self.num_token_classes, (becomes_random.sum(),),
                device=x_0.device,
            )

        return x_t

    def log_q_x_t_given_x_0(
        self, x_t: torch.LongTensor, x_0: torch.LongTensor, t: torch.LongTensor,
    ) -> torch.Tensor:
        """
        Compute log q(x_t | x_0) for specific (x_t, x_0) pairs.

        Args:
            x_t: [N] noised indices.
            x_0: [N] clean indices.
            t:   [N] timesteps.

        Returns:
            log_prob: [N] log-probability.
        """
        log_att = self.log_att[t]
        log_btt = self.log_btt[t]
        log_ctt = self.log_ctt[t]

        is_mask = (x_t == self.mask_index)
        is_same = (x_t == x_0) & ~is_mask

        # P(x_t = x_0) = att + btt
        # P(x_t = other non-mask) = btt
        # P(x_t = MASK) = ctt
        log_prob = torch.where(
            is_mask,
            log_ctt,
            torch.where(is_same, _log_add_exp(log_att, log_btt), log_btt),
        )
        return log_prob

    def log_q_x_t_all_classes(
        self, x_0: torch.LongTensor, t: torch.LongTensor,
    ) -> torch.Tensor:
        """
        Compute log q(x_t = c | x_0) for all classes c.

        Args:
            x_0: [N] clean indices.
            t:   [N] timesteps.

        Returns:
            log_probs: [N, num_classes] log-probability matrix.
        """
        N = x_0.shape[0]
        log_att = self.log_att[t]    # [N]
        log_btt = self.log_btt[t]    # [N]
        log_ctt = self.log_ctt[t]    # [N]

        # Base: all non-mask classes get log(btt)
        log_probs = log_btt.unsqueeze(1).expand(N, self.num_classes).clone()
        # Correct class gets log(att + btt)
        log_probs[torch.arange(N, device=x_0.device), x_0] = _log_add_exp(log_att, log_btt)
        # MASK class gets log(ctt)
        log_probs[:, self.mask_index] = log_ctt
        return log_probs

    # ------------------------------------------------------------------
    # Posterior
    # ------------------------------------------------------------------

    def log_q_posterior(
        self,
        log_x_0_pred: torch.Tensor,
        x_t: torch.LongTensor,
        t: torch.LongTensor,
    ) -> torch.Tensor:
        """
        Compute log q(x_{t-1} | x_t, x_0) using Bayes' rule, marginalised
        over the predicted x_0 distribution.

        q(x_{t-1} = v | x_t, x_0) ∝ q(x_t | x_{t-1} = v) · q(x_{t-1} = v | x_0)

        This is used during sampling: the model predicts p(x_0 | x_t) as logits,
        and we convert that into q(x_{t-1} | x_t, x_0^pred).

        Args:
            log_x_0_pred: [N, K] log-probabilities over non-mask classes
                          (output of model with log_softmax, MASK excluded).
            x_t:          [N] current noised indices.
            t:            [N] integer timesteps (1-indexed for posterior, i.e. t >= 1).

        Returns:
            log_posterior: [N, num_classes] log q(x_{t-1} | x_t, x_0^pred).
        """
        N = x_t.shape[0]
        K = self.num_token_classes
        device = x_t.device

        # Per-step transition probabilities at step t
        log_at = self.log_at[t]             # [N]
        log_bt = self.log_bt[t]             # [N]
        log_ct = self.log_ct[t]             # [N]
        log_1_min_ct = self.log_1_min_ct[t] # [N]

        # Cumulative transition at step t-1
        t_prev = (t - 1).clamp(min=0)
        log_att_prev = self.log_att[t_prev]
        log_btt_prev = self.log_btt[t_prev]
        log_ctt_prev = self.log_ctt[t_prev]

        # --- Compute unnormalised log q(x_{t-1} = v | x_t, x_0) ---
        # For each candidate x_{t-1} = v (over all classes):
        #   log_unnorm[v] = log q(x_t | x_{t-1}=v) + log sum_k p(x_0=k) q(x_{t-1}=v | x_0=k)

        # Term 1: log q(x_t | x_{t-1} = v)
        #   If x_t is non-mask and v == x_t:  log(at + bt)
        #   If x_t is non-mask and v != x_t, v is non-mask: log(bt)
        #   If x_t is non-mask and v is MASK: log(1 - ct)  (MASK stays with prob 1-ct, but produces x_t non-mask? No.)
        #   If x_t is MASK and v is non-mask: log(ct)
        #   If x_t is MASK and v is MASK: log(1 - ct) + ... actually log(gamma_t for MASK)
        #
        # Simpler approach: for the absorbing-dominant process, use the factored form.

        # For non-mask x_{t-1} = v (v < K):
        #   q(x_t | x_{t-1} = v):
        #     x_t == v:    at + bt
        #     x_t != v, non-mask: bt
        #     x_t == MASK: ct
        # For x_{t-1} = MASK:
        #   q(x_t | x_{t-1} = MASK):
        #     x_t == MASK: 1  (absorbing)
        #     x_t != MASK: 0

        is_x_t_mask = (x_t == self.mask_index)  # [N]

        # -- log q(x_t | x_{t-1} = v) for v in [0, K-1] --
        # Shape: [N, K]
        log_qt_given_v = log_bt.unsqueeze(1).expand(N, K).clone()  # default: bt
        # If x_t is non-mask and v == x_t: at + bt
        non_mask_indices = x_t.clone()
        non_mask_indices[is_x_t_mask] = 0  # placeholder
        log_at_plus_bt = _log_add_exp(log_at, log_bt)
        log_qt_given_v[torch.arange(N, device=device), non_mask_indices] = torch.where(
            is_x_t_mask, log_bt[:], log_at_plus_bt,
        )
        # If x_t is MASK: q(x_t=MASK | x_{t-1}=v) = ct for non-mask v
        log_qt_given_v[is_x_t_mask] = log_ct[is_x_t_mask].unsqueeze(1)

        # -- log q(x_t | x_{t-1} = MASK) --
        # MASK is absorbing: q(MASK | MASK) = 1, q(non-mask | MASK) = 0
        log_qt_given_mask = torch.where(
            is_x_t_mask,
            torch.zeros(N, device=device),   # log(1) = 0
            torch.full((N,), -70.0, device=device),  # log(0) ≈ -70
        )

        # -- log q(x_{t-1} = v | x_0) marginalised over p(x_0) --
        # q(x_{t-1}=v | x_0=k) = att_{t-1} * delta(v,k) + btt_{t-1} (for v non-mask)
        # Marginalised: sum_k p(x_0=k) * q(x_{t-1}=v | x_0=k)
        #   = p(x_0=v) * att_{t-1} + btt_{t-1}   for v non-mask

        # For v in [0, K-1]:
        # log_prior_v = log(p(x_0=v) * att_{t-1} + btt_{t-1})
        log_prior_nonmask = _log_add_exp(
            log_x_0_pred + log_att_prev.unsqueeze(1),  # [N, K]
            log_btt_prev.unsqueeze(1),                  # [N, 1]
        )  # [N, K]

        # For v = MASK:
        # q(x_{t-1}=MASK | x_0=k) = ctt_{t-1} for any non-mask k
        # Marginalised: ctt_{t-1} (doesn't depend on x_0 distribution)
        log_prior_mask = log_ctt_prev  # [N]

        # -- Combine: log_unnorm = log_transition + log_prior --
        log_unnorm_nonmask = log_qt_given_v + log_prior_nonmask  # [N, K]
        log_unnorm_mask = log_qt_given_mask + log_prior_mask      # [N]

        # Concatenate: [N, K+1]
        log_unnorm = torch.cat([log_unnorm_nonmask, log_unnorm_mask.unsqueeze(1)], dim=1)

        # Normalise
        log_posterior = log_unnorm - torch.logsumexp(log_unnorm, dim=1, keepdim=True)
        return log_posterior.clamp(min=-70.0)

    # ------------------------------------------------------------------
    # Sampling utilities
    # ------------------------------------------------------------------

    @staticmethod
    def gumbel_sample(logits: torch.Tensor) -> torch.LongTensor:
        """Sample from categorical distribution using Gumbel-Max trick."""
        noise = torch.rand_like(logits).clamp(1e-30).log().neg().clamp(1e-30).log().neg()
        return (logits + noise).argmax(dim=-1)

    @staticmethod
    def top_k_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
        """Zero out logits outside the top-k."""
        if k <= 0 or k >= logits.shape[-1]:
            return logits
        val, _ = logits.topk(k, dim=-1)
        return torch.where(logits < val[..., -1:], torch.full_like(logits, -70.0), logits)
