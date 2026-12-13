"""
The shared core: one function that runs a group of particles through the
denoising steps of a DDPM, with optional steering.

Both experiments (Lorenz-63 and foil design) call `steered_denoise` below.
They differ only in three small functions they pass in:

    eps_model(x, t, extras)        the trained network's noise guess
    mid_score(clean_guess, t, extras)
                                   rough score while particles are still noisy
    final_score(x_clean, extras)   exact score once particles are clean

A "score" is the log of how well a particle fits the goal (higher = better).

Two ways to steer, which can be combined:

    select   copy good particles, drop poor ones (resampling)
    push     nudge every particle toward higher score at each step

Pushing changes what is being sampled. To stay honest, each push is paid for
with a correction to the particle's weight. With the correction, the final
weighted particles aim at exactly:   (what the DDPM generates) x (final score).
Without it ("push only"), they aim at something else.
"""
import math

import torch


class Schedule:
    """The noise schedule of a DDPM with T steps."""

    def __init__(self, T, beta_min=None, beta_max=None, betas=None, small_steps=False):
        self.T = T
        self.betas = torch.linspace(beta_min, beta_max, T) if betas is None else betas
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, dim=0)
        # How much fresh noise each reverse step adds. Two standard choices:
        # "beta" (default) or the smaller "posterior" value. The smaller one
        # gives cleaner samples when the data sit on a thin surface.
        if small_steps:
            abar_prev = torch.cat([torch.ones(1), self.abar[:-1]])
            self.step_var = self.betas * (1 - abar_prev) / (1 - self.abar)
            self.step_var[0] = self.step_var[1] * 1e-3      # the very last step adds no noise anyway
        else:
            self.step_var = self.betas.clone()

    @staticmethod
    def geometric(T, noise_min, noise_max, small_steps=False):
        """A schedule whose noise level grows by the same FACTOR at every step.

        It spends many steps at low noise. Use it when the thing being
        generated is narrow compared with the data scale (as in forecasting,
        where the next state is almost fixed by the current one): steering can
        only act while the noise is about as wide as the answer, and a linear
        schedule squeezed into 60 steps puts only about 4 steps in that range
        (this geometric one puts about 14 there).

        noise_min / noise_max are the noise-to-signal ratio (1 - abar) / abar
        at the first and last step.
        """
        ratio = torch.exp(torch.linspace(math.log(noise_min), math.log(noise_max), T))
        abar = 1.0 / (1.0 + ratio)
        betas = 1.0 - abar / torch.cat([torch.ones(1), abar[:-1]])
        return Schedule(T, betas=betas, small_steps=small_steps)

    def add_noise(self, x0, t, noise):
        """Jump straight to noise level t (used in training)."""
        return self.abar[t].sqrt()[:, None] * x0 + (1 - self.abar[t]).sqrt()[:, None] * noise


def ess(logw):
    """Effective sample size: N if all weights are equal, 1 if one has it all."""
    w = torch.softmax(logw, dim=0)
    return 1.0 / (w ** 2).sum().item()


def lineage_ess(logw, parent):
    """Like ESS, but copies of the same starting particle count as one."""
    w = torch.softmax(logw, dim=0)
    per_parent = torch.zeros(logw.shape[0]).index_add_(0, parent, w)
    return 1.0 / (per_parent ** 2).sum().item()


def systematic_resample(logw):
    """Pick N indices in proportion to weight (low-variance version)."""
    n = logw.shape[0]
    w = torch.softmax(logw, dim=0)
    positions = (torch.rand(1) + torch.arange(n)) / n
    return torch.searchsorted(torch.cumsum(w, 0), positions).clamp(max=n - 1)


def steered_denoise(sched, eps_model, mid_score, final_score, x, logw=None, extras=None,
                    select=True, push=False, correct=True, thresh=0.5, max_push=4.0,
                    t_start=None):
    """Run particles x (n, d) from noise to clean, with optional steering.

    select   resample whenever ESS < thresh * n
    push     add a nudge toward higher mid_score at every step
    correct  keep track of weights at all. False = "push only": particles are
             nudged but never weighted, so the result is NOT exact.
    extras   dict of per-particle tensors (first dimension n). They are
             reshuffled together with the particles when resampling.
    t_start  start from this noise level instead of the top (for warm starts).

    Returns: clean particles, log-weights, extras, parent index of each
    particle, and the number of resampling events.
    """
    n = x.shape[0]
    logw = torch.zeros(n) if logw is None else logw.clone()
    extras = {} if extras is None else dict(extras)
    parent = torch.arange(n)
    score = torch.zeros(n)
    n_resamples = 0
    need_score = correct or push
    top = sched.T - 1 if t_start is None else t_start

    for t in range(top, -1, -1):
        beta, abar_t, var = sched.betas[t], sched.abar[t], sched.step_var[t]

        # --- network guess, rough score, and (if pushing) which way is "better"
        if push:
            x = x.detach().requires_grad_(True)
            eps = eps_model(x, t, extras)
            clean = (x - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()
            new_score = mid_score(clean, t, extras)
            if new_score.requires_grad:
                grad = torch.autograd.grad(new_score.sum(), x)[0]
            else:                                   # score does not depend on x: nothing to push toward
                grad = torch.zeros_like(x)
            x, eps, new_score = x.detach(), eps.detach(), new_score.detach()
        else:
            with torch.no_grad():
                eps = eps_model(x, t, extras)
                if need_score:
                    clean = (x - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()
                    new_score = mid_score(clean, t, extras)

        # --- weights follow the change in score
        if correct:
            logw = logw + new_score - score
            score = new_score

            # --- select: copy good particles, drop poor ones
            if select and t > 0 and ess(logw) < thresh * n:
                idx = systematic_resample(logw)
                x, eps, score, parent = x[idx], eps[idx], score[idx], parent[idx]
                if push:
                    grad = grad[idx]
                extras = {k: v[idx] for k, v in extras.items()}
                logw = torch.zeros(n)
                n_resamples += 1

        # --- one denoising step (the last one adds no noise)
        mean = (x - beta / (1 - abar_t).sqrt() * eps) / sched.alphas[t].sqrt()
        if t == 0:
            x = mean
            break
        z = torch.randn_like(x)
        if push:
            shift = var * grad
            # Safety: never push further than a few "noise widths" in one step.
            size = shift.norm(dim=1, keepdim=True)
            limit = max_push * var.sqrt()
            shift = shift * torch.clamp(limit / (size + 1e-12), max=1.0)
            x = mean + shift + var.sqrt() * z
            if correct:
                # Price of the push: how much less likely the plain DDPM was
                # to make this same move.
                logw = logw - (shift ** 2).sum(1) / (2 * var) - (shift * z).sum(1) / var.sqrt()
        else:
            x = mean + var.sqrt() * z

    if correct:
        with torch.no_grad():
            logw = logw + final_score(x, extras) - score
    return x.detach(), logw, extras, parent, n_resamples
