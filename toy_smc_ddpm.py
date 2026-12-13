"""
Toy problem: steer a small 2D diffusion model with Sequential Monte Carlo (SMC).

Part 1  Train a DDPM on 2D data (8 blobs on a ring).
Part 2  Steer it with SMC so samples agree with one noisy "sensor reading".
Part 3  Check the result against the exact answer (known for this toy).

Run:  python toy_smc_ddpm.py
Takes a couple of minutes on a laptop CPU. Writes toy_smc_ddpm.png next to this file.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

# ----------------------------------------------------------------------------
# The toy data: 8 Gaussian blobs evenly spaced on a ring of radius 2
# ----------------------------------------------------------------------------
K = 8                # number of blobs
RADIUS = 2.0
BLOB_STD = 0.2
angles = torch.arange(K) * (2 * math.pi / K)
CENTERS = RADIUS * torch.stack([angles.cos(), angles.sin()], dim=1)   # (K, 2)


def sample_data(n):
    """Draw n points from the ring of blobs."""
    k = torch.randint(0, K, (n,))
    return CENTERS[k] + BLOB_STD * torch.randn(n, 2)


# ----------------------------------------------------------------------------
# Part 1: the DDPM
# ----------------------------------------------------------------------------
T = 200                                    # number of noising / denoising steps
betas = torch.linspace(5e-4, 0.05, T)      # how much noise each step adds
alphas = 1.0 - betas
abar = torch.cumprod(alphas, dim=0)        # "alpha bar": signal left after t steps
# Forward (noising) process in one shot:
#     x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * noise
# At t = T almost no signal is left, so x_T is basically pure noise.


class NoiseNet(nn.Module):
    """Small MLP. Input: a noisy point and its step t. Output: a guess of the noise."""

    def __init__(self, hidden=128, t_dim=32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(2 + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x, t):
        # Turn the step number t into a vector of sines and cosines, so the
        # network can easily tell different noise levels apart.
        half = self.t_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half) / half)
        ang = t.float()[:, None] * freqs[None, :]
        t_emb = torch.cat([ang.sin(), ang.cos()], dim=1)
        return self.net(torch.cat([x, t_emb], dim=1))


def train(model, steps=6000, batch=512, lr=1e-3):
    """This is plain supervised learning: input = noisy point, label = the noise."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        x0 = sample_data(batch)
        t = torch.randint(0, T, (batch,))
        noise = torch.randn_like(x0)
        xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * noise
        loss = ((model(xt, t) - noise) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (i + 1) % 2000 == 0:
            print(f"  training step {i + 1:5d}   loss {loss.item():.4f}")


@torch.no_grad()
def denoise_step(model, x, t):
    """One reverse step: from noise level t to the slightly cleaner level t-1.

    Returns the new points and the network's noise guess (reused by SMC).
    """
    tt = torch.full((x.shape[0],), t)
    eps = model(x, tt)
    mean = (x - betas[t] / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
    if t > 0:
        mean = mean + betas[t].sqrt() * torch.randn_like(x)   # fresh randomness
    return mean


@torch.no_grad()
def ddpm_sample(model, n):
    """Plain DDPM sampling: no steering at all."""
    x = torch.randn(n, 2)
    for t in reversed(range(T)):
        x = denoise_step(model, x, t)
    return x


# ----------------------------------------------------------------------------
# Part 2: SMC steering
# ----------------------------------------------------------------------------
# The "sensor" sees only the first coordinate of the point, with noise:
#     y = x[0] + Normal(0, obs_std^2)
# Goal: samples that look like the data AND agree with the reading y.

def log_likelihood(x_first, y, std):
    """log of Normal(y ; mean = x_first, std).  Higher = better agreement."""
    return -0.5 * ((y - x_first) / std) ** 2 - math.log(std) - 0.5 * math.log(2 * math.pi)


@torch.no_grad()
def log_score(model, x, t, y, obs_std):
    """How promising is each particle, judged while it is still noisy?

    We cannot compare a noisy particle with the reading directly. So we ask the
    network for its best guess of the clean point this particle is heading to
    ("x0_hat"), and compare that guess with y.

    The guess is rough when the particle is very noisy, so we widen the
    tolerance by `slack`. Early steps then judge gently, late steps strictly.
    """
    tt = torch.full((x.shape[0],), t)
    eps = model(x, tt)
    x0_hat = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()
    x0_hat = x0_hat.clamp(-4, 4)
    slack = (1 - abar[t]) * RADIUS ** 2
    return log_likelihood(x0_hat[:, 0], y, math.sqrt(obs_std ** 2 + slack))


def ess(logw):
    """Effective sample size: how many particles are really pulling their weight.
    Equals N when all weights are equal, and 1 when one particle has everything."""
    w = torch.softmax(logw, dim=0)
    return 1.0 / (w ** 2).sum().item()


def systematic_resample(logw):
    """Pick N particle indices in proportion to weight (low-variance version)."""
    n = logw.shape[0]
    w = torch.softmax(logw, dim=0)
    positions = (torch.rand(1) + torch.arange(n)) / n
    return torch.searchsorted(torch.cumsum(w, 0), positions).clamp(max=n - 1)


@torch.no_grad()
def smc_sample(model, n, y, obs_std, resample_threshold=0.5):
    """SMC-steered sampling.

    Every particle carries a log-weight. After each denoising step the weight
    is multiplied by (new score / old score). These ratios chain together, so
    by the end the total weight equals the TRUE likelihood of the clean point.
    The rough mid-way scores only affect how efficient the run is, not what it
    is aiming at.

    Returns clean particles, their final log-weights, and the ESS history.
    """
    x = torch.randn(n, 2)
    score = log_score(model, x, T - 1, y, obs_std)
    logw = score.clone()
    ess_history = []

    for t in reversed(range(T)):
        # 1. If too few particles carry the weight, copy good ones, drop poor ones.
        ess_history.append(ess(logw))
        if ess_history[-1] < resample_threshold * n:
            idx = systematic_resample(logw)
            x, score = x[idx], score[idx]
            logw = torch.zeros(n)            # survivors start equal again

        # 2. One ordinary denoising step for every particle.
        x = denoise_step(model, x, t)

        # 3. Re-score. At the very last step the particles are clean, so we use
        #    the exact likelihood instead of a guess.
        if t > 0:
            new_score = log_score(model, x, t - 1, y, obs_std)
        else:
            new_score = log_likelihood(x[:, 0], y, obs_std)
        logw = logw + new_score - score
        score = new_score

    ess_history.append(ess(logw))
    return x, logw, ess_history


# ----------------------------------------------------------------------------
# Part 3: the exact answer, and comparison helpers
# ----------------------------------------------------------------------------
def exact_posterior(y, obs_std, n):
    """For blobs + a linear noisy reading, the right answer has a formula.

    Returns: the correct share of each blob, and n exact samples.
    """
    s2, o2 = BLOB_STD ** 2, obs_std ** 2
    log_share = -0.5 * (y - CENTERS[:, 0]) ** 2 / (s2 + o2)
    share = torch.softmax(log_share, dim=0)
    k = torch.multinomial(share, n, replacement=True)
    gain = s2 / (s2 + o2)
    mean_first = CENTERS[k, 0] + gain * (y - CENTERS[k, 0])
    std_first = math.sqrt(s2 * o2 / (s2 + o2))
    x_first = mean_first + std_first * torch.randn(n)
    x_second = CENTERS[k, 1] + BLOB_STD * torch.randn(n)
    return share, torch.stack([x_first, x_second], dim=1)


def blob_shares(x, logw=None):
    """Weighted fraction of particles sitting nearest to each blob."""
    w = torch.full((x.shape[0],), 1.0 / x.shape[0]) if logw is None else torch.softmax(logw, 0)
    nearest = torch.cdist(x, CENTERS).argmin(dim=1)
    return torch.zeros(K).index_add_(0, nearest, w)


def main():
    here = os.path.dirname(os.path.abspath(__file__))

    print("Part 1: training the DDPM")
    model = NoiseNet()
    train(model)
    model.eval()
    plain = ddpm_sample(model, 4000)

    print("\nPart 2: SMC steering")
    Y, OBS_STD, N = 1.0, 0.3, 2000
    x_smc, logw_smc, ess_hist = smc_sample(model, N, Y, OBS_STD)

    # Simplest alternative: sample normally, weight only at the very end.
    x_end = ddpm_sample(model, N)
    logw_end = log_likelihood(x_end[:, 0], Y, OBS_STD)

    print("\nPart 3: checking")
    true_share, x_exact = exact_posterior(Y, OBS_STD, 4000)
    # Same target SMC aims at, computed the slow brute-force way with a huge
    # number of plain samples. This separates "DDPM is imperfect" from
    # "SMC is wrong".
    x_big = ddpm_sample(model, 200_000)
    brute_share = blob_shares(x_big, log_likelihood(x_big[:, 0], Y, OBS_STD))
    smc_share = blob_shares(x_smc, logw_smc)

    print(f"\nReading y = {Y}, sensor noise = {OBS_STD}, particles = {N}")
    print("Share of samples near each blob:")
    print("  blob centre        exact    brute force    SMC")
    for k in range(K):
        if true_share[k] > 1e-3 or smc_share[k] > 1e-3:
            c = CENTERS[k]
            print(f"  ({c[0]:5.2f}, {c[1]:5.2f})    {true_share[k]:.3f}      "
                  f"{brute_share[k]:.3f}       {smc_share[k]:.3f}")
    print(f"\nESS at the end, SMC:               {ess(logw_smc):7.0f} of {N}")
    print(f"ESS at the end, weight-only-at-end: {ess(logw_end):7.0f} of {N}")

    # How does it cope as the reading gets more precise (a stricter target)?
    print("\nStricter and stricter sensor:")
    print("  sensor noise   SMC final ESS   lowest ESS on the way   weight-at-end ESS")
    sweep = []
    for std in [1.0, 0.3, 0.1, 0.03, 0.01]:
        _, lw, hist = smc_sample(model, N, Y, std)
        xe = ddpm_sample(model, N)
        e_end = ess(log_likelihood(xe[:, 0], Y, std))
        sweep.append((std, ess(lw), min(hist), e_end))
        print(f"  {std:10.2f}   {ess(lw):13.0f}   {min(hist):21.0f}   {e_end:17.0f}")

    # ------------------------------------------------------------------ figure
    BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#b4b2a9", "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#d3d1c7",
                         "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK,
                         "axes.titlesize": 11})
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2), facecolor="#fcfcfb")
    for a in ax:
        a.set_facecolor("#fcfcfb")
        a.spines[["top", "right"]].set_visible(False)

    idx = systematic_resample(logw_smc)     # equal-weight copies, for plotting
    panels = [
        (plain, GREY, "Plain DDPM: no steering"),
        (x_exact, GREY, "Exact answer"),
        (x_smc[idx], BLUE, "SMC-steered DDPM"),
    ]
    for a, (pts, col, title) in zip(ax[:3], panels):
        a.scatter(pts[:, 0], pts[:, 1], s=4, color=col, alpha=0.45, linewidths=0)
        a.axvline(Y, color=ORANGE, lw=1.5, ls="--")
        a.set_title(title, loc="left")
        a.set_xlim(-3, 3); a.set_ylim(-3, 3); a.set_aspect("equal")
        a.set_xlabel("first coordinate (the sensor sees this)")
    ax[0].set_ylabel("second coordinate")
    ax[0].text(Y + 0.08, 2.72, "reading y", color=MUTED, fontsize=9, va="top")

    steps = np.arange(len(ess_hist))
    ax[3].plot(steps, ess_hist, color=BLUE, lw=2)
    ax[3].axhline(0.5 * N, color=MUTED, lw=1, ls=":")
    ax[3].text(2, 0.5 * N + 0.02 * N, "resample below this line", color=MUTED, fontsize=9)
    ax[3].set_title("Effective sample size during the SMC run", loc="left")
    ax[3].set_xlabel("denoising steps done (0 = pure noise, 200 = clean)")
    ax[3].set_ylabel("ESS (out of 2000 particles)")
    ax[3].set_ylim(0, N * 1.05)
    ax[3].grid(axis="y", color="#e8e6df", lw=0.6)

    fig.tight_layout()
    out = os.path.join(here, "toy_smc_ddpm.png")
    fig.savefig(out, dpi=140)
    print(f"\nSaved figure to {out}")


if __name__ == "__main__":
    main()
