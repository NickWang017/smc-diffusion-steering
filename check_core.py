"""
Safety check for smc_core.py, on the 2D toy where the right answer is known.

It trains the toy DDPM (from toy_smc_ddpm.py), then steers it four ways and
compares each with a brute-force answer made from 400,000 plain samples.

Expected: the three weighted methods match brute force. "push only" does not,
because it nudges particles without paying for the nudge in the weights.

Run:  python check_core.py      (about 3 minutes on CPU)
"""
import math

import torch

import toy_smc_ddpm as toy
from smc_core import Schedule, ess, steered_denoise

torch.manual_seed(0)
Y, OBS_STD, N, RUNS = 1.0, 0.3, 2000, 20

sched = Schedule(toy.T, 5e-4, 0.05)          # same schedule the toy was trained with
model = toy.NoiseNet()
toy.train(model)
model.eval()


def eps_model(x, t, extras):
    return model(x, torch.full((x.shape[0],), t))


def mid_score(clean, t, extras):
    slack = (1 - sched.abar[t]) * toy.RADIUS ** 2
    return toy.log_likelihood(clean[:, 0].clamp(-4, 4), Y, math.sqrt(OBS_STD ** 2 + slack))


def final_score(x, extras):
    return toy.log_likelihood(x[:, 0], Y, OBS_STD)


x_big = toy.ddpm_sample(model, 400_000)
brute = toy.blob_shares(x_big, final_score(x_big, None))

modes = {
    "weight at end":  dict(select=False, push=False, correct=True),
    "select":         dict(select=True, push=False, correct=True),
    "push + select":  dict(select=True, push=True, correct=True),
    "push only":      dict(select=False, push=True, correct=False),
}
print(f"\nShare near the two main blobs, average of {RUNS} runs (brute force: "
      f"{brute[1]:.3f} and {brute[7]:.3f})")
print("  method           blob A    blob B    biggest gap   final ESS")
for name, kw in modes.items():
    shares, ess_vals = [], []
    for _ in range(RUNS):
        x, logw, _, _, _ = steered_denoise(sched, eps_model, mid_score, final_score,
                                           torch.randn(N, 2), **kw)
        shares.append(toy.blob_shares(x, logw))
        ess_vals.append(ess(logw))
    mean = torch.stack(shares).mean(0)
    gap = (mean - brute).abs().max().item()
    print(f"  {name:14s}   {mean[1]:.3f}     {mean[7]:.3f}     {gap:.3f}         "
          f"{sum(ess_vals) / RUNS:6.0f}")
