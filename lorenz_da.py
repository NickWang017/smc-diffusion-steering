"""
Experiment A: data assimilation on Lorenz-63 with a DDPM forecaster.

The story
  * A "true" system evolves in time (Lorenz-63: 3 numbers, chaotic).
  * A DDPM has learned to forecast it: given the state now, sample the next state.
  * A sensor gives noisy, partial readings as time goes on.
  * A filter combines forecast + reading to track the true state.

Filters compared (all use smc_core.py except the first):
  true-model      real equations, then weight by the reading       (reference)
  weight-at-end   DDPM forecast, then weight by the reading        (simplest)
  select          DDPM forecast, resampling inside the denoising
  push-only       DDPM forecast nudged toward the reading, no weights
  push+select     nudged AND weighted with the correction          (SURGE-style)

There is also an "ideal" answer: the true-model filter with 20,000 particles.

Usage
  python lorenz_da.py                 run every sweep, then draw the figure (about 1 hour on 2 CPU cores for the base 4 repeats)
  python lorenz_da.py run noise       run one sweep: noise | sees | every | particles | ablation
  python lorenz_da.py run noise --seeds 4 8     add repeats 4..7 to a sweep (merged automatically)
  python lorenz_da.py timing          time every filter (run it alone, nothing else on the CPU)
  python lorenz_da.py figure          redraw the figure and tables from saved results

The trained forecaster is saved in lorenz_ddpm.pt (trained on first use, about 4 minutes).
Tip: on a 2-core machine, run two sweeps at the same time in two terminals.
Results are saved in lorenz_results_<sweep>.json.
"""
import glob
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

from smc_core import Schedule, ess, lineage_ess, steered_denoise, systematic_resample

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(1)          # lets two sweeps run side by side on a 2-core machine

# ----------------------------------------------------------------------------
# The true system: Lorenz-63 with a little random forcing
# ----------------------------------------------------------------------------
DT, N_SUB = 0.01, 10      # one filter time step = 10 small solver steps = 0.1 time units
PROCESS_STD = 0.5         # random kick after each time step (gives the DDPM a spread to learn)


def lorenz_rhs(s):
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    return torch.stack([10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z], dim=1)


def true_step(s, noisy=True):
    """Advance a batch of states (n, 3) by one time step with the real equations."""
    for _ in range(N_SUB):                       # classic 4th-order Runge-Kutta
        k1 = lorenz_rhs(s)
        k2 = lorenz_rhs(s + 0.5 * DT * k1)
        k3 = lorenz_rhs(s + 0.5 * DT * k2)
        k4 = lorenz_rhs(s + DT * k3)
        s = s + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    if noisy:
        s = s + PROCESS_STD * torch.randn_like(s)
    return s


def make_training_pairs(n_traj=2000, n_steps=100):
    """Many (state now, state next) pairs from the true system."""
    s = torch.randn(n_traj, 3) * 5 + torch.tensor([0.0, 0.0, 25.0])
    for _ in range(100):                         # let trajectories settle first
        s = true_step(s)
    now, nxt = [], []
    for _ in range(n_steps):
        s_new = true_step(s)
        now.append(s)
        nxt.append(s_new)
        s = s_new
    return torch.cat(now), torch.cat(nxt)


# ----------------------------------------------------------------------------
# The DDPM forecaster
# ----------------------------------------------------------------------------
# Fine steps at low noise: the forecast is narrow, so that is where steering acts.
SCHED = Schedule.geometric(T=60, noise_min=1e-4, noise_max=150.0)


class Forecaster(nn.Module):
    """Denoising network with one extra input: the current state.
    It denoises the CHANGE from now to next (next - now), scaled to size ~1.
    The scaling numbers are stored inside so they are saved with the weights.

    One difference from the toy: the network does not predict the noise
    directly. It predicts "v", a fixed blend of the noise and the clean
    answer. From v we can recover a noise guess AND a clean guess that are
    both accurate at every noise level. With plain noise prediction the clean
    guess is very poor while the particle is still noisy, and the mid-way
    scores in SMC are built on that guess."""

    def __init__(self, hidden=256, t_dim=32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(3 + 3 + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        for name in ["state_mean", "state_std", "change_mean", "change_std"]:
            self.register_buffer(name, torch.zeros(3))

    def forward(self, noisy_change, t, state_now):
        half = self.t_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half) / half)
        ang = t.float()[:, None] * freqs[None, :]
        t_emb = torch.cat([ang.sin(), ang.cos()], dim=1)
        cond = (state_now - self.state_mean) / self.state_std
        return self.net(torch.cat([noisy_change, cond, t_emb], dim=1))

    def to_next_state(self, state_now, change_scaled):
        return state_now + self.change_mean + self.change_std * change_scaled

    def eps(self, x, t, state_now):
        """Noise guess at step t (an integer), recovered from the predicted v."""
        v = self(x, torch.full((x.shape[0],), t), state_now)
        return (1 - SCHED.abar[t]).sqrt() * x + SCHED.abar[t].sqrt() * v


def train_forecaster(steps=20000, batch=1024, lr=2e-3):
    now, nxt = make_training_pairs()
    model = Forecaster()
    model.state_mean.copy_(now.mean(0))
    model.state_std.copy_(now.std(0))
    model.change_mean.copy_((nxt - now).mean(0))
    model.change_std.copy_((nxt - now).std(0))
    target = (nxt - now - model.change_mean) / model.change_std
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        idx = torch.randint(0, now.shape[0], (batch,))
        t = torch.randint(0, SCHED.T, (batch,))
        noise = torch.randn(batch, 3)
        x0 = target[idx]
        v = SCHED.abar[t].sqrt()[:, None] * noise - (1 - SCHED.abar[t]).sqrt()[:, None] * x0
        loss = ((model(SCHED.add_noise(x0, t, noise), t, now[idx]) - v) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched_lr.step()
        if (i + 1) % 5000 == 0:
            print(f"  training step {i + 1:6d}   loss {loss.item():.4f}", flush=True)
    return model.eval()


def load_forecaster():
    ckpt = os.path.join(HERE, "lorenz_ddpm.pt")
    model = Forecaster()
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt))
    else:
        print("Training the DDPM forecaster (saved for next time)")
        torch.set_num_threads(2)
        model = train_forecaster()
        torch.set_num_threads(1)
        torch.save(model.state_dict(), ckpt)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


# ----------------------------------------------------------------------------
# The three small functions the shared core needs
# ----------------------------------------------------------------------------
def log_likelihood(state, y, obs_idx, var):
    """How well does each state agree with reading y?"""
    diff = y[None, :] - state[:, obs_idx]
    return (-0.5 * diff ** 2 / var - 0.5 * torch.log(2 * math.pi * var)).sum(dim=1)


def make_core_functions(model, y, obs_idx, obs_std, spread, honest_slack=True):
    def eps_model(x, t, extras):
        return model.eps(x, t, extras["now"])

    def mid_score(clean, t, extras):
        # Turn the guessed clean answer into a guessed next state and compare
        # with the reading. The guess is still unsure, so we widen the
        # tolerance by `slack` = how unsure the guess is at this noise level.
        guess = model.to_next_state(extras["now"], clean.clamp(-6, 6))
        if honest_slack:
            # Two sources of knowledge about the clean answer: the forecast
            # itself (unsure by `spread`) and the noisy particle (unsure by
            # the noise still on it). Combine them the standard way.
            noise_left = (1 - SCHED.abar[t]) / SCHED.abar[t] * model.change_std[obs_idx] ** 2
            slack = 1.0 / (1.0 / spread ** 2 + 1.0 / noise_left)
        else:
            # Simple rule carried over from the toy. Here it is far too
            # confident at late steps (kept only to show what goes wrong).
            slack = (1 - SCHED.abar[t]) * spread ** 2 * torch.ones(len(obs_idx))
        return log_likelihood(guess, y, obs_idx, obs_std ** 2 + slack)

    def final_score(x, extras):
        return log_likelihood(model.to_next_state(extras["now"], x), y, obs_idx,
                              torch.tensor(obs_std ** 2))

    return eps_model, mid_score, final_score


def ddpm_forecast(model, state_now):
    """Plain DDPM forecast, no steering (used when there is no reading)."""
    eps_model, _, _ = make_core_functions(model, None, None, 1.0, 1.0)
    x, _, _, _, _ = steered_denoise(SCHED, eps_model, None, None, torch.randn(state_now.shape[0], 3),
                                    extras={"now": state_now}, select=False, push=False, correct=False)
    return model.to_next_state(state_now, x)


# ----------------------------------------------------------------------------
# The filters
# ----------------------------------------------------------------------------
CORE_MODES = {
    "weight-at-end": dict(select=False, push=False, correct=True),
    "select":        dict(select=True, push=False, correct=True),
    "push-only":     dict(select=False, push=True, correct=False),
    "push+select":   dict(select=True, push=True, correct=True),
}
FILTERS = ["true-model"] + list(CORE_MODES)
# Extra runs that show a failure: the same filters with an over-confident mid-way score.
ABLATION = ["select (overconfident)", "push+select (overconfident)"]


def run_filter(name, truth, readings, has_reading, obs_idx, obs_std, n, model, spread):
    """Run one filter over a whole time series. Returns a dict of numbers."""
    particles = truth[0][None, :] + 2.0 * torch.randn(n, 3)
    logw = torch.zeros(n)
    means, variances, ess_list, lin_list = [], [], [], []
    start = time.perf_counter()
    for k in range(1, truth.shape[0]):
        parent = torch.arange(n)
        if not has_reading[k]:                       # nothing to assimilate: just forecast
            particles = true_step(particles) if name == "true-model" else ddpm_forecast(model, particles)
        elif name == "true-model":
            particles = true_step(particles)
            logw = logw + log_likelihood(particles, readings[k], obs_idx, torch.tensor(obs_std ** 2))
        else:
            base = name.replace(" (overconfident)", "")
            fns = make_core_functions(model, readings[k], obs_idx, obs_std, spread,
                                      honest_slack=(base == name))
            x, logw, extras, parent, _ = steered_denoise(
                SCHED, *fns, torch.randn(n, 3), logw=logw, extras={"now": particles}, **CORE_MODES[base])
            particles = model.to_next_state(extras["now"], x)

        w = torch.softmax(logw, dim=0)
        mean = (w[:, None] * particles).sum(0)
        means.append(mean)
        variances.append((w[:, None] * (particles - mean) ** 2).sum(0))
        if has_reading[k] and name != "push-only":
            ess_list.append(ess(logw))
            lin_list.append(lineage_ess(logw, parent))
        if ess(logw) < 0.5 * n:
            particles = particles[systematic_resample(logw)]
            logw = torch.zeros(n)
    secs = (time.perf_counter() - start) / (truth.shape[0] - 1)
    return dict(means=torch.stack(means), var=torch.stack(variances),
                ess=sum(ess_list) / max(len(ess_list), 1) if ess_list else float("nan"),
                lineage=sum(lin_list) / max(len(lin_list), 1) if lin_list else float("nan"),
                secs=secs)


def summarise(run, truth, ideal_means, skip=10):
    """Boil one run down to a few numbers."""
    err = ((run["means"][skip:] - truth[1:][skip:]) ** 2).mean().sqrt().item()
    out = dict(error=err,
               spread_ratio=run["var"][skip:].mean().sqrt().item() / err,
               ess=run["ess"], lineage=run["lineage"], secs=run["secs"])
    if ideal_means is not None:
        out["gap"] = ((run["means"][skip:] - ideal_means[skip:]) ** 2).mean().sqrt().item()
    return out


# ----------------------------------------------------------------------------
# Sweeps
# ----------------------------------------------------------------------------
N_TIME, SEEDS, IDEAL_N = 100, 4, 20000
BASE = dict(noise=0.5, sees=[0], every=1, n=300)
SWEEPS = {
    "noise":     [dict(BASE, noise=v) for v in [2.0, 1.0, 0.5, 0.2, 0.1]],
    "sees":      [dict(BASE, noise=1.0, sees=v) for v in [[0, 1, 2], [1], [2]]],
    "every":     [dict(BASE, every=v) for v in [2, 5]],
    "particles": [dict(BASE, noise=0.2, n=v) for v in [30, 100, 1000]],
    "ablation":  [dict(BASE, noise=v) for v in [0.5, 0.1]],
}


def key_of(cfg):
    return f"noise={cfg['noise']}|sees={''.join(str(i + 1) for i in cfg['sees'])}|every={cfg['every']}|n={cfg['n']}"


def make_truth(seed):
    torch.manual_seed(1000 + seed)
    s = torch.tensor([[1.0, 1.0, 25.0]]) + torch.randn(1, 3)
    for _ in range(100):
        s = true_step(s)
    truth = [s[0]]
    for _ in range(N_TIME):
        truth.append(true_step(truth[-1][None, :])[0])
    return torch.stack(truth), torch.randn(N_TIME + 1, 3)


def run_sweep(name, model, spread, seeds=None):
    """Run one sweep. `seeds` = which repeat numbers to run (default 0..SEEDS-1).
    Extra repeats go to their own file and are merged when results are loaded."""
    tag = "" if seeds is None else f"_seeds{seeds[0]}-{seeds[-1]}"
    seeds = range(SEEDS) if seeds is None else seeds
    path = os.path.join(HERE, f"lorenz_results_{name}{tag}.json")
    results = {}
    filters = ABLATION if name == "ablation" else FILTERS
    for cfg in SWEEPS[name]:
        key = key_of(cfg)
        results[key] = {f: [] for f in filters + ["ideal"]}
        for seed in seeds:
            truth, obs_noise = make_truth(seed)
            readings = truth[:, cfg["sees"]] + cfg["noise"] * obs_noise[:, cfg["sees"]]
            has_reading = [(k % cfg["every"] == 0) for k in range(N_TIME + 1)]
            torch.manual_seed(seed)
            ideal = run_filter("true-model", truth, readings, has_reading, cfg["sees"], cfg["noise"],
                               IDEAL_N, model, spread)
            results[key]["ideal"].append(summarise(ideal, truth, None))
            for f in filters:
                run = run_filter(f, truth, readings, has_reading, cfg["sees"], cfg["noise"],
                                 cfg["n"], model, spread)
                results[key][f].append(summarise(run, truth, ideal["means"]))
            print(f"  {key}  seed {seed} done", flush=True)
        with open(path, "w") as fh:
            json.dump(results, fh)
    print(f"Saved {path}")


def time_filters(model, spread, counts=(30, 100, 300, 1000), n_updates=20):
    """Clean timing of every filter. Run this with nothing else using the CPU:
    the times stored during the sweeps are distorted when sweeps run side by side."""
    truth, obs_noise = make_truth(0)
    truth = truth[: n_updates + 1]
    readings = truth[:, [0]] + 0.2 * obs_noise[: n_updates + 1, [0]]
    out = {}
    for n in counts:
        for f in FILTERS:
            run = run_filter(f, truth, readings, [True] * (n_updates + 1), [0], 0.2, n, model, spread)
            out[f"{n}|{f}"] = run["secs"]
            print(f"  {n:5d} particles  {f:14s} {run['secs']:.4f} s per update", flush=True)
    with open(os.path.join(HERE, "lorenz_timing.json"), "w") as fh:
        json.dump(out, fh)


# ----------------------------------------------------------------------------
# Tables and figure
# ----------------------------------------------------------------------------
def load_timing():
    path = os.path.join(HERE, "lorenz_timing.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def load_results():
    merged = {}
    for path in glob.glob(os.path.join(HERE, "lorenz_results_*.json")):
        with open(path) as fh:
            for key, by_filter in json.load(fh).items():
                for f, runs in by_filter.items():
                    if f == "ideal" and "ablation" in os.path.basename(path):
                        continue                 # same runs as in the noise sweep; do not count twice
                    merged.setdefault(key, {}).setdefault(f, []).extend(runs)
    return merged


def stat(results, cfg, f, metric):
    """Mean and standard deviation over seeds."""
    vals = torch.tensor([r[metric] for r in results[key_of(cfg)][f]])
    return vals.mean().item(), (vals.std().item() if len(vals) > 1 else 0.0)


def print_table(results, title, cfgs, label, filters=None):
    filters = ["ideal"] + FILTERS if filters is None else filters
    print(f"\n{title}  (mean over repeated runs; 'runs' = how many)")
    print(f"  {'setting':10s} {'filter':27s}  error   gap-to-ideal  +/-    spread/error   ESS   lineage ESS  runs")
    for cfg in cfgs:
        if key_of(cfg) not in results:
            continue
        for f in filters:
            if f not in results[key_of(cfg)]:
                continue
            m = {k: stat(results, cfg, f, k)[0] for k in ["error", "spread_ratio", "ess", "lineage", "secs"]}
            gap, gap_sd = stat(results, cfg, f, "gap") if f != "ideal" else (0.0, 0.0)
            n_runs = len(results[key_of(cfg)][f])
            gap_se = gap_sd / math.sqrt(n_runs)           # standard error of the mean
            print(f"  {label(cfg):10s} {f:27s}  {m['error']:5.2f}   {gap:8.2f}     {gap_se:5.2f}    {m['spread_ratio']:6.2f}     "
                  f"{m['ess']:5.0f}   {m['lineage']:8.0f}    {n_runs:3d}")


def make_figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED = "#0b0b0b", "#52514e"
    style = {"true-model": ("#1baf7a", "s"), "weight-at-end": ("#eb6834", "^"),
             "select": ("#eda100", "D"), "push-only": ("#e87ba4", "v"), "push+select": ("#2a78d6", "o")}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#d3d1c7", "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                         "axes.titlesize": 11})
    fig, ax = plt.subplots(2, 3, figsize=(17, 9), facecolor="#fcfcfb")
    for a in ax.ravel():
        a.set_facecolor("#fcfcfb")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e8e6df", lw=0.6)

    def lines(a, cfgs, xs, metric, filters, ideal=False, frac=False):
        cfgs_xs = [(c, x) for c, x in zip(cfgs, xs) if key_of(c) in results]
        if not cfgs_xs:
            return
        if ideal:
            a.plot([x for _, x in cfgs_xs], [stat(results, c, "ideal", metric)[0] for c, _ in cfgs_xs],
                   color="#888780", lw=1.2, ls=":", label="ideal (20,000 particles)")
        for f in filters:
            ys = [stat(results, c, f, metric) for c, _ in cfgs_xs]
            scale = [c["n"] if frac else 1.0 for c, _ in cfgs_xs]
            a.errorbar([x for _, x in cfgs_xs], [y[0] / s for y, s in zip(ys, scale)],
                       yerr=[y[1] / s for y, s in zip(ys, scale)], color=style[f][0], marker=style[f][1],
                       ms=6.5, lw=1.8, elinewidth=1, label=f)
        a.set_xscale("log")
        a.set_xticks([x for _, x in cfgs_xs])
        a.set_xticklabels([str(x) for _, x in cfgs_xs])
        a.minorticks_off()

    noise_cfgs, noise_x = SWEEPS["noise"], [c["noise"] for c in SWEEPS["noise"]]
    weighted = ["true-model", "weight-at-end", "select", "push+select"]

    lines(ax[0, 0], noise_cfgs, noise_x, "gap", FILTERS)
    ax[0, 0].set_title("Distance from the ideal answer", loc="left")
    ax[0, 0].set_ylabel("gap to ideal, log scale (lower is better)")
    ax[0, 0].set_yscale("log")
    lines(ax[0, 1], noise_cfgs, noise_x, "lineage", weighted, frac=True)
    ax[0, 1].set_title("Share of starting particles that still matter", loc="left")
    ax[0, 1].set_ylabel("lineage ESS / number of particles")
    lines(ax[0, 2], noise_cfgs, noise_x, "spread_ratio", FILTERS, ideal=True)
    ax[0, 2].axhline(1.0, color=MUTED, lw=0.8)
    ax[0, 2].set_title("Does the filter know how unsure it is?  (1 = yes)", loc="left")
    ax[0, 2].set_ylabel("particle spread / actual error")
    for a in ax[0]:
        a.set_xlabel("sensor noise (smaller = stricter target)")

    every_cfgs = [dict(BASE, every=1)] + SWEEPS["every"]
    lines(ax[1, 0], every_cfgs, [c["every"] for c in every_cfgs], "gap", FILTERS)
    ax[1, 0].set_title("Sparser readings (sensor noise 0.5)", loc="left")
    ax[1, 0].set_xlabel("a reading arrives every ... time steps")
    ax[1, 0].set_ylabel("gap to ideal, log scale (lower is better)")
    ax[1, 0].set_yscale("log")

    part_cfgs = sorted(SWEEPS["particles"] + [dict(BASE, noise=0.2)], key=lambda c: c["n"])
    lines(ax[1, 1], part_cfgs, [c["n"] for c in part_cfgs], "gap", FILTERS)
    ax[1, 1].set_title("More particles (sensor noise 0.2)", loc="left")
    ax[1, 1].set_xlabel("number of particles")
    ax[1, 1].set_ylabel("gap to ideal, log scale (lower is better)")
    ax[1, 1].set_yscale("log")
    timing = load_timing()
    if timing is None:                 # fall back to the (less clean) times stored during sweeps
        lines(ax[1, 2], part_cfgs, [c["n"] for c in part_cfgs], "secs", FILTERS)
    else:
        counts = sorted({int(k.split("|")[0]) for k in timing})
        for f in FILTERS:
            ax[1, 2].plot(counts, [timing[f"{n}|{f}"] for n in counts], color=style[f][0],
                          marker=style[f][1], ms=6.5, lw=1.8, label=f)
        ax[1, 2].set_xscale("log")
        ax[1, 2].set_xticks(counts)
        ax[1, 2].set_xticklabels([str(n) for n in counts])
        ax[1, 2].minorticks_off()
    ax[1, 2].set_yscale("log")
    ax[1, 2].set_title("Time cost", loc="left")
    ax[1, 2].set_xlabel("number of particles")
    ax[1, 2].set_ylabel("seconds per update (log scale)")

    for a in ax.ravel():
        if a.get_yscale() != "log":
            a.set_ylim(bottom=0)
        a.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    out = os.path.join(HERE, "lorenz_da.png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved figure to {out}")


def report():
    results = load_results()
    print_table(results, "Sweep: sensor noise (sees number 1, every step, 300 particles)",
                SWEEPS["noise"], lambda c: f"noise {c['noise']}")
    print_table(results, "Sweep: what the sensor sees (noise 1.0)",
                SWEEPS["sees"] + [dict(BASE, noise=1.0)],
                lambda c: "sees " + ",".join(str(i + 1) for i in c["sees"]))
    print_table(results, "Sweep: how often a reading arrives (noise 0.5)",
                [dict(BASE, every=1)] + SWEEPS["every"], lambda c: f"every {c['every']}")
    print_table(results, "Sweep: number of particles (noise 0.2)",
                sorted(SWEEPS["particles"] + [dict(BASE, noise=0.2)], key=lambda c: c["n"]),
                lambda c: f"n = {c['n']}")
    print_table(results, "What goes wrong with an over-confident mid-way score",
                SWEEPS["ablation"], lambda c: f"noise {c['noise']}",
                filters=["weight-at-end", "select", "select (overconfident)",
                         "push+select", "push+select (overconfident)"])
    timing = load_timing()
    if timing is not None:
        print("\nClean timing, seconds per update")
        counts = sorted({int(k.split("|")[0]) for k in timing})
        print("  filter          " + "".join(f"{n:>10d}" for n in counts) + "   particles")
        for f in FILTERS:
            print(f"  {f:14s}  " + "".join(f"{timing[f'{n}|{f}']:10.4f}" for n in counts))
    make_figure(results)


def main():
    args = sys.argv[1:]
    seeds = None
    if "--seeds" in args:                 # e.g.  run noise --seeds 4 8   -> repeats 4, 5, 6, 7
        i = args.index("--seeds")
        seeds = list(range(int(args[i + 1]), int(args[i + 2])))
        args = args[:i] + args[i + 3:]
    if args[:1] == ["figure"]:
        report()
        return
    model = load_forecaster()
    torch.manual_seed(0)
    now, _ = make_training_pairs(n_traj=4000, n_steps=1)
    f1, f2 = ddpm_forecast(model, now), ddpm_forecast(model, now)
    spread = ((f1 - f2).std(0) / math.sqrt(2)).mean().item()   # the forecaster's own spread
    print(f"Forecast spread: {spread:.3f} (true random kick: {PROCESS_STD})")
    if args[:1] == ["timing"]:
        time_filters(model, spread)
        return
    names = args[1:] if args[:1] == ["run"] else list(SWEEPS)
    for name in names:
        print(f"Sweep '{name}'", flush=True)
        run_sweep(name, model, spread, seeds)
    if not args:
        time_filters(model, spread)
        report()


if __name__ == "__main__":
    main()
