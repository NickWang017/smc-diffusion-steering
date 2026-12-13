# Sequential Monte Carlo for dynamically adjustable diffusion model sampling targets

Code for our CPSC 540 (UBC) course project by Qikun Wang and Marek Gryszka.

A trained diffusion model (DDPM) is steered at sampling time by running a population of samples (particles) through the denoising steps, weighting them by how well they fit a target, and resampling. We compare five samplers against a known right answer on two problems where the target keeps changing:

- **Experiment A, data assimilation on Lorenz-63.** A DDPM forecasts the chaotic Lorenz-63 system one step ahead, and each noisy sensor reading defines a new target.
- **Experiment B, generative design of foil shapes.** A DDPM generates NACA-style foil shapes one at a time, and each finished design adds a penalty for being close to it.

The samplers are plain (no steering), weight-at-end, select (weights during denoising with resampling), push-only (a gradient nudge without weights) and push+select (nudge with its weight correction, plus resampling).

## Files

| File | What it is |
|---|---|
| `smc_core.py` | The shared sampler: noise schedule, weights, resampling, push and its correction, ESS and lineage ESS |
| `check_core.py`, `toy_smc_ddpm.py` | Check on a 2D Gaussian mixture with a closed-form answer |
| `lorenz_da.py` | Experiment A |
| `design_diversity.py` | Experiment B |
| `lorenz_ddpm.pt`, `foil_ddpm.pt` | The two trained DDPMs |
| `lorenz_results_*.json`, `design_results_*.json`, `*_timing.json` | Saved results behind the report's tables and figures |
| `lorenz_da.png`, `design_diversity.png` | The report's figures |
| `design_sequence_*.png`, `design_sequence.gif` | Foil designs shown one by one (not in the report) |

## Running it

Needs Python 3.10 or later with the packages in `requirements.txt` (`pip install -r requirements.txt`). Everything runs on a CPU.

Redraw the figures and print the tables from the saved results (under a minute each):

```
python lorenz_da.py figure
python design_diversity.py figure
```

Run the toy check (about 3 minutes):

```
python check_core.py
```

Rerun the experiments from scratch. This takes about an hour for Lorenz-63 and about 30 minutes for the foils on two CPU cores, plus a few minutes to train each model if the `.pt` file is missing:

```
python lorenz_da.py
python design_diversity.py
```

Add more repeats to an existing run, merged with the saved results automatically:

```
python lorenz_da.py run noise --seeds 8 12
python design_diversity.py run --seeds 8 10
```

The docstring at the top of each script lists all its commands.
