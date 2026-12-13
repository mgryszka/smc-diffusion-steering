"""
Experiment B: generating foil shapes one at a time, each different from the last.

The story
  * A DDPM has learned to generate 2D foil profiles (wing cross-sections).
  * We generate designs one by one. Each new design should be realistic AND
    not too close to any earlier design.
  * "Not too close" is a penalty. Every finished design adds a new bump to
    the penalty, so the sampling target changes after every design.

Samplers compared (all but the first use smc_core.py):
  plain           ordinary DDPM sampling, no penalty                (baseline)
  weight-at-end   make N plain samples, weight by the penalty, pick one
  select          resample inside the denoising
  push-only       nudge samples away from earlier designs, no weights
  push+select     nudge AND weight with the correction

The training shapes are simplified NACA 4-digit foils, which are described by
three numbers (camber, camber position, thickness). That gives a precise test
of realism: how far is a generated shape from the nearest true foil?

Usage
  python design_diversity.py           train (first time), run everything, draw the figure (about 30 minutes)
  python design_diversity.py run --seeds 4 8    add chains 4..7 (merged automatically)
  python design_diversity.py timing    time every sampler (run it alone, nothing else on the CPU)
  python design_diversity.py figure    redraw figure and tables from saved results
                                       (also redraws the one-by-one pictures below)
  python design_diversity.py sequence  only the one-by-one pictures: design_sequence_<sampler>.png
                                       and the animation design_sequence.gif
"""
import json
import math
import os
import sys
import time
import numpy as np

import torch
import torch.nn as nn

from smc_core import Schedule, ess, lineage_ess, steered_denoise

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(1)

# ----------------------------------------------------------------------------
# The shapes: simplified NACA 4-digit foils
# ----------------------------------------------------------------------------
NX = 32
XS = 0.5 * (1 - torch.cos(math.pi * (torch.arange(NX) + 0.5) / NX))    # points along the chord, 0..1
THICK = 5 * (0.2969 * XS.sqrt() - 0.1260 * XS - 0.3516 * XS ** 2 + 0.2843 * XS ** 3 - 0.1036 * XS ** 4)
RANGES = dict(m=(0.0, 0.07), p=(0.2, 0.6), t=(0.05, 0.22))             # camber, its position, thickness


def camber_shape(p):
    """Shape of the camber line for camber position p (broadcasts over p)."""
    p = torch.as_tensor(p)[..., None]
    front = (2 * p * XS - XS ** 2) / p ** 2
    back = ((1 - 2 * p) + 2 * p * XS - XS ** 2) / (1 - p) ** 2
    return torch.where(XS < p, front, back)


def make_foils(n):
    """n random foils. Returns (n, 64): upper surface heights, then lower."""
    def trunc_normal(mean, std, lo, hi):
        out = mean + std * torch.randn(n)
        bad = (out < lo) | (out > hi)
        while bad.any():
            out[bad] = mean + std * torch.randn(int(bad.sum()))
            bad = (out < lo) | (out > hi)
        return out
    m = trunc_normal(0.03, 0.015, *RANGES["m"])
    p = trunc_normal(0.40, 0.08, *RANGES["p"])
    t = trunc_normal(0.12, 0.03, *RANGES["t"])
    camber = m[:, None] * camber_shape(p)
    half = t[:, None] * THICK
    return torch.cat([camber + half, camber - half], dim=1)


P_GRID = torch.linspace(0.15, 0.65, 51)
CAMBER_BASIS = camber_shape(P_GRID)                 # (51, NX)


def nearest_foil(shapes):
    """Fit the closest true foil to each shape (n, 64) in real units.

    Returns the miss in percent of chord, and the fitted camber and thickness.
    A small miss means "this really is a foil".
    """
    upper, lower = shapes[:, :NX], shapes[:, NX:]
    camber, half = (upper + lower) / 2, (upper - lower) / 2
    t = (half @ THICK) / (THICK @ THICK)
    miss_half = ((half - t[:, None] * THICK) ** 2).sum(1)
    norm = (CAMBER_BASIS ** 2).sum(1)                                  # (51,)
    m_all = (camber @ CAMBER_BASIS.T) / norm                           # (n, 51)
    miss_camber_all = (camber ** 2).sum(1, keepdim=True) - m_all ** 2 * norm
    miss_camber, best = miss_camber_all.min(dim=1)
    m = m_all.gather(1, best[:, None])[:, 0]
    miss = 100 * ((miss_camber.clamp(min=0) + miss_half) / NX).sqrt()
    return miss, m, t


MISS_MAX = 0.5       # percent of chord. Above this we call a shape "not a clean foil".


def is_realistic(shapes):
    miss, m, t = nearest_foil(shapes)
    in_range = (m > RANGES["m"][0] - 0.01) & (m < RANGES["m"][1] + 0.01) & \
               (t > RANGES["t"][0] - 0.01) & (t < RANGES["t"][1] + 0.01)
    return (miss < MISS_MAX) & in_range, miss


# ----------------------------------------------------------------------------
# The DDPM
# ----------------------------------------------------------------------------
SCHED = Schedule.geometric(T=200, noise_min=1e-4, noise_max=150.0, small_steps=True)
DIM = 2 * NX


class FoilNet(nn.Module):
    """Denoising network for foil shapes. Like the Lorenz forecaster, it
    predicts "v" so that the clean guess is reliable at every noise level."""

    def __init__(self, hidden=256, t_dim=32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(DIM + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, DIM),
        )
        self.register_buffer("mean", torch.zeros(DIM))
        self.register_buffer("scale", torch.ones(1))
        # How wrong the clean guess is at each noise level (measured after training).
        self.register_buffer("guess_err2", torch.zeros(SCHED.T))

    def forward(self, x, t):
        half = self.t_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half) / half)
        ang = t.float()[:, None] * freqs[None, :]
        return self.net(torch.cat([x, ang.sin(), ang.cos()], dim=1))

    def eps(self, x, t):
        v = self(x, torch.full((x.shape[0],), t))
        return (1 - SCHED.abar[t]).sqrt() * x + SCHED.abar[t].sqrt() * v

    def to_real(self, x):
        """Network units -> real foil heights."""
        return x * self.scale + self.mean

    def from_real(self, shapes):
        return (shapes - self.mean) / self.scale


def train_foil_model(steps=20000, batch=512, lr=2e-3):
    data = make_foils(100_000)
    model = FoilNet()
    model.mean.copy_(data.mean(0))
    model.scale.copy_(data.std())
    x_all = model.from_real(data)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        x0 = x_all[torch.randint(0, x_all.shape[0], (batch,))]
        t = torch.randint(0, SCHED.T, (batch,))
        noise = torch.randn_like(x0)
        v = SCHED.abar[t].sqrt()[:, None] * noise - (1 - SCHED.abar[t]).sqrt()[:, None] * x0
        loss = ((model(SCHED.add_noise(x0, t, noise), t) - v) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched_lr.step()
        if (i + 1) % 5000 == 0:
            print(f"  training step {i + 1:6d}   loss {loss.item():.4f}", flush=True)
    model.eval()
    # Measure how wrong the clean guess is at each noise level, on fresh data.
    with torch.no_grad():
        x0 = model.from_real(make_foils(4000))
        for t in range(SCHED.T):
            xt = SCHED.add_noise(x0, torch.full((4000,), t), torch.randn_like(x0))
            guess = (xt - (1 - SCHED.abar[t]).sqrt() * model.eps(xt, t)) / SCHED.abar[t].sqrt()
            model.guess_err2[t] = ((guess - x0) ** 2).mean()
    return model


def load_foil_model():
    ckpt = os.path.join(HERE, "foil_ddpm.pt")
    model = FoilNet()
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt))
    else:
        print("Training the foil DDPM (saved for next time)")
        torch.set_num_threads(2)
        model = train_foil_model()
        torch.set_num_threads(1)
        torch.save(model.state_dict(), ckpt)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


# ----------------------------------------------------------------------------
# The diversity penalty + manifold guard
# ----------------------------------------------------------------------------
WIDTH = 0.07     # how close counts as "too close". For scale: two random plain designs are about 0.25 apart.


def distance2(a, b):
    """Squared distance between every shape in a (n, 64) and every shape in b (j, 64),
    averaged over the 64 heights so it does not depend on how many points we use."""
    return ((a[:, None, :] - b[None, :, :]) ** 2).mean(-1)


def penalty_score(x, prev, strength, t):
    """Log-score: every earlier design puts a bump of penalty around itself.

    extra_width2 > 0 makes each bump wider and flatter. It is used mid-way,
    when x is only a GUESS of the clean shape and we should not judge sharply.
    This widening is a rule of thumb, not an exact formula (unlike the Lorenz
    case). That is safe: the final score is exact and the mid-way scores cancel
    out along the way, so they change only how efficient the sampler is, never
    what it aims at.
    """
    if t > 50:
        return torch.zeros(x.shape[0])
    
    if prev.shape[0] == 0:
        return torch.zeros(x.shape[0])
    
    width2 = WIDTH ** 2
    bumps = torch.exp(-distance2(x, prev) / (2 * width2))
    return -strength * (WIDTH ** 2 / width2) * bumps.sum(1)


def make_core_functions(model, prev, strength):
    def eps_model(x, t, extras):
        return model.eps(x, t)

    def mid_score(clean, t, extras):
        return penalty_score(clean, prev, strength, t)

    def final_score(x, extras):
        return penalty_score(x, prev, strength, t=0)

    return eps_model, mid_score, final_score


# ==============================================================
# Run configurations
# ==============================================================

CORE_MODES = {
    "weight-at-end": dict(select=False, push=False, correct=True),
    "select":        dict(select=True, push=False, correct=True),
    "push-only":     dict(select=False, push=True, correct=False),
    "push+select":   dict(select=True, push=True, correct=True),
}
METHODS = ["plain"] + list(CORE_MODES)


def plain_samples(model, n):
    fns = make_core_functions(model, torch.zeros(0, DIM), 0.0)
    x, _, _, _, _ = steered_denoise(SCHED, fns[0], None, None, torch.randn(n, DIM),
                                    select=False, push=False, correct=False)
    return x


def run_chain(method, model, strength, n, n_designs, seed, pool, pool_ok):
    """Generate n_designs designs one after another. Returns per-design logs."""
    torch.manual_seed(seed)
    prev = torch.zeros(0, DIM)
    log = {k: [] for k in ["miss", "realistic", "nearest", "ess", "lineage", "secs",
                           "room", "target_unrealistic", "m", "t", "NACA"]}

    # fraction 0-1 is always further away from 2 tan from any real design
    mfracs = torch.ones(n_designs) * 2
    tfracs = torch.ones(n_designs) * 2
    pfracs = torch.ones(n_designs) * 2
    
    for j in range(n_designs):
        start = time.perf_counter()
        if method == "plain":
            pick = plain_samples(model, 1)[0]
            e = lin = float("nan")
        else:
            fns = make_core_functions(model, prev, strength)
            x, logw, _, parent, _ = steered_denoise(SCHED, *fns, torch.randn(n, DIM), **CORE_MODES[method])
            pick = x[torch.multinomial(torch.softmax(logw, 0), 1)[0]]
            e = ess(logw) / n if method != "push-only" else float("nan")
            lin = lineage_ess(logw, parent) / n if method != "push-only" else float("nan")
        log["secs"].append(time.perf_counter() - start)
        log["ess"].append(e)
        log["lineage"].append(lin)

        ok, miss = is_realistic(model.to_real(pick[None]))
        _, m, t = nearest_foil(model.to_real(pick[None]))

        # recovering the max. camber position
        upper, lower = pick[:NX], pick[NX:]
        camber = (upper + lower) / 2

        p = XS[torch.argmax(camber)]

        #converting to fractions
        mfrac = (m - RANGES["m"][0]) / (RANGES["m"][1] - RANGES["m"][0])
        tfrac = (t - RANGES["t"][0]) / (RANGES["t"][1] - RANGES["t"][0])
        pfrac = (p - RANGES["p"][0]) / (RANGES["p"][1] - RANGES["p"][0])

        log["miss"].append(miss.item())
        log["realistic"].append(float(ok.item()))
        log["m"].append(m.item())
        log["t"].append(t.item())
        log["nearest"].append(distance2(pick[None], prev).min().sqrt().item() if j > 0 else float("nan"))
        log["NACA"].append(((mfracs-mfrac)**2+(tfracs-tfrac)**2+(pfracs-pfrac)**2).min().sqrt().item() if j > 0 else float("nan"))

        # storing previous design foils to avoid recomputation
        mfracs[j] = mfrac
        tfracs[j] = tfrac
        pfracs[j] = pfrac

        # What does the TARGET itself look like right now? Use a big pool of
        # plain samples, weighted by the current penalty.
        pw = torch.softmax(penalty_score(pool, prev, strength, 0), 0)
        log["room"].append(1.0 / (pw ** 2).sum().item() / pool.shape[0])
        log["target_unrealistic"].append((pw * (1 - pool_ok)).sum().item())

        prev = torch.cat([prev, pick[None]])
    log["designs"] = model.to_real(prev).tolist()
    return log


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
N_DESIGNS, SEEDS, POOL = 60, 4, 10000
RUNS = (
    [dict(strength=5.0, n=128, method=m) for m in METHODS] +
    [dict(strength=s, n=128, method=m) for s in [1.5, 15.0] for m in CORE_MODES] +
    [dict(strength=15.0, n=n, method=m) for n in [32, 512] for m in ["weight-at-end", "push+select"]]
)


def key_of(cfg):
    return f"strength={cfg['strength']}|n={cfg['n']}|{cfg['method']}"


def run_all(model, seeds=None):
    """Run every setting. seeds = which chain numbers to run (default 0..SEEDS-1).
    Extra chains go to their own file and are merged when results are loaded."""
    tag = "" if seeds is None else f"_seeds{seeds[0]}-{seeds[-1]}"
    seeds = range(SEEDS) if seeds is None else seeds
    path = os.path.join(HERE, f"design_results{tag}.json")
    torch.manual_seed(123)
    pool = plain_samples(model, POOL)
    pool_ok, pool_miss = is_realistic(model.to_real(pool))
    print(f"Plain DDPM samples: median miss {pool_miss.median():.3f}% of chord, "
          f"{100 * pool_ok.float().mean():.1f}% realistic", flush=True)
    results = {}
    for cfg in RUNS:
        results[key_of(cfg)] = [run_chain(cfg["method"], model, cfg["strength"], cfg["n"], N_DESIGNS,
                                          seed, pool, pool_ok.float()) for seed in seeds]
        print(f"  {key_of(cfg)} done", flush=True)
        with open(path, "w") as fh:
            json.dump(results, fh)
    print(f"Saved {path}")


def time_methods(model, counts=(32, 128, 512), n_prev=50, repeats=8, lambdas=(1.5, 5., 15.)):
    """Clean timing: seconds to make ONE new design when 50 already exist.
    Run this with nothing else using the CPU."""
    torch.manual_seed(0)
    prev = plain_samples(model, n_prev)
    out = {}
    for l in lambdas:
        counts_lam = counts if np.isclose(15., l) else (128,)
        for n in counts_lam:
            for method in METHODS:
                start = time.perf_counter()
                for _ in range(repeats):
                    if method == "plain":
                        plain_samples(model, 1)
                    else:
                        steered_denoise(SCHED, *make_core_functions(model, prev, 5.0), torch.randn(n, DIM),
                                        **CORE_MODES[method])
                out[f"{n}|{l}|{method}"] = (time.perf_counter() - start) / repeats
                print(f"  {n:4d} particles  {method:14s} {out[f'{n}|{l}|{method}']:.3f} s per design", flush=True)

    with open(os.path.join(HERE, "design_timing.json"), "w") as fh:
        json.dump(out, fh)


# ----------------------------------------------------------------------------
# Tables and figure
# ----------------------------------------------------------------------------
def avg(results, cfg, field, lo=0, hi=None):
    """Mean over chains and over designs lo..hi (ignoring missing values)."""
    vals = torch.tensor([c[field][lo:hi] for c in results[key_of(cfg)]])
    return vals[~vals.isnan()].mean().item()


def print_table(results, title, cfgs, label):
    n_chains = len(results[key_of(cfgs[0])])
    print(f"\n{title}  (mean over {n_chains} chains of {N_DESIGNS} designs; 'late' = designs 41-60)")
    print(f"  {'setting':22s} realistic  realistic(late)  miss(late)  nearest(late) NACA(late)  ESS(early)  ESS(late)  sec/design(late)")
    for cfg in cfgs:
        if key_of(cfg) not in results:
            continue
        a = lambda f, lo=0, hi=None: avg(results, cfg, f, lo, hi)
        print(f"  {label(cfg):22s} {100 * a('realistic'):7.0f}%  {100 * a('realistic', 40):12.0f}%  "
              f"{a('miss', 40):9.3f}  {a('nearest', 40):12.2f}  {a('NACA', 40):9.2f}  {a('ess', 1, 20):9.2f}  {a('ess', 40):9.2f}  "
              f"{a('secs', 40):12.3f}")


def design_cmap():
    """Colours for design numbers: dark purple (early) to light green (late).
    The viridis map without its last, very light, yellow part, so every
    colour shows on white."""
    import matplotlib.colors as mcolors
    from matplotlib import colormaps
    base = colormaps["viridis"]
    return mcolors.LinearSegmentedColormap.from_list(
        "design_order", [base(x) for x in torch.linspace(0.0, 0.85, 64).tolist()])


def make_figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED = "#0b0b0b", "#52514e"
    style = {"plain": ("#888780", "s"), "weight-at-end": ("#eb6834", "^"), "select": ("#eda100", "D"),
             "push-only": ("#e87ba4", "v"), "push+select": ("#2a78d6", "o")}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#d3d1c7", "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                         "axes.titlesize": 11})
    fig, ax = plt.subplots(2, 3, figsize=(17, 9), facecolor="#fcfcfb")
    for a in ax.ravel():
        a.set_facecolor("#fcfcfb")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e8e6df", lw=0.6)
    main = lambda m: dict(strength=5.0, n=128, method=m)
    idx = torch.arange(1, N_DESIGNS + 1)

    def smooth(v, k=5):
        """Running mean over k designs, ignoring gaps, so trends are readable."""
        v = torch.tensor(v)
        out = []
        for i in range(len(v)):
            w = v[max(0, i - k + 1): i + 1]
            w = w[~w.isnan()]
            out.append(w.mean().item() if len(w) else float("nan"))
        return out

    def curve(a, field, methods):
        for m in methods:
            chains = torch.tensor([c[field] for c in results[key_of(main(m))]])
            mean = torch.nanmean(chains, dim=0)
            a.plot(idx, smooth(mean.tolist()), color=style[m][0], lw=1.9, label=m,
                   marker=style[m][1], markevery=10, ms=6)
        a.set_xlabel("design number (each one adds a bump to the penalty)")

    # (a) the last ten designs of three samplers, one colour per design
    #     (dark purple = design 51 ... green = design 60; same colours in each row)
    a = ax[0, 0]
    a.grid(False)
    cmap = design_cmap()
    for row, m in enumerate(["plain", "push+select", "select"]):
        shapes = torch.tensor(results[key_of(main(m))][0]["designs"])[-10:]
        for i, s in enumerate(shapes):
            c = cmap(i / 9)
            a.plot(XS, s[:NX] + 0.32 * (2 - row), color=c, lw=1.0)
            a.plot(XS, s[NX:] + 0.32 * (2 - row), color=c, lw=1.0)
        a.text(0.0, 0.32 * (2 - row) + 0.17, m, color=INK, fontsize=9.5)
    a.set_title("Designs 51-60 from one chain, overlaid", loc="left")
    a.set_aspect("equal")
    a.set_ylim(-0.12, 0.95)
    a.set_yticks([])
    a.set_xlabel("position along the chord")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(50.5, 60.5))
    cax = a.inset_axes([1.04, 0.05, 0.035, 0.9])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.set_ticks([51, 55, 60])
    cb.set_label("design number", fontsize=8.5, color=MUTED)
    cb.ax.tick_params(labelsize=8.5)
    cb.outline.set_visible(False)

    curve(ax[0, 1], "miss", METHODS)
    ax[0, 1].axhline(MISS_MAX, color=MUTED, lw=0.8, ls=":")
    ax[0, 1].text(1, MISS_MAX + 0.012, "above this line: not a clean foil", color=MUTED, fontsize=8.5)
    ax[0, 1].set_title("Realism: distance from the nearest true foil", loc="left")
    ax[0, 1].set_ylabel("miss, % of chord (lower is better)")
    ax[0, 1].set_ylim(0, 0.62)

    curve(ax[0, 2], "NACA", METHODS)
    ax[0, 2].set_title("Diversity: NACA-4 distance to the closest earlier design", loc="left")
    ax[0, 2].set_ylabel("distance (higher = more different)")

    curve(ax[1, 0], "ess", ["weight-at-end", "select", "push+select"])
    ax[1, 0].set_title("Sampler health: ESS / number of particles", loc="left")
    ax[1, 0].set_ylabel("ESS share")

    a = ax[1, 1]
    chains = results[key_of(main("push+select"))]
    a.plot(idx, torch.tensor([c["room"] for c in chains]).mean(0), color="#1baf7a", lw=1.9,
           marker="s", markevery=10, ms=6, label="room left: share of plain samples still welcome")
    a.plot(idx, torch.tensor([c["target_unrealistic"] for c in chains]).mean(0), color="#e34948", lw=1.9,
           marker="X", markevery=10, ms=6, label="share of the target that is unrealistic")
    a.set_title("The target itself, as designs pile up", loc="left")
    a.set_xlabel("design number")
    a.set_ylabel("share (0 to 1)")

    a = ax[1, 2]
    strengths = [1.5, 5.0, 15.0]
    for m in CORE_MODES:
        ys = [100 * avg(results, dict(strength=s, n=128, method=m), "realistic", 40) for s in strengths]
        a.plot(strengths, ys, color=style[m][0], marker=style[m][1], ms=7, lw=1.9, label=m)
    a.set_xscale("log")
    a.set_xticks(strengths)
    a.set_xticklabels([str(s) for s in strengths])
    a.minorticks_off()
    a.set_title("Late designs (41-60) that are still realistic", loc="left")
    a.set_xlabel("penalty strength")
    a.set_ylabel("% realistic")

    for a in ax.ravel()[1:]:
        if a.get_yscale() != "log":
            a.set_ylim(bottom=0)
        if a is ax[0, 1]:            # the empty band between the curves and the 0.5 line
            a.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.8), ncol=2)
        else:
            a.legend(frameon=False, fontsize=8.5, loc="best")
    fig.tight_layout()
    out = os.path.join(HERE, "design_diversity.png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved figure to {out}")


# ----------------------------------------------------------------------------
# The designs one by one (not used in the report; for looking at)
# ----------------------------------------------------------------------------
SEQ_METHODS = ["plain", "push+select", "push-only"]     # the three shown in the GIF


def make_sequence_figures(results, chain=0, strength=5.0, n=128):
    """Show the designs of one chain in the order they were made.

    design_sequence_<sampler>.png  one small panel per design: the new design in
                                   black (red if it is not a clean foil) over
                                   all earlier designs in light grey.
    design_sequence.gif            the same, as an animation, for three samplers
                                   side by side.
    """
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    INK, GREY, RED = "#0b0b0b", "#c9c7bf", "#d6312b"
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12})

    def chain_of(method):
        c = results[key_of(dict(strength=strength, n=n, method=method))][chain]
        return torch.tensor(c["designs"]), c["realistic"], c["nearest"]

    def draw(a, designs, ok, j, lw_new=1.6):
        """Earlier designs in grey, design j on top."""
        for s in designs[:j]:
            a.plot(XS, s[:NX], color=GREY, lw=0.5)
            a.plot(XS, s[NX:], color=GREY, lw=0.5)
        c = INK if ok[j] else RED
        a.plot(XS, designs[j, :NX], color=c, lw=lw_new)
        a.plot(XS, designs[j, NX:], color=c, lw=lw_new)
        a.set_xlim(-0.02, 1.02)
        a.set_ylim(-0.11, 0.2)
        a.set_aspect("equal")
        a.axis("off")

    saved = []
    # --- one grid per sampler
    for m in METHODS:
        designs, ok, _ = chain_of(m)
        rows, cols = 6, 10
        fig, axs = plt.subplots(rows, cols, figsize=(15, 5.0), facecolor="white")
        for j, a in enumerate(axs.ravel()):
            draw(a, designs, ok, j)
            a.text(1.0, 0.2, f"{j + 1}", fontsize=11, color=INK if ok[j] else RED, va="top", ha="right")
        n_bad = len(ok) - int(sum(ok))
        fig.suptitle(f"{m}: the {len(ok)} designs of one chain, in the order they were made "
                     f"(penalty strength {strength:g}, {n} particles)", x=0.01, ha="left", fontsize=14)
        fig.text(0.01, 0.01, "Black: the new design.  Light grey: all earlier designs.  "
                 f"Red: not a clean foil ({n_bad} of {len(ok)} here).", fontsize=12, color="#52514e")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.06, wspace=0.05, hspace=0.0)
        out = os.path.join(HERE, f"design_sequence_{m}.png")
        fig.savefig(out, dpi=110)
        plt.close(fig)
        saved.append(out)

    # --- animation: three samplers side by side, one frame per design
    chains = {m: chain_of(m) for m in SEQ_METHODS}
    frames = []
    for j in range(N_DESIGNS):
        fig, axs = plt.subplots(1, len(SEQ_METHODS), figsize=(13, 2.6), facecolor="white")
        for a, m in zip(axs, SEQ_METHODS):
            designs, ok, nearest = chains[m]
            draw(a, designs, ok, j, lw_new=2.2)
            status = "clean foil" if ok[j] else "NOT a clean foil"
            gap = "" if j == 0 else f",  distance to closest earlier: {nearest[j]:.2f}"
            a.set_title(f"{m}\n{status}{gap}", fontsize=11, loc="left",
                        color=INK if ok[j] else RED)
        fig.suptitle(f"Design {j + 1} of {N_DESIGNS}   (grey: earlier designs)", x=0.01,
                     ha="left", fontsize=13)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.66, bottom=0.02, wspace=0.08)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=100, format="png")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB").quantize(colors=64, dither=Image.Dither.NONE))
    out = os.path.join(HERE, "design_sequence.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0,
                   duration=[450] * (len(frames) - 1) + [2500])
    saved.append(out)
    print("Saved " + ", ".join(os.path.basename(p) for p in saved))


def load_results():
    import glob
    merged = {}
    for path in sorted(glob.glob(os.path.join(HERE, "design_results*.json"))):
        with open(path) as fh:
            for key, chains in json.load(fh).items():
                merged.setdefault(key, []).extend(chains)
    return merged


def report():
    results = load_results()
    print_table(results, "Main run: penalty strength 5, 128 particles",
                [dict(strength=5.0, n=128, method=m) for m in METHODS], lambda c: c["method"])
    print_table(results, "Penalty strength (128 particles)",
                [dict(strength=s, n=128, method=m) for s in [1.5, 5.0, 15.0] for m in CORE_MODES],
                lambda c: f"{c['strength']:>4}  {c['method']}")
    print_table(results, "Number of particles (penalty strength 15)",
                [dict(strength=15.0, n=n, method=m) for n in [32, 128, 512]
                 for m in ["weight-at-end", "push+select"]],
                lambda c: f"n={c['n']:<4} {c['method']}")
    tpath = os.path.join(HERE, "design_timing.json")
    if os.path.exists(tpath):
        with open(tpath) as fh:
            timing = json.load(fh)

        parsed_key = [k.split("|") for k in timing]
        counts = [int(pk[0]) for pk in parsed_key]
        lambdas = [float(pk[1]) for pk in parsed_key]
        methods = [pk[2] for pk in parsed_key]
        print("\nClean timing, seconds per new design (50 earlier designs)")
        print("  method          " + "particle count      " + "   lambda")
        for c, l, m in zip(counts, lambdas, methods):
            print(f"  {m:14s}  " +  f"  {c}  " +  f"  {l}  ")
    make_figure(results)
    make_sequence_figures(results)


def main():
    if sys.argv[1:2] == ["figure"]:
        report()
        return
    if sys.argv[1:2] == ["sequence"]:
        make_sequence_figures(load_results())
        return
    model = load_foil_model()
    if sys.argv[1:2] == ["timing"]:
        time_methods(model)
        return
    if sys.argv[1:2] == ["run"] and "--seeds" in sys.argv:      # e.g.  run --seeds 4 8  -> chains 4..7
        i = sys.argv.index("--seeds")
        run_all(model, list(range(int(sys.argv[i + 1]), int(sys.argv[i + 2]))))
        return
    run_all(model)
    time_methods(model)
    report()


if __name__ == "__main__":
    main()
