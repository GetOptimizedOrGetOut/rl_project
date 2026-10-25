"""Reproduce the TD prediction-error results of Schultz, Dayan & Montague (1997).

Trains a TD(0) learner on repeated cue -> behavior -> reward trials, then
probes it with the conditions from the paper's Fig. 1:
  * before learning: delta fires at the (unpredicted) reward
  * after learning:  delta fires at the cue, not at the predicted reward
  * reward omitted:  delta fires at the cue and dips below zero at the
                     time the reward was expected
plus an unpredicted, uncued reward after learning.

Usage:  python run_experiment.py [--trials N] [--alpha A] [--gamma G] [--show]
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from td_dopamine import TaskConfig, TDModel, make_trial

FIG_DIR = Path(__file__).parent / "figures"

INK = "#1f2933"
MUTED = "#7b8794"
LINE = "#2563eb"
EVENT_STYLE = {"cue": ("CS (light)", "-"), "behavior": ("Lever press", "--"), "reward": ("Reward", ":")}


def train(cfg: TaskConfig, n_trials: int, alpha: float, gamma: float):
    model = TDModel(cfg.n_features, alpha=alpha, gamma=gamma)
    trial = make_trial(cfg, "rewarded")
    deltas = np.zeros((n_trials, cfg.n_steps))
    values = np.zeros((n_trials, cfg.n_steps))
    for i in range(n_trials):
        deltas[i], values[i] = model.run_trial(trial, learn=True)
    return model, deltas, values


def probe(model: TDModel, cfg: TaskConfig, kind: str):
    """Evaluate a trial type without changing the weights."""
    return model.run_trial(make_trial(cfg, kind), learn=False)


def mark_events(ax, cfg: TaskConfig, events=("cue", "behavior", "reward")):
    times = {"cue": cfg.cue_time, "behavior": cfg.behavior_time, "reward": cfg.reward_time}
    for e in events:
        label, ls = EVENT_STYLE[e]
        ax.axvline(times[e], color=MUTED, lw=1, ls=ls, label=label, zorder=0)


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.axhline(0, color=MUTED, lw=0.8)


def plot_responses(cfg, first_delta, panels, path):
    """Fig. 1 analogue: delta(t) for each probe condition."""
    import matplotlib.pyplot as plt

    rows = [("Before learning (trial 1): reward unpredicted", first_delta, ("cue", "behavior", "reward"))]
    rows += panels
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 2.1 * len(rows)), sharex=True, sharey=True)
    t = np.arange(cfg.n_steps)
    for ax, (title, delta, events) in zip(axes, rows):
        mark_events(ax, cfg, events)
        ax.bar(t, delta, width=0.8, color=LINE)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_ylabel("δ(t)", color=INK)
        style_axis(ax)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, ncol=3)
    axes[-1].set_xlabel("Time step within trial", color=INK)
    fig.suptitle("TD prediction error as a model of dopamine responses", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_learning_heatmap(cfg, deltas, path):
    """delta(t) on every training trial: the burst migrates from reward back to cue."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    fig, ax = plt.subplots(figsize=(8, 5))
    lim = max(np.abs(deltas).max(), 1e-9)
    im = ax.imshow(deltas, aspect="auto", origin="lower", cmap="RdBu_r",
                   norm=TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim),
                   extent=(-0.5, cfg.n_steps - 0.5, 0.5, len(deltas) + 0.5))
    for e, x in (("cue", cfg.cue_time), ("behavior", cfg.behavior_time), ("reward", cfg.reward_time)):
        ax.axvline(x, color=INK, lw=0.8, ls=EVENT_STYLE[e][1], label=EVENT_STYLE[e][0])
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("Training trial", color=INK)
    ax.set_title("Prediction error δ(t) across learning", loc="left", color=INK)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.colorbar(im, ax=ax, label="δ(t)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_value_snapshots(cfg, deltas, values, path):
    """V(t) and delta(t) on selected trials, showing backward chaining of the prediction."""
    import matplotlib.pyplot as plt

    n = len(deltas)
    picks = sorted({i for i in (0, 4, 9, 19, 39, 79, n - 1) if i < n})
    shades = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, len(picks)))
    t = np.arange(cfg.n_steps)

    fig, (ax_v, ax_d) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for i, c in zip(picks, shades):
        ax_v.plot(t, values[i], color=c, lw=2, label=f"trial {i + 1}")
        ax_d.plot(t, deltas[i], color=c, lw=2)
    for ax in (ax_v, ax_d):
        mark_events(ax, cfg)
        style_axis(ax)
    ax_v.set_ylabel("V(t)", color=INK)
    ax_v.set_title("Learned value (reward prediction)", loc="left", fontsize=10, color=INK)
    ax_v.legend(frameon=False, fontsize=8, loc="center right")
    ax_d.set_ylabel("δ(t)", color=INK)
    ax_d.set_title("Prediction error", loc="left", fontsize=10, color=INK)
    ax_d.set_xlabel("Time step within trial", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--show", action="store_true", help="open figure windows after saving")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = TaskConfig()
    model, deltas, values = train(cfg, args.trials, args.alpha, args.gamma)

    probes = {kind: probe(model, cfg, kind) for kind in ("rewarded", "omission", "unpredicted")}

    c, b, r = cfg.cue_time, cfg.behavior_time, cfg.reward_time
    print(f"{'condition':<28}{'d@cue':>9}{'d@lever':>9}{'d@reward':>10}")
    rows = [("trial 1 (naive)", deltas[0])] + [(f"{k} (trained)", d) for k, (d, _) in probes.items()]
    for name, d in rows:
        print(f"{name:<28}{d[c]:>9.3f}{d[b]:>9.3f}{d[r]:>10.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    plot_responses(cfg, deltas[0], [
        (f"After learning (trial {args.trials}): cue predicts reward", probes["rewarded"][0], ("cue", "behavior", "reward")),
        ("After learning, reward omitted", probes["omission"][0], ("cue", "behavior", "reward")),
        ("After learning, reward delivered without cue", probes["unpredicted"][0], ("reward",)),
    ], FIG_DIR / "dopamine_responses.png")
    plot_learning_heatmap(cfg, deltas, FIG_DIR / "learning_heatmap.png")
    plot_value_snapshots(cfg, deltas, values, FIG_DIR / "value_snapshots.png")
    print(f"Figures saved to {FIG_DIR}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
