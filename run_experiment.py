"""Reproduce the TD prediction-error results of Schultz, Dayan & Montague (1997).

Trains a TD(0) learner on repeated cue -> behavior -> reward trials, then
probes it with the conditions from the paper's Fig. 1:
  * before learning: delta fires at the (unpredicted) reward
  * after learning:  delta fires at the cue, not at the predicted reward
  * reward omitted:  delta fires at the cue and dips below zero at the
                     time the reward was expected
plus an unpredicted, uncued reward after learning.

With --reward-jitter, the delay from lever press to reward varies from trial to
trial (by default by -5..+5 steps around the fixed delay), and the trained model
is also probed with the earliest and latest possible rewards.

Usage:  python run_experiment.py [--trials N] [--alpha A] [--gamma G]
                                 [--reward-jitter [LO HI]] [--seed S] [--show]
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from td_dopamine import TaskConfig, TDModel, make_trial
from td_dopamine.cli import add_reward_jitter_args, jitter_label, task_config

FIG_DIR = Path(__file__).parent / "figures"

INK = "#1f2933"
MUTED = "#7b8794"
LINE = "#2563eb"
EVENT_STYLE = {"cue": ("CS (light)", "-"), "behavior": ("Lever press", "--"), "reward": ("Reward", ":")}


def train(cfg: TaskConfig, n_trials: int, alpha: float, gamma: float, rng: np.random.Generator):
    """Train on rewarded trials; the reward time is redrawn each trial if cfg is jittered."""
    model = TDModel(cfg.n_features, alpha=alpha, gamma=gamma)
    deltas = np.zeros((n_trials, cfg.n_steps))
    values = np.zeros((n_trials, cfg.n_steps))
    reward_times = np.array([cfg.sample_reward_time(rng) for _ in range(n_trials)])
    for i, rt in enumerate(reward_times):
        deltas[i], values[i] = model.run_trial(make_trial(cfg, "rewarded", reward_time=rt), learn=True)
    return model, deltas, values, reward_times


def probe(model: TDModel, cfg: TaskConfig, kind: str, reward_time: int | None = None):
    """Evaluate a trial type without changing the weights."""
    return model.run_trial(make_trial(cfg, kind, reward_time=reward_time), learn=False)


def shade_reward_window(ax, cfg: TaskConfig, color=MUTED):
    """Shade the range of possible reward times when the reward delay is jittered."""
    if cfg.jittered:
        first, last = cfg.reward_window
        ax.axvspan(first - 0.5, last + 0.5, color=color, alpha=0.12, lw=0, zorder=0,
                   label="Possible reward times")


def mark_events(ax, cfg: TaskConfig, events=("cue", "behavior", "reward"), reward_time=None):
    times = {"cue": cfg.cue_time, "behavior": cfg.behavior_time,
             "reward": cfg.reward_time if reward_time is None else reward_time}
    for e in events:
        label, ls = EVENT_STYLE[e]
        ax.axvline(times[e], color=MUTED, lw=1, ls=ls, label=label, zorder=0)
    if "reward" in events and "behavior" in events:  # the window is relative to the lever press
        shade_reward_window(ax, cfg)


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

    rows = [("Before learning (trial 1): reward unpredicted", *first_delta)]
    rows += panels
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 2.1 * len(rows)), sharex=True, sharey=True)
    t = np.arange(cfg.n_steps)
    for ax, (title, delta, events, reward_time) in zip(axes, rows):
        mark_events(ax, cfg, events, reward_time)
        ax.bar(t, delta, width=0.8, color=LINE)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_ylabel("δ(t)", color=INK)
        style_axis(ax)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, ncol=3)
    axes[-1].set_xlabel("Time step within trial", color=INK)
    suptitle = "TD prediction error as a model of dopamine responses"
    if cfg.jittered:
        suptitle += f"\n({jitter_label(cfg.reward_jitter)})"
    fig.suptitle(suptitle, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_learning_heatmap(cfg, deltas, reward_times, path):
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
    if cfg.jittered:
        ax.scatter(reward_times, np.arange(1, len(deltas) + 1), s=4, color=INK, marker="|",
                   lw=0.8, label="Actual reward time")
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("Training trial", color=INK)
    title = "Prediction error δ(t) across learning"
    if cfg.jittered:
        title += f" ({jitter_label(cfg.reward_jitter)})"
    ax.set_title(title, loc="left", color=INK)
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
    add_reward_jitter_args(parser)
    parser.add_argument("--show", action="store_true", help="open figure windows after saving")
    args = parser.parse_args()
    cfg = task_config(args, parser)

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(args.seed)
    model, deltas, values, reward_times = train(cfg, args.trials, args.alpha, args.gamma, rng)

    # (name, kind, reward time) for each probe; jittered runs also probe the window's edges.
    probe_specs = [("rewarded", "rewarded", cfg.reward_time)]
    if cfg.jittered:
        first, last = cfg.reward_window
        probe_specs += [("rewarded, earliest", "rewarded", first), ("rewarded, latest", "rewarded", last)]
    probe_specs += [("omission", "omission", cfg.reward_time), ("unpredicted", "unpredicted", cfg.reward_time)]
    probes = {name: (probe(model, cfg, kind, rt)[0], rt) for name, kind, rt in probe_specs}

    if cfg.jittered:
        lo, hi = cfg.reward_jitter
        print(f"Reward delay jittered by {lo:+d}..{hi:+d} steps: "
              f"reward at t = {cfg.reward_window[0]}..{cfg.reward_window[1]} (seed {args.seed})")
    c, b = cfg.cue_time, cfg.behavior_time
    print(f"{'condition':<30}{'d@cue':>9}{'d@lever':>9}{'reward t':>10}{'d@reward':>10}")
    rows = [("trial 1 (naive)", deltas[0], reward_times[0])]
    rows += [(f"{name} (trained)", d, rt) for name, (d, rt) in probes.items()]
    for name, d, rt in rows:
        print(f"{name:<30}{d[c]:>9.3f}{d[b]:>9.3f}{rt:>10d}{d[rt]:>10.3f}")

    all_events = ("cue", "behavior", "reward")

    def panel(title, name, events=all_events):
        """(title, delta, events, reward_time) for one probe, as plot_responses expects."""
        d, rt = probes[name]
        return title, d, events, rt

    panels = [panel(f"After learning (trial {args.trials}): cue predicts reward", "rewarded")]
    if cfg.jittered:
        panels += [panel(f"After learning, earliest reward (t = {first})", "rewarded, earliest"),
                   panel(f"After learning, latest reward (t = {last})", "rewarded, latest")]
    panels += [panel("After learning, reward omitted", "omission"),
               panel("After learning, reward delivered without cue", "unpredicted", ("reward",))]

    FIG_DIR.mkdir(exist_ok=True)
    plot_responses(cfg, (deltas[0], all_events, reward_times[0]), panels, FIG_DIR / "dopamine_responses.png")
    plot_learning_heatmap(cfg, deltas, reward_times, FIG_DIR / "learning_heatmap.png")
    plot_value_snapshots(cfg, deltas, values, FIG_DIR / "value_snapshots.png")
    print(f"Figures saved to {FIG_DIR}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
