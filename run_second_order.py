"""Secondary (second-order) conditioning, as alluded to in Schultz, Dayan & Montague (1997).

Three training phases:
  Phase One:    cue A -> behavior -> reward             (A comes to predict reward)
  Phase Two:    cue B -> cue A -> behavior -> no reward (B appears before A)
  Phase Three:  cue B -> behavior -> reward             (A is no longer shown)

In Phase Two no reward is ever delivered, yet B acquires predictive value: A's
learned prediction acts as a reward for B. The dopamine-like prediction error
moves from A's onset to B's onset, because B now predicts A's arrival and A is
no longer surprising. In Phase Three, B is paired directly with reward.

Phase Two is kept fairly short on purpose: since A is never rewarded there, a
long Phase Two would eventually extinguish the predictions of both cues.

Early in Phase Three, the response to B first dips below zero. During Phase
Two, B's delay line learned negative weights from A's onset onward to cancel
A's unrewarded prediction. With A gone, nothing offsets them, so B's value
briefly collapses until the direct B -> reward association propagates back.

With --reward-jitter, the delay from lever press to reward varies from trial to
trial (by default by -5..+5 steps around the fixed delay) in Phases One and
Three. Phase Two is unrewarded, so it has no reward time to vary.

Usage:  python run_second_order.py [--phase1 N] [--phase2 N] [--phase3 N] [--alpha A]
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
CUE_A = "#2a78d6"
CUE_B = "#eb6834"
REWARD = "#1baf7a"

CFG = TaskConfig(added_cue_time=5)  # B at 5, A at 10, lever at 20, reward at 30


def train_phases(cfg, phases, alpha, rng):
    """Run (name, kind, cues, n_trials) phases in order.

    Returns per-trial delta and V, the phase bounds, and each trial's reward time
    (for unrewarded trials, the nominal time at which the reward would have come).
    """
    model = TDModel(cfg.n_features, alpha=alpha)
    deltas, values, reward_times, bounds = [], [], [], []
    for name, kind, cues, n in phases:
        start = len(deltas)
        for _ in range(n):
            reward_time = cfg.sample_reward_time(rng) if kind == "rewarded" else cfg.reward_time
            delta, V = model.run_trial(make_trial(cfg, kind, cues, reward_time), learn=True)
            deltas.append(delta)
            values.append(V)
            reward_times.append(reward_time)
        bounds.append((name, start, start + n))
    return np.array(deltas), np.array(values), np.array(reward_times), bounds


def symmetric_limits(cfg, values, base=1.05):
    """±base, widened to fit the data when the reward is jittered (δ then overshoots ±1)."""
    lim = max(base, np.abs(values).max() + 0.05) if cfg.jittered else base
    return -lim, lim


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


EVENTS = (("Cue B", "added_cue", "-."), ("Cue A", "cue", "-"))


def mark_events(ax, cfg, color=MUTED, shade=True):
    times = [(label, cfg.onset(cue), ls) for label, cue, ls in EVENTS]
    times += [("Lever", cfg.behavior_time, "--"), ("Reward", cfg.reward_time, ":")]
    for label, x, ls in times:
        ax.axvline(x, color=color, lw=1, ls=ls, label=label, zorder=0)
    if shade and cfg.jittered:
        first, last = cfg.reward_window
        ax.axvspan(first - 0.5, last + 0.5, color=color, alpha=0.12, lw=0, zorder=0,
                   label="Possible reward times")


def plot(cfg, deltas, reward_times, bounds, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    b, a = cfg.onset("added_cue"), cfg.onset("cue")
    trials = np.arange(1, len(deltas) + 1)

    fig = plt.figure(figsize=(11, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.15), hspace=0.42, wspace=0.32)

    # Across training: the response at each cue's onset, and at the reward.
    ax = fig.add_subplot(grid[0, :])
    ax.set_ylim(*symmetric_limits(cfg, deltas))
    for (name, lo, hi), shade in zip(bounds, ("#f2f4f7", "#fdf1ea", "#eef7f3")):
        ax.axvspan(lo + 0.5, hi + 0.5, color=shade, zorder=0)
        ax.text((lo + hi) / 2 + 0.5, ax.get_ylim()[1] + 0.03, name, ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(trials, deltas[:, a], color=CUE_A, lw=2, label=f"δ at cue A time (t = {a})")
    ax.plot(trials, deltas[:, b], color=CUE_B, lw=2, label=f"δ at cue B time (t = {b})")
    ax.plot(trials, deltas[np.arange(len(deltas)), reward_times], color=REWARD, lw=2, label="δ at reward time")
    ax.set_xlim(0.5, trials[-1] + 0.5)
    ax.set_xlabel("Training trial", color=INK)
    ax.set_ylabel("Prediction error δ", color=INK)
    title = "Prediction error at each event across training"
    if cfg.jittered:
        title += f" ({jitter_label(cfg.reward_jitter)})"
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axis(ax)

    # delta(t) on every trial: the response moves from A's onset to B's onset in Phase Two.
    ax = fig.add_subplot(grid[1, 0])
    im = ax.imshow(deltas, aspect="auto", origin="lower", cmap="RdBu_r",
                   norm=TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0), interpolation="nearest",
                   extent=(-0.5, cfg.n_steps - 0.5, 0.5, len(deltas) + 0.5))
    mark_events(ax, cfg, color=INK, shade=False)  # shading would wash out the heatmap
    for _, lo, _ in bounds[1:]:
        ax.axhline(lo + 0.5, color=INK, lw=0.8)
    for name, lo, hi in bounds:
        ax.text(cfg.n_steps - 1.5, (lo + hi) / 2, name.split(":")[0], ha="right", va="center",
                fontsize=8, color=INK)
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("Training trial", color=INK)
    ax.set_title("δ(t) on every trial", loc="left", fontsize=11, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.05)

    # delta(t) at three snapshots.
    ax = fig.add_subplot(grid[1, 1])
    t = np.arange(cfg.n_steps)
    mark_events(ax, cfg)
    snapshots = ((bounds[0][2] - 1, CUE_A, "-", "End of Phase One"),
                 (bounds[1][2] - 1, CUE_B, "-", "End of Phase Two"),
                 (bounds[2][2] - 1, REWARD, "--", "End of Phase Three"))
    for i, color, ls, label in snapshots:
        ax.plot(t, deltas[i], color=color, lw=2, ls=ls, label=f"{label} (trial {i + 1})")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylim(*symmetric_limits(cfg, deltas[[i for i, *_ in snapshots]]))
    ax.set_xlabel("Time step within trial", color=INK)
    ax.set_ylabel("δ(t)", color=INK)
    ax.set_title("δ(t) at the end of each phase", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=1)
    style_axis(ax)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase1", type=int, default=150, help="trials of cue A -> reward")
    parser.add_argument("--phase2", type=int, default=40, help="trials of cue B -> cue A, no reward")
    parser.add_argument("--phase3", type=int, default=150, help="trials of cue B -> reward")
    parser.add_argument("--alpha", type=float, default=0.2)
    add_reward_jitter_args(parser)
    parser.add_argument("--show", action="store_true", help="open the figure window after saving")
    args = parser.parse_args()
    cfg = task_config(args, parser, base=CFG)

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    phases = [("Phase One: A → reward", "rewarded", ("cue",), args.phase1),
              ("Phase Two: B → A, no reward", "omission", ("added_cue", "cue"), args.phase2),
              ("Phase Three: B → reward", "rewarded", ("added_cue",), args.phase3)]
    rng = np.random.default_rng(args.seed)
    deltas, values, reward_times, bounds = train_phases(cfg, phases, args.alpha, rng)

    if cfg.jittered:
        lo, hi = cfg.reward_jitter
        print(f"Reward delay jittered by {lo:+d}..{hi:+d} steps: "
              f"reward at t = {cfg.reward_window[0]}..{cfg.reward_window[1]} (seed {args.seed})")
    b, a = cfg.onset("added_cue"), cfg.onset("cue")
    print(f"{'trial':<34}{'d@B':>8}{'d@A':>8}{'reward t':>10}{'d@reward':>10}")
    for name, lo, hi in bounds:
        for i in (lo, hi - 1):
            r = reward_times[i]
            print(f"{name.split(':')[0] + f' trial {i - lo + 1}':<34}"
                  f"{deltas[i, b]:>8.3f}{deltas[i, a]:>8.3f}{r:>10d}{deltas[i, r]:>10.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / "second_order_conditioning.png"
    plot(cfg, deltas, reward_times, bounds, path)
    print(f"Saved {path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
