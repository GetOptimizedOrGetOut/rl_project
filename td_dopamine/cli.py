"""Command-line options shared by the experiment scripts."""

import argparse
from dataclasses import replace

from .task import TaskConfig

DEFAULT_REWARD_JITTER = (-5, 5)


def add_reward_jitter_args(parser: argparse.ArgumentParser) -> None:
    """Add --reward-jitter [LO HI] and --seed.

    --reward-jitter alone uses the default window of -5..+5 steps around the
    fixed press -> reward delay; --reward-jitter LO HI sets the window.
    """
    parser.add_argument(
        "--reward-jitter", nargs="*", type=int, metavar="LO HI", default=None,
        help="randomize the lever press -> reward delay on each trial by an offset drawn "
             "uniformly from LO..HI steps (default window when given without values: "
             f"{DEFAULT_REWARD_JITTER[0]} {DEFAULT_REWARD_JITTER[1]})")
    parser.add_argument("--seed", type=int, default=0, help="random seed for the reward times")


def _reward_jitter(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[int, int]:
    """Turn the parsed --reward-jitter values into a (lo, hi) window; (0, 0) means fixed."""
    values = args.reward_jitter
    if values is None:
        return (0, 0)
    if len(values) == 0:
        return DEFAULT_REWARD_JITTER
    if len(values) != 2:
        parser.error("--reward-jitter takes either no values or exactly two: LO HI")
    lo, hi = values
    if lo > hi:
        parser.error(f"--reward-jitter needs LO <= HI, got {lo} {hi}")
    return lo, hi


def task_config(args: argparse.Namespace, parser: argparse.ArgumentParser,
                base: TaskConfig = TaskConfig()) -> TaskConfig:
    """`base` with the reward jitter requested on the command line; bad windows exit with a usage error."""
    try:
        return replace(base, reward_jitter=_reward_jitter(args, parser))
    except ValueError as err:
        parser.error(str(err))


def jitter_label(window: tuple[int, int]) -> str:
    lo, hi = window
    return f"reward delay jittered by {lo:+d}..{hi:+d} steps"
