# rl_project

TD(0) model of dopamine prediction-error signals, after Schultz, Dayan & Montague,
"A Neural Substrate of Prediction and Reward", *Science* 275:1593–1599 (1997).

## Model

Each trial follows the **cue → behavior → reward** sequence: a light (CS) at step 10,
a lever press at step 20, and juice at step 30. The cue and the lever press are each
encoded as a tapped delay line (complete serial compound), so the learner can time
the reward relative to either event.

```
V(t)     = w · x(t)
δ(t)     = r(t) + γ V(t) − V(t−1)
w       ← w + α δ(t) x(t−1)
```

δ(t) stands for the phasic dopamine response.

## Run

```
python run_experiment.py            # 200 trials, α = 0.3, γ = 1
python run_experiment.py --show     # also open the figure windows
```

Figures are written to `figures/`:

| File | What it shows |
|---|---|
| `dopamine_responses.png` | Analogue of the paper's Fig. 1. Before learning, δ fires at the reward. After learning it fires at the cue. When the reward is omitted, δ dips at the expected reward time. An uncued reward still gives a burst. |
| `learning_heatmap.png` | δ(t) on every trial: the burst moves back from the reward, past the lever press, to the cue. |
| `value_snapshots.png` | V(t) and δ(t) on selected trials (backward chaining of the prediction). |

## Layout

- `td_dopamine/task.py`: trial structure, delay-line stimulus representation, and the trial types (rewarded, omission, unpredicted)
- `td_dopamine/model.py`: the linear TD(0) learner
- `run_experiment.py`: training, probe trials, and plots

Requires NumPy and Matplotlib.
