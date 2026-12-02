# Lily models

These are the two public checkpoints from our fine-tuning of [clash-ai](https://github.com/ethan-mcgee/clash-ai) (MIT, by Ethan McGee). The training code is this fork's `generalist-ppo` changes on top of upstream `main`. The architecture, observation schema and imitation pipeline are clash-ai's.

| File | Name | What it is | SHA-256 |
|---|---|---|---|
| `lily-ppo-20261202.pt` | **Lily PPO (2 Dec 2026)** | PPO self-play from Lily IL; generalist over real ladder decks; iteration 520 of run `gen2` | `ed67639c0e790ab676b34e1acda6e5bd4d2b0b0021ccd7a9e0acd9e61c0ceae6` |
| `lily-il-20261130.pt` | **Lily IL (30 Nov 2026)** | Imitation learning on 17,000 labelled battles, step 26,000 | `fc31a2a8b96a1e83705ecee582e2a8eafe1632ffb19aa093ec8bb57689179398` |

## What they play

- **Engine:** [crforge](https://github.com/voonhous/crforge), data version **16.635.8**.
- **Rules:** a 1v1 ladder battle with card and tower level 11, and a 20-tick (1 s) command delay.
- **Observations and actions:** crforge's environment schema, version 4, written into each checkpoint's `metadata`.
- **Decks:** they are generalists. Both were trained on many real top-ladder decks, not one deck.

## Training data

[IL_Replay_1115](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115): top-ladder replays from November 2026, converted into crforge battles by this repository.

## How they were trained

### Lily IL

- 17,000 labelled battles;
- a transformer with d 384, 6 layers and 6 heads (about 14.4M parameters);
- the exact arguments are in the checkpoint's `args`.

### Lily PPO

Started from Lily IL and trained with `python -m clashai.train.ppo --generalist`:

| Setting | Value |
|---|---|
| lr | 5e-6 to 1e-5 |
| KL-to-reference target | 0.03 |
| Self-play against past snapshots | 30–50% of games |
| Hard-matchup sampling | 0.5 |
| Reward | win/loss plus tower-HP potential shaping. From iteration 562 onward the run switched to pure win/loss; this checkpoint predates that. |

On a held-out scorecard of 384 games (24 held-out deck pairs × 4 seeds × both seats), it scores **0.758 against Lily IL**, where 0.5 means equal strength.

## Loading

```python
from clashai.model.policy import load_net
net, meta = load_net("checkpoints/lily-ppo-20261202.pt")
```

To play against one in crforge's visualizer, export it to ONNX with `python -m clashai.export.onnx` (see `docs/SETUP.md`).

## Licence

The code is MIT, as in upstream. These weights are released under the same MIT licence. Game data is not included: crforge builds its tables from the game's own files.
