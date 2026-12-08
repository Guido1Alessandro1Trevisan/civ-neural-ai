# Model Weights & Binary Artifacts (Gitignored)

Trained `.cvfc` policy binaries (`8.37 MiB` for `PureCivFormer Deep-128` `.cvfc v1`), `.pt` PyTorch checkpoints, `.fct1` trajectory shards, and compiled `CvGameCoreDLL` libraries (`.dylib` / `.so` / `.dll`) are **intentionally excluded from Git** (`.gitignore`) to keep clones fast and lightweight.

## Binary Contract

- **Format:** `.cvfc v1` — 64-byte little-endian header (`magic = 0x43465643`, `"CVFC"`) followed by contiguous FP32 inference weights loaded identically by `src/civ_ai/civ5/models/pure_civformer.py` and `cpp/policy/CivFullControlNet.h` (`< 5e-5` FP32 parity).
- **Spec:** See [`../docs/MODEL_CARD.md`](../docs/MODEL_CARD.md) and [`../docs/full_control_mode_spec.md`](../docs/full_control_mode_spec.md).

## Local Layout (Gitignored)

- `weights/milestones/` — Immutable certified champion `.cvfc` checkpoints (never overwrite in place).
- `runs/` — Ephemeral local/cloud training, screen, and paired evaluation outputs.
