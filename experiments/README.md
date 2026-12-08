# CivRL Experiments & Institutional Memory

Canonical experiment ledgers, empirical priors, and certified benchmarks for **Full-Control `PureCivFormer Deep-128`** on unmodified **Civilization V: Brave New World (1.0.3.279)** (`cp_leak = 0`).

## Active Files

| File | Purpose |
| :--- | :--- |
| [**`hypotheses.jsonl`**](hypotheses.jsonl) | Institutional memory of verified research priors (`TASTE_PRIOR`) and falsified dead ends (`DEAD_END`), read automatically by `scripts/fc_taste.py` and `scripts/fc_lab_coord.py`. |
| [**`results.jsonl`**](results.jsonl) | Append-only experiment record across Full-Control discovery waves, probes, engine gates, and paired evaluations. |
| [**`v22_gpu_hotspot_gate.json`**](v22_gpu_hotspot_gate.json) | Gate-0 `perf` hotspot profile (`316K` samples on exact `v22` `Deep-128`, `cp_leak = 0`) establishing the Amdahl ceiling for 1-seat CPU vs GPU offload. |
| [**`fc_pure_civformer_p5_certified.md`**](fc_pure_civformer_p5_certified.md) | Certified Phase-5 `PureCivFormer` parity & benchmark summary ([JSON](fc_pure_civformer_p5_certified.json)). |
| [**`fc_milestone2_rare_scenarios.md`**](fc_milestone2_rare_scenarios.md) | Full-Control rare-scenario & invariant verification report. |
| [**`civ5_data_entropy_sizing.json`**](civ5_data_entropy_sizing.json) | Empirical decision-entropy & dataset sizing reference across subsystems. |

See [`../docs/MODEL_CARD.md`](../docs/MODEL_CARD.md) for current baseline numbers (`Arm D`) and the sealed `DEITY_CERTIFIED` (`900001..900036`) target.
