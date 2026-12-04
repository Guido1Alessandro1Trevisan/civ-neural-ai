# Civ Neural AI — Autonomous Agent Operating Rules

Any coding or ML agent working in this repository **MUST execute these procedures automatically without waiting for user prompting**.

---

## 1. Mandatory Post-Wave X-Ray (Never Stop at Headline Win%)

Immediately after every training wave completes and is evaluated, **before designing or launching the next wave**, inspect ALL five raw diagnostic surfaces:

1. **Raw `stdout.log` scan:** Check for `UserWarning`, `NaN`/`Inf`, rollback triggers, `early_stop=True`, `Fair-Health` throttle frequency, stuck schedules (e.g., `alpha` not annealing when `target_games == 0`), minor-brain cadence drift, and per-phase timing (`asm`, `eval`, `vtrace`, `ppo`, `post`).
2. **Weight Forensics (`weight_forensics.py` across ALL 6 brains):** Verify `0` NaN/Inf, `0` dead actor neurons, `0` frozen modules, healthy `beta[0..6]`, `plan_gru` movement, `cand_attn.gamma_attn`, `film_proj` 10D ratio, and watch minor critic head norms (`MaxAbs < 5.0`) + minor `kl_anc`.
3. **Behavioral Interpretability (`interpret.py`):** Check **per-hook decision share & override rate** (flag any hook dominating batch steps with `<1%` override, e.g. `H6_TACTICAL_TEMPO`), **top 10 high-confidence overrides** (catch subtle regressions like Turn 30–60 1-city Wonder greed), **10D personality trait lift (`r`/`d`)**, and **UU war-timing rates**.
4. **Loss Autopsy (`loss_autopsy.py`) + Hard-Difficulty Replays + Matched-State Probes:**
   - **ALWAYS record BOTH Fair Prince (`12` games) AND Pangaea King/Emperor/Deity (`6+` games: `100%-King`, `100%-Emperor`, `100%-Deity`)** with `record_trajs=True, keep_autopsy=True` (`traj.cvtraj` + `summary.csv` + `events.csv` + `wars.csv`) inside every sealed eval wave — never diagnose a King/Emperor/Deity cliff using only Fair Prince replays!
   - **ALWAYS audit `wars.csv` + `events.csv` + economic spirals:** check who declared war, army ratio at DoW, city captures per war (flag `0` AI captures), improved plots / worker deficits, negative GPT / unhappiness turns, and per-brain loss attribution (`Major` vs `Tactical` vs `Diplo` vs `Civics` vs `Econ`).
   - Stratify losses by map (`Pangaea` / `Continents` / `Archipelago`), turn milestones (`T50`/`T100`/`T150`/`T200`), and run matched-state forward probes on critical hooks (e.g., `H0` Settler keep-rate on identical states).
5. **Update One Source of Truth:** Append exact verified metrics to `experiments/results.jsonl`, update the wave card in `experiments/waves/`, and verify `python3 experiments/render_book.py --check` passes with exit code `0`.

---

## 2. Mandatory Pre-Launch Adversarial Red-Team Audit

Before burning GPU or CPU fleet compute on any new wave or performance optimization:

1. **Run all unit tests** (`test_v3.py`, `test_coev.py`, `test_eval_and_interpret.py`) and verify `CVN3` binary byte-size parity (`4,279,484 B`) and C++↔Python logit parity (`< 1e-5`).
2. **Run a focused Red-Team audit** on every modified file specifically checking:
   - **Exact mathematical parity** (loss, advantage, clipping, KL sign, grad norm, optimizer state, NaN rollback).
   - **Autograd leakage** (absent sparse hooks receiving `0` grads instead of `None` causing AdamW momentum-coasting drift; critic gradients leaking into actor trunk).
   - **Memory & concurrency safety** (`memoryview` pinning trailing blobs in ring buffers, Python GIL holds inside GPU locks, concurrent `state_dict()` snapshot vs `optimizer.step()` on `SIGTERM`/Spot preemption, backpressure `503` deadlock bounds).
   - **C++↔Python contract alignment** (env var names like `CIV5_NN_LOG`, absolute vs elapsed turn clocks like `--era`, binary magic/version checks like `CVN3`, zero-PyTorch CPU actor imports).

---

## 3. Mandatory Hardware Saturation & Zero-Waste Speed Discipline

Never accept slow training loops or multi-minute evals when free-lunch systems engineering exists:

- **Training Learner:** Precompute frozen-anchor log-probs and HL-Gauss targets once per update (never recompute per minibatch × epochs); hoist minibatch packing + H2D transfers out of the GPU loop; batch GPU finite/KL syncs (never `.item()` per minibatch); offload all binary parsing and minor-brain collation to `ProcessPoolExecutor` returning contiguous NumPy arrays; make checkpoint disk writes async; use `COEV1BIN` zero-copy actor preparsing (`--preparse`).
- **Simulation & Eval:** Always run headless games in `/dev/shm` with `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2`; flatten ALL eval suites and candidates into **one single parallel wave** (`beast_fast_eval.py`) using LPT bin-packing weighted by `vCPUs × arch_speed` (never run handicaps or candidates sequentially); audit cloud machine-family quotas (prefer Zen 5 `n4d` / Emerald Rapids `c4n` over legacy `n2d`).
- **C++ Inference:** Keep cross-platform Mac/Windows builds strictly 128-bit **SSE4.1 non-FMA** (multiplayer OOS-deterministic, `-mno-popcnt`), and gate 8-wide **AVX2+FMA3** strictly behind `#if defined(CIV5_TRAIN_AVX2) && defined(__AVX2__) && defined(__FMA__) && defined(__linux__)`.

---

## 4. Non-Negotiable RL, Fairness & Safety Invariants

- **Zero-Cheat Parity:** Neural seats ALWAYS play strict `HANDICAP_PRINCE` (zero AI buffs). Cap cheating-opponent training exposure at `hard_prob + boss_raid_prob <= 0.18` (`>= 82%` pure Prince games) with `Fair-Health` auto-throttling.
- **Emergent Style Diversity (Civ × Map × Difficulty × 10D Personality):** NEVER collapse all games into one cookie-cutter playstyle. Rich, distinct strategies MUST emerge across:
  1. **Civilization identity & UU windows** (`civ_emb` effective rank `>= 11/16`, distinct naval/science/culture/warmonger UU timing pushes),
  2. **10D Personality vectors (`z[10]`)** (verified via `interpret.py` pairwise TV & trait-lift `r`/`d`, protected from weight-decay collapse and trained with sharp-`z` diversity),
  3. **Map geometry** (`Pangaea` land expansion/siege vs `Continents` mixed ops vs `Archipelago` coastal/naval dominance),
  4. **Opponent strength / difficulty regime** (inferred strictly from fair observables via `regime_head` — aggressive expansion on Fair Prince vs defensive ranged walls, science-leeching trade routes, and coalition/timing counter-play on Emperor/Immortal/Deity).
- **100% Multi-Civ FFA:** All training and sealed evals are 6-civ FFA with City-States and Barbarians across `Pangaea`, `Continents`, and `Archipelago` (paired EVEN/ODD mirrors, identical seeds, full 200t).
- **Immutable Milestones:** NEVER overwrite `weights/milestones/*`. Archive every strictly superior certified model under a new immutable directory.
- **Local Install Protection:** NEVER modify `~/Library/Application Support/Sid Meier's Civilization 5/` unless the user explicitly asks. Stage release bundles in `weights/release_staging/`.
- **Hard `$0/hr` Cloud Teardown:** Immediately after every wave's eval downloads locally, delete temporary burst VMs, stop all remaining VMs across ALL zones, and verify `0 RUNNING` + `0 STOPPING` before closing.
- **Public Repo Hygiene:** Zero binaries (`.cvnn`, `.dylib`, `.pt`, `.cvtraj`, `build*/`, `work/`, `weights/**`) and zero personal paths, emails, IPs, or SSH keys in Git. Ship weights & compiled libraries via GitHub Releases with `SHA256SUMS.txt`.
