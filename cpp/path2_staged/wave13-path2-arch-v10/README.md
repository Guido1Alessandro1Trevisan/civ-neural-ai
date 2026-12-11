# wave13-path2-arch-v10

Binary `4d3c8879fae4`, built on v9 (`ea7ce6c8bdbb`). `CivFullControl{Core,Empire,Units}.h` differ from v9;
`v10_vs_v9_staged.diff` is the full change (68 added lines, 0 rules-audit hits).

- Adds `CIV5_FC_PATH2_SHADOW_LABEL=2` (`IsTeacherRecordMode()`): Teacher-Act + Record mode for exact
  matched Teacher-State Behavioral Cloning (`BC`) against `SHADOW_LABEL=1` Student-State `DAgger`.
  When `SHADOW_LABEL=2`, `MACRO=3` executes identically to `SHADOW_LABEL=0` and records every governed
  decision (`chosenIdx >= 0`) as an `is_teacher=True` frame into `.fct1` (copying/truncating a temporary
  candidate vector so gameplay `cands`/`chosenIdx` are untouched), while deferred decisions (`chosenIdx < 0`,
  e.g. `SUB_CITY_PURCHASE` HOLD and all ungoverned subsystems) continue to execute and record via
  `brain.SelectCandidate` (`is_teacher=False`).
- `SHADOW_LABEL=0` and `SHADOW_LABEL=1` are unchanged from v9.

Gate 0 passed (`runs/stage3_path2_arch_v10/gate0_summary.json`): live C++<->Py FP32 parity max abs diff
`<= 3e-6` across `L=64/96/128/192`, `cp_leak=0`, `v1_save_load_and_reseed.passed=true`, `MASK=0` vanilla
deterministic 3/3. Wave 13 lineage; do not copy over `cpp/policy/`.
