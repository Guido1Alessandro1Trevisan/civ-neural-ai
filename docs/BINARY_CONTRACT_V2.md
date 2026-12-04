# Binary Contract v2: `policy_v2.cvnn` & `traj_v2.cvtraj`

Shared byte-for-byte layout between C++ (`v2/cpp-policy/CivNeuralPolicyV2.h`) and Python (`v2/trainer/model_v2.py`, `v2/trainer/dataset_v2.py`). All values are **little-endian**.

## Constants
- `CVNN_MAGIC = 0x4E4E5643` (`"CVNN"`)
- `CVNN_VERSION = 2`
- `NUM_HOOKS = 7`:
  - `0 = CITY_PROD` (`CvCityStrategyAI::ChooseProduction`)
  - `1 = TECH` (`CvTechAI::ChooseNextTech`)
  - `2 = POLICY` (`CvPolicyAI::ChooseNextPolicy`)
  - `3 = MILITARY_NAVAL_OP` (`CvMilitaryAI::UpdateAttackTargets`)
  - `4 = WAR_DEC_PEACE` (`CvDiplomacyAI::DoUpdateMajorCivApproach` / `DoUpdatePeaceTreatyWillingness`)
  - `5 = SETTLE` (`CvPlayer::GetBestSettlePlot`)
  - `6 = TACTICAL_TEMPO` (`CvTacticalAI::ProcessDominanceZones` tactical posture)
- `NUM_CIVS = 48` (indices `0..47`, clamped for safety; Civ 5 has 43–45 majors)
- `D_CIV = 8` (learned per-civilization embedding, e.g. Venice, England, Shaka, Korea, Babylon)
- `D_Z = 10` (L1-normalized personality vector: `[aggression, science, naval, wide_expansion, diplomacy_gold, wonder_culture, backstab_opportunism, defensive_fortress, religion_faith, city_state_patronage]`)
- `D_M = 16` (persistent per-player Multi-Turn Plan Memory `m_t`, updated once/turn in `AI_doTurnPre`)
- `D_S = 48` (36 empire + civ-trait/UU-power-spike features + 12 local hook context features)
- `D_C = 24` (candidate action features)
- `D_H = 112` (hidden dim)
- `D_P = 56` (pairwise head hidden dim)
- `ATTN_HEADS = 4`, `ATTN_DIM = 32` (`d_head = 8`, shared Pre-RMSNorm Cross-Candidate Self-Attention with ReZero scalar `gamma_attn`)
- `MAX_CANDS = 16`

## 1. Weight File (`policy_v2.cvnn`)
Header (52 bytes, 13 x `uint32`):
`magic, version(2), num_hooks(7), num_civs(48), d_civ(8), d_z(10), d_m(16), d_s(48), d_c(24), d_h(112), d_p(56), attn_heads(4), attn_dim(32)`

Followed by contiguous `float32` arrays (row-major `W[out][in]`):
1. `beta` (`[NUM_HOOKS]`): residual scale per hook
2. `civ_emb` (`[NUM_CIVS, D_CIV]`): learned civ embedding lookup `e_civ = civ_emb[clamp(civ_id, 0, NUM_CIVS-1)]`
3. **Turn Plan Memory GRU** (`D_IN_M = 36 + D_Z + D_CIV + D_M = 70`, `36` = first 36 empire dims of `s`):
   - `W_mg` (`[D_M, 70]`), `b_mg` (`[D_M]`, init `-2.2` for 15–30 turn commitment horizon)
   - `W_mc` (`[D_M, 70]`), `b_mc` (`[D_M]`)
   - Update: `x_m = concat(s[0:36], z, e_civ, m_prev)`; `g = sigmoid(W_mg @ x_m + b_mg)`; `cand = tanh(W_mc @ x_m + b_mc)`; `m_new = (1 - g) * m_prev + g * cand`
4. **State + Memory + Civ Encoder** (`D_IN_S = D_S + D_M + D_CIV = 72`):
   - `W_s1` (`[D_H, 72]`), `b_s1` (`[D_H]`)
   - `W_film1` (`[2 * D_H, D_Z]`), `b_film1` (`[2 * D_H]`)
     - `h1 = silu((1 + tanh(f1[0:D_H])) * (W_s1 @ x_s + b_s1) + f1[D_H:2*D_H])`
   - `W_s2` (`[D_H, D_H]`), `b_s2` (`[D_H]`)
   - `W_film2` (`[2 * D_H, D_Z]`), `b_film2` (`[2 * D_H]`)
     - `h_s = h1 + silu((1 + tanh(f2[0:D_H])) * (W_s2 @ h1 + b_s2) + f2[D_H:2*D_H])`
5. **Shared Cross-Candidate Self-Attention (ReZero)**:
   - `attn_rms` (`[D_H]`): RMSNorm scale (`rms = sqrt(mean(h_c^2) + 1e-5)`)
   - `W_q` (`[ATTN_DIM, D_H]`), `W_k` (`[ATTN_DIM, D_H]`), `W_v` (`[ATTN_DIM, D_H]`), `W_o` (`[D_H, ATTN_DIM]`)
   - `gamma_attn` (`[1]`, init `0.0`): `h_c' = h_c + gamma_attn[0] * (Attn(RMSNorm(h_c)) @ W_o^T)`
6. **Per hook `h in 0..NUM_HOOKS-1`**:
   - `W_c[h]` (`[D_H, D_C]`), `b_c[h]` (`[D_H]`) -> `h_c = silu(W_c[h] @ c_i + b_c[h])`
   - Apply shared Cross-Candidate Self-Attention across valid candidates `0..K-1` -> `h_c'`
   - Pair input `x = concat(h_s, h_c', h_s * h_c')` (dim `3 * D_H = 336`)
   - `W_p[h]` (`[D_P, 3 * D_H]`), `b_p[h]` (`[D_P]`) -> `h_p = silu(W_p[h] @ x + b_p[h])`
   - `w_out[h]` (`[D_P]`), `b_out[h]` (`[1]`) -> `delta_i = dot(w_out[h], h_p) + b_out[h]`
7. Final logit: `base_i = log(max(raw_weight_i, 1.0))` (centered by subtracting max `base_i`), `logit_i = base_i + beta[h] * delta_i`.

## 2. Trajectory File (`traj_v2.cvtraj`)
Each record starts with a 24-byte header (`<IHBBBBBBff`):
- `uint32 magic` (`0x54524132` = `"TRA2"`)
- `uint16 turn`
- `uint8 player_id`
- `uint8 civ_id` (`0..47`)
- `uint8 hook_id` (`0..6`)
- `uint8 num_cands` (`1..16`)
- `uint8 chosen_idx` (`0..num_cands-1`)
- `uint8 reserved` (`0`)
- `float32 temp`
- `float32 log_prob`
Followed by `float32` payload:
- `z[D_Z]` (10 floats)
- `m[D_M]` (16 floats — the player's Plan Memory `m_t` at this decision)
- `s[D_S]` (48 floats)
- `base_scores[num_cands]` (`num_cands` floats)
- `cands[num_cands * D_C]` (`num_cands * 24` floats)
