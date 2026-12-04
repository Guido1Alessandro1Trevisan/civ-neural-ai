# Deep RL Literature Review & Experimental Design for Civ V Neural Policy

Synthesis of 2023–2026 RL literature mapped directly to `cpp-policy/CivNeuralPolicy.h`, `trainer/model.py`, `trainer/train_ddp.py`, and `trainer/monitor.py`.

## 1. Quality-Gated Style-Conditioned RL
- **MoDA (*Forty Shades of Blue*, Yuan et al., 2026):** Quality-Gated Diversity Reward — gate positive style advantage `adv_shape` by win-quality `sigmoid((R_win - tau_t) / kappa)` with a hard no-flip guard so civs never throw games to farm personality shaping.
- **QDAC (Grillotti et al., ICML 2024):** Separate Quality Critic (`V_win`) and Behavior Critic (`V_shape`) with independent per-hook standardization.
- **UBCL (2026):** Continuous $N$-D behavior conditioning with uniform simplex + anchor sampling for smooth hybrid interpolation.
- **PSRO / AlphaStar League (PFSP):** Match active policy against Main + Historical League snapshots weighted by `(1 - p_win)^p` + `r3-base` anchor floor.
- **Cicero / DiL-piKL:** Residual re-ranking + KL regularization to BC anchor prevents degenerate bot conventions.

## 2. Candidate Architectures to Ablate
- **Arch A:** Decoupled FiLM Residual MLP (`D_H=128, D_P=64`, ~113K inference floats).
- **Arch B:** FiLM + Cross-Candidate Self-Attention (`n_heads=4, d_attn=32`, ReZero `gamma_attn=0` init, ~50K inference floats).
- **Arch C:** Arch B + 16-Float Persistent Multi-Turn Plan Memory (`b_g=-2.5` for 15–30 turn commitment).

## 3. Principled Plateau & Early-Stopping Criteria
Never stop on raw PPO loss in non-stationary self-play. Stop only on:
1. **Paired-Seed GSPRT** (`p0=0.50, p1=0.55`, bounds `±2.944`) over paired EVEN/ODD H2H games.
2. **Joint Plateau (`STOP_PLATEAU`, after `iter >= 15`)**: Rolling 5-eval H2H ELO 90% CI upper slope `< +2.0 ELO/iter` AND `EV_pre` range `< 0.015` (with mean `> 0.25`) AND `ASI` delta `< 0.008`.
3. **ASHA Rungs** ranked by `ELO_H2H + 25.0 * min(ASI, 0.40)`.
