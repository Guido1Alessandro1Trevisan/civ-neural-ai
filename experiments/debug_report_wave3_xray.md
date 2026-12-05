# Offline Checkpoint X-Ray — `weights/w3_harvest`
_Generated 2026-12-04 15:17:03 | Runtime: **1.28s** | Arms: **4** | Traj: `test_v4_2L.cvtraj` (1679/1679 multi-cand, ENT1=389 snaps)_

## 1. Red Flags & Alerts
- **[PINNED_LOW]** `armA_v3_cal/major/H4(WAR_DEC_PCE)` — beta=0.5005
- **[PINNED_LOW]** `armA_v3_cal/major/H6(TACT_TEMPO)` — beta=0.5010
- **[PINNED_HIGH]** `armA_v3_cal/civics/CFH0_PANTHEON` — beta=0.7995
- **[PINNED_LOW]** `armB_mlp0_cal/major/H4(WAR_DEC_PCE)` — beta=0.5008
- **[PINNED_LOW]** `armB_mlp0_cal/major/H6(TACT_TEMPO)` — beta=0.5004
- **[PINNED_HIGH]** `armB_mlp0_cal/civics/CFH0_PANTHEON` — beta=0.7975
- **[DEAD_ENTITY_BRANCH]** `armB_mlp0_cal/major` — overall action_flip%=1.25% < 2.0% (mean|dL|=0.0690)
- **[PINNED_LOW]** `armC_tf2_s1/major/H4(WAR_DEC_PCE)` — beta=0.5007
- **[PINNED_LOW]** `armC_tf2_s1/major/H6(TACT_TEMPO)` — beta=0.5013
- **[DEAD_ENTITY_BRANCH]** `armC_tf2_s1/major` — overall action_flip%=1.73% < 2.0% (mean|dL|=0.0524)
- **[PINNED_LOW]** `armD_tf2_s2/major/H4(WAR_DEC_PCE)` — beta=0.5003
- **[PINNED_LOW]** `armD_tf2_s2/major/H6(TACT_TEMPO)` — beta=0.5016
- **[PINNED_HIGH]** `armD_tf2_s2/civics/CFH0_PANTHEON` — beta=0.7996
- **[DEAD_ENTITY_BRANCH]** `armD_tf2_s2/major` — overall action_flip%=0.89% < 2.0% (mean|dL|=0.0663)

## 2. Header & Weight Health
| Arm           | Magic |     Bytes | H | d_e | L | Flags       |  g_attn |    g_ce | max|W_ent| | max|w_dist| | NaN | Specialists (size / d_strat)                |
| ------------- | ----- | --------: | --: | --: | --: | ----------- | ------: | ------: | ---------: | ----------: | --- | ------------------------------------------- |
| armA_v3_cal   | CVN3  | 4,279,484 | 7 |   - | - | -           | +0.0403 |       - |          - |           - | OK  | ta:102k/ds0 dp:82k/ds0 cf:60k cs:58k br:36k |
| armB_mlp0_cal | CVN4  | 5,342,432 | 7 | 128 | 0 | 0           | +0.0566 | +0.0025 |     0.0142 |           - | OK  | ta:102k/ds0 dp:82k/ds0 cf:60k cs:58k br:36k |
| armC_tf2_s1   | CVN4  | 6,398,208 | 7 | 128 | 2 | 3(SB+GTrXL) | +0.0557 | +0.0030 |     0.0124 |      0.0005 | OK  | ta:102k/ds0 dp:82k/ds0 cf:60k cs:58k br:36k |
| armD_tf2_s2   | CVN4  | 6,398,208 | 7 | 128 | 2 | 3(SB+GTrXL) | +0.0452 | -0.0051 |     0.0109 |      0.0003 | OK  | ta:102k/ds0 dp:82k/ds0 cf:60k cs:58k br:36k |

## 3. Per-Hook `beta` & Weight Norm Matrix (`H0..H7`)
| Hook           | armA_v3_cal                            | armB_mlp0_cal                          | armC_tf2_s1                            | armD_tf2_s2                            |
| -------------- | -------------------------------------- | -------------------------------------- | -------------------------------------- | -------------------------------------- |
| H0 CITY_PROD   | b=0.647 Wc=5.36 wo=0.80                | b=0.643 Wc=5.34 wo=0.79                | b=0.637 Wc=5.32 wo=0.78                | b=0.646 Wc=5.31 wo=0.79                |
| H1 TECH        | b=0.802 Wc=21.61 wo=0.89               | b=0.791 Wc=21.63 wo=0.88               | b=0.790 Wc=21.60 wo=0.87               | b=0.793 Wc=21.61 wo=0.87               |
| H2 POLICY      | b=0.658 Wc=21.30 wo=0.69               | b=0.670 Wc=21.33 wo=0.71               | b=0.659 Wc=21.32 wo=0.69               | b=0.664 Wc=21.29 wo=0.70               |
| H3 MIL_NAV_OP  | b=0.565 Wc=21.37 wo=0.82               | b=0.570 Wc=21.37 wo=0.83               | b=0.562 Wc=21.38 wo=0.82               | b=0.552 Wc=21.39 wo=0.82               |
| H4 WAR_DEC_PCE | b=0.501 Wc=4.61 wo=0.48 **PINNED_LOW** | b=0.501 Wc=4.59 wo=0.48 **PINNED_LOW** | b=0.501 Wc=4.59 wo=0.47 **PINNED_LOW** | b=0.500 Wc=4.57 wo=0.48 **PINNED_LOW** |
| H5 SETTLE      | b=0.793 Wc=21.05 wo=0.70               | b=0.788 Wc=21.05 wo=0.70               | b=0.790 Wc=21.05 wo=0.70               | b=0.791 Wc=21.05 wo=0.69               |
| H6 TACT_TEMPO  | b=0.501 Wc=4.23 wo=0.34 **PINNED_LOW** | b=0.500 Wc=4.23 wo=0.32 **PINNED_LOW** | b=0.501 Wc=4.25 wo=0.32 **PINNED_LOW** | b=0.502 Wc=4.24 wo=0.34 **PINNED_LOW** |

### Specialist `beta` & Pinning Audit
| Arm           | Tactical (<=0.79)   | Diplo (<=0.79) | Civics (<=0.79) | CS (0.51..1.48) | Barb (0.51..1.48) |
| ------------- | ------------------- | -------------- | --------------- | --------------- | ----------------- |
| armA_v3_cal   | 0.45/0.39/0.31/0.57 | 0.60/0.53/0.47 | 0.80!/0.73      | 1.13/0.70       | 0.98              |
| armB_mlp0_cal | 0.45/0.39/0.32/0.59 | 0.58/0.54/0.44 | 0.80!/0.70      | 1.12/0.70       | 0.98              |
| armC_tf2_s1   | 0.44/0.38/0.34/0.57 | 0.60/0.55/0.46 | 0.77/0.77       | 1.16/0.70       | 0.98              |
| armD_tf2_s2   | 0.45/0.39/0.32/0.57 | 0.60/0.53/0.45 | 0.80!/0.75      | 1.14/0.70       | 0.98              |

## 4. Per-Hook Causal Entity Ablation & Residual Authority
### Overall Summary
| Arm           |    N | mean|dL| | max|dL| | flip% | std(base) | std(b*d) | ratio | override% | swamped% |
| ------------- | ---: | -------: | ------: | ----: | --------: | -------: | ----: | --------: | -------: |
| armA_v3_cal   | 1679 |        - |       - |     - |     0.560 |    1.112 |  1.99 |     86.9% |     5.8% |
| armB_mlp0_cal | 1679 |   0.0690 |  1.5108 |  1.3% |     0.560 |    1.028 |  1.84 |     87.2% |     6.0% |
| armC_tf2_s1   | 1679 |   0.0524 |  1.1737 |  1.7% |     0.560 |    1.012 |  1.81 |     87.1% |     5.5% |
| armD_tf2_s2   | 1679 |   0.0663 |  1.0946 |  0.9% |     0.560 |    1.047 |  1.87 |     87.0% |     5.4% |

### Per-Hook Breakdown (`H0..H7`)
| Arm           | Hook           |   N | mean|dL| | max|dL| | flip% | std(base) | std(b*d) | override% | swamped% |
| ------------- | -------------- | --: | -------: | ------: | ----: | --------: | -------: | --------: | -------: |
| armA_v3_cal   | H0 CITY_PROD   |  93 |        - |       - |     - |     1.025 |    3.354 |     74.2% |    11.8% |
| armA_v3_cal   | H1 TECH        |  78 |        - |       - |     - |     0.568 |    2.513 |     56.4% |    10.3% |
| armA_v3_cal   | H2 POLICY      |  29 |        - |       - |     - |     0.289 |    1.629 |     96.6% |     0.0% |
| armA_v3_cal   | H3 MIL_NAV_OP  | 203 |        - |       - |     - |     0.197 |    0.184 |     23.2% |    38.4% |
| armA_v3_cal   | H4 WAR_DEC_PCE | 933 |        - |       - |     - |     0.599 |    0.749 |     99.9% |     0.1% |
| armA_v3_cal   | H5 SETTLE      | 343 |        - |       - |     - |     0.562 |    1.679 |     98.8% |     0.0% |
| armB_mlp0_cal | H0 CITY_PROD   |  93 |   0.2582 |  1.5108 |  4.3% |     1.025 |    3.011 |     72.0% |    12.9% |
| armB_mlp0_cal | H1 TECH        |  78 |   0.1802 |  1.2282 |  3.8% |     0.568 |    1.562 |     61.5% |     6.4% |
| armB_mlp0_cal | H2 POLICY      |  29 |   0.2847 |  0.9828 |  0.0% |     0.289 |    1.284 |     93.1% |     3.4% |
| armB_mlp0_cal | H3 MIL_NAV_OP  | 203 |   0.0733 |  0.2659 |  3.0% |     0.197 |    0.205 |     26.6% |    38.9% |
| armB_mlp0_cal | H4 WAR_DEC_PCE | 933 |   0.0232 |  0.1293 |  0.9% |     0.599 |    0.737 |     99.6% |     0.4% |
| armB_mlp0_cal | H5 SETTLE      | 343 |   0.0870 |  0.3639 |  0.0% |     0.562 |    1.628 |     98.8% |     0.0% |
| armC_tf2_s1   | H0 CITY_PROD   |  93 |   0.1359 |  0.8687 |  4.3% |     1.025 |    2.995 |     69.9% |    14.0% |
| armC_tf2_s1   | H1 TECH        |  78 |   0.1767 |  1.1737 |  5.1% |     0.568 |    1.930 |     64.1% |     6.4% |
| armC_tf2_s1   | H2 POLICY      |  29 |   0.1804 |  0.6780 |  0.0% |     0.289 |    0.911 |     82.8% |     3.4% |
| armC_tf2_s1   | H3 MIL_NAV_OP  | 203 |   0.0822 |  0.4095 |  1.5% |     0.197 |    0.224 |     28.1% |    33.5% |
| armC_tf2_s1   | H4 WAR_DEC_PCE | 933 |   0.0195 |  0.1192 |  1.6% |     0.599 |    0.729 |     99.4% |     0.6% |
| armC_tf2_s1   | H5 SETTLE      | 343 |   0.0655 |  0.3068 |  0.9% |     0.562 |    1.512 |     98.8% |     0.0% |
| armD_tf2_s2   | H0 CITY_PROD   |  93 |   0.1997 |  1.0946 |  5.4% |     1.025 |    3.508 |     74.2% |    11.8% |
| armD_tf2_s2   | H1 TECH        |  78 |   0.1439 |  0.6917 |  3.8% |     0.568 |    1.937 |     61.5% |     9.0% |
| armD_tf2_s2   | H2 POLICY      |  29 |   0.1834 |  0.6914 |  0.0% |     0.289 |    1.175 |     89.7% |     0.0% |
| armD_tf2_s2   | H3 MIL_NAV_OP  | 203 |   0.0496 |  0.1952 |  0.5% |     0.197 |    0.225 |     26.6% |    31.5% |
| armD_tf2_s2   | H4 WAR_DEC_PCE | 933 |   0.0197 |  0.1042 |  0.6% |     0.599 |    0.756 |     99.1% |     0.9% |
| armD_tf2_s2   | H5 SETTLE      | 343 |   0.0989 |  0.4045 |  0.0% |     0.562 |    1.446 |     98.8% |     0.0% |

## 5. Training Log Curve Summary (`start -> mid -> end`)
| Arm           | Upds | Step(s) | ev_w             | ev_s             | kl_f                | kl_e                   | aux                    | hard_wr             | Rung              | Specs (T/D/C/CS/B) |
| ------------- | ---: | ------: | ---------------- | ---------------- | ------------------- | ---------------------- | ---------------------- | ------------------- | ----------------- | ------------------ |
| armA_v3_cal   |   68 |    13.8 | 0.89->0.94->0.89 | 0.82->0.87->0.78 | 0.001->0.042->0.042 | 0.0011->0.0044->0.0025 | 0.0186->0.0119->0.0117 | 0.375->0.219->0.438 | KING:100->KING:25 | 66/71/71/67/67     |
| armB_mlp0_cal |   71 |    17.2 | 0.84->0.91->0.92 | 0.90->0.80->0.76 | 0.003->0.072->0.089 | 0.0027->0.0040->0.0007 | 0.0188->0.0122->0.0117 | 0.435->0.125->0.359 | KING:100->KING:50 | 68/74/74/69/70     |
| armC_tf2_s1   |   63 |    20.0 | 0.92->0.92->0.91 | 0.78->0.87->0.80 | 0.002->0.081->0.088 | 0.0021->0.0019->0.0010 | 0.0183->0.0128->0.0127 | 0.277->0.094->0.406 | KING:100->KING:25 | 60/65/66/61/62     |
| armD_tf2_s2   |   61 |    20.2 | 0.81->0.95->0.90 | 0.84->0.82->0.75 | 0.002->0.045->0.063 | 0.0024->0.0017->0.0005 | 0.0198->0.0137->0.0118 | 0.161->0.250->0.359 | KING:100->KING:50 | 60/64/64/60/60     |
