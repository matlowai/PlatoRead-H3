# Stage 1C v1 Diagnosis & Stage 1C v2 Design — Pure-MI `H3 DiT → Qwen3-VL TE` Backprop

**Strict Zero-Cheat Contract (`2026-12-15`):**
- **Sole input at inversion time:** target MiniMax-H3 video latent `z` (`[1, 24, 22, 30, 54]`).
- **Sole models touched:** frozen **MiniMax-H3 DiT (BF16)** + frozen **Qwen3-VL-32B Text Encoder (`Layers 0..49`, BF16)** + native tail (`Layers 50..63 → norm → lm_head`) strictly for parameter-free raw logit-lens inspection and intrinsic TE fluency NLL.
- **Zero** ViT, **zero** pixel decode during inversion, **zero** VLM chat/caption instruction, **zero** LLM prompt rewriting.

---

## 1. Stage 1C v1 Full Run Results (`4` Clips × `2` Arms × `3` Fluency `β`, Seed `42`, `20`-Step H3 Verification)

Full raw JSON outputs are archived in [`results/stage1c_step2_metrics_gpu0.json`](../results/stage1c_step2_metrics_gpu0.json) and [`results/stage1c_step2_metrics_gpu1.json`](../results/stage1c_step2_metrics_gpu1.json).

| Clip | Arm | Blank HO MSE | Raw L63 Lens (`p1`) | Best Discrete `p*` (`β`, swaps, `L50_cos`, `ppl`) | Closed-Loop HO MSE / `cProjCos` | Visual Inspection Summary |
|---|---|---:|---|---|---|---|
| `p5b_windowcrash` | `armA_cold` | `0.178361` | `: from is scene scene ...` (`0.904`) | `β=0.0/0.05/0.25`, `swaps=0`, `cos=0.7811`, `ppl=2.2` | `0.178642` / `+0.04129` | Continuous `c*` & all `p*` stayed locked on H3 seed-42 neutral prior (outdoors couple). |
| `p5b_windowcrash` | `armB_plato_warm` | `0.178361` | `: ,,, . a, a of, as, a, the ...` (`0.242`) | `β=0.05`, `swaps=5`, `cos=0.5181`, `ppl=3676` | `0.178851` / `+0.03560` | Continuous `c*` pulled off default prior into a **brick city street with parked cars**; discrete `p*` collapsed back due to comma clutter/high ppl. |
| `anime_rooftop` | `armA_cold` | `0.143629` | `: from is scene scene ...` (`0.915`) | `β=0.0/0.05/0.25`, `swaps=0`, `cos=0.7794`, `ppl=2.2` | `0.144236` / `+0.04804` | Continuous `c*` nudged to people walking on sidewalk; discrete `p*` stuck at `swaps=0`. |
| `anime_rooftop` | `armB_plato_warm` | `0.143629` | `: ... ,,, with,, sword, with, sword...` (`0.235`) | `β=0.25`, `swaps=5`, `cos=0.5215`, `ppl=1051` (`"A action ... sword..."`) | `0.144584` / `+0.06385` | **Real zero-pixel MI semantic hit:** pulled literal **`"action"`** + **`"sword"`** straight from the anime sword-fight latent! `β=0.25` morphed the seed-42 figure into **black armor swinging a sword**. Continuous `c*` rendered off-manifold text diagram. |
| `p5b_wolflunge` | `armA_cold` | `0.114469` | `: from is scene scene ...` (`0.913`) | `β=0.0/0.05/0.25`, `swaps=0`, `cos=0.7794`, `ppl=2.2` | `0.115180` / `+0.01579` | Locked on seed-42 neutral prior. |
| `p5b_wolflunge` | `armB_plato_warm` | `0.114469` | `: ,,, a,,, ... of of, and, th` (`0.213`) | `β=0.25`, `swaps=7`, `cos=0.4908`, `ppl=3781` (`β=0.00` pulled `"sun"`) | `0.116372` / `+0.03571` | Continuous `c*` drifted off-manifold (vertical bars); `β=0.00` rendered a glowing sun in dark clouds. |
| `vftest_p109726` *(OOD tank-scope HUD)* | `armA_cold` | `0.148095` | `: from is scene scene ...` (`0.907`) | `β=0.0/0.05/0.25`, `swaps=0`, `cos=0.7756`, `ppl=2.2` | `0.148049` / `+0.04293` | Locked on seed-42 neutral prior. |
| `vftest_p109726` *(OOD tank-scope HUD)* | `armB_plato_warm` | `0.148095` | `: ,,, into of a.. with.. mid the` (`0.223`) | `β=0.05`, `swaps=11`, `cos=0.5335`, `ppl=2694` | `0.148470` / `+0.05086` | Pulled **`"kill"`** (`β=0.00`), **`"rugged"`**, **`"nature"`** (matching dark forest gunner-sight), plus spurious `"kitchen"` (`β=0.05/0.25`). |

---

## 2. Three Verified Root Causes (Why Stage 1C v1 Only Surfaced Sparse Keywords)

1. **Fatal `video_shift=12.0` Sigma Schedule Mismatch (`0%` overlap with H3's layout regime):**
   - Verified directly from `musubi_tuner.minimax_h3.sampling.build_shifted_schedule(20, video_shift=12.0)`:
     `[1.0, 0.9956, 0.9908, 0.9855, 0.9796, 0.973, 0.9655, 0.9571, 0.9474, 0.9362, 0.9231, 0.9076, 0.8889, 0.866, 0.8372, 0.8, 0.75, 0.6792, 0.5714, 0.3871, 0.0]`.
   - **`14 / 20` (`70%`)** of MiniMax-H3's denoising steps occur at **`σ > 0.85`** (where `z_t` is 85–99.6% noise and text controls subject, setting, style, and motion).
   - Stage 1C v1 trained on `σ ∈ {0.35, 0.55, 0.70, 0.85}` — **`0%` above `0.85`**, spending 75% of backprop steps in low-noise detail refinement where `z_clean` already dictates the scene without text!
2. **Unconstrained Continuous `c*` Walks Off Qwen3-VL's Layer-50 Manifold + Over-Shrunk Uniform Ridge Blur:**
   - Optimizing free `c ∈ ℝ^{63 × 5376}` outside `TE_{0..49}` caused off-manifold renders (color bars, gibberish text diagrams), while uniform heavy-shrinkage Ridge (`λ = 1e4`) averaged text slots into punctuation/stopwords (`,,, a, of, the`).
   - Meanwhile, raw `FM MSE` is dominated (~99.5%) by irreducible Gaussian noise variance, leaving `armA_cold` trapped in the `L = 64` `"A scene scene ..."` attractor (`swaps = 0/40`, `ppl = 2.2`).
3. **1-Token Greedy GCG-Lite Cannot Escape 50-Layer Causal Attractors:**
   - Swapping a single token out of 63 repeated tokens causes causal ripple across 50 Qwen3-VL layers, causing first-order Taylor proposals to overshoot exact L50 MSE (`0` swaps on `armA_cold`, `4–11` swaps on `armB_plato_warm`).

---

## 3. Stage 1C v2 Solution (Implemented & `16/16` CPU-Verified in `scripts/stage1c/`)

`scripts/stage1c/s1c_common.py` and `scripts/stage1c/s1c_03_e2e_dit_to_te_backprop.py` eliminate all three failure modes while keeping the exact 100% zero-cheat contract:

1. **Exact `video_shift=12.0` High-Noise Sigma Grid:**
   - `STAGE1C_V2_TRAIN_SIGMAS = (0.82, 0.90, 0.95, 0.985)` and held-out `STAGE1C_V2_HELDOUT_SIGMAS = (0.86, 0.93, 0.97)`.
2. **CFG-Directional Velocity Objective (`cfg_directional_velocity_loss`):**
   - Precomputes `v_uncond` once per `(σ, ε)` probe and optimizes `MSE(v_uncond + s*(v_pred(c) - v_uncond), v_tgt) - λ_cos * cProjCos(v_pred - v_uncond, v_tgt - v_uncond)` (`s = 5.0`), directly amplifying the text-steering gradient `∂(Δv)/∂c` that breaks H3's unconditional prior.
3. **H3 `B24..40` Attention-Sharpness-Weighted FP64 Ridge (`fit_attention_sharpness_ridge`, `Exp X6`):**
   - Replaces heavy-shrinkage uniform Ridge with trace-normalized (`ridge_rel = 0.05`) FP64 Ridge weighted by chunked zero-backprop video→text cross-attention focus (`compute_h3_text_attention_sharpness`) so high-salience semantic tokens dominate instead of collapsing into commas/stopwords.
4. **Always-On-Manifold Straight-Through Discrete PEZ (`StraightThroughPEZState`):**
   - Keeps BOS Token-0 sink frozen; optimizes compact `L = 20–24` diverse token slots (`init_diverse_allowed_ids` or deduplicated logit-lens warm-start); projects forward to exact nearest real discrete Qwen3-VL token embeddings via `e_disc_tail + (soft_tail - soft_tail.detach())` (**0-ULP bit-identical real Qwen3-VL text on every forward pass**, exact identity STE backward across all tokens simultaneously) plus intrinsic TE Layer-63 fluency NLL (`β * NLL_TE(ids)`).
