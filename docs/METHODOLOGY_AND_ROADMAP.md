# PlatoRead-H3 — Methodology & Future Directions Roadmap

**Core Anchor (`2026-12-17`):** **MiniMax-H3 is the production video+audio backbone.** Every interpretability probe, cross-model bridge, and external physics world model below exists either to read MiniMax-H3's native conditioning space cleanly or to inject modular world-reasoning and physical-dynamics capabilities **into MiniMax-H3** without degrading its native production quality.

---

## 1. Scientific Arc: Stage 1A → Stage 1B → Stage 1C

### Stage 1A — Discovery of H3's `txt_readout` Reverse Q-Former & `32×32` Grid Identity
- Feeding a dummy 8-token text prompt alongside a clean MiniMax-H3 video latent (`σ = 0.001`) causes H3's single-stream attention blocks to pack video semantics directly into the text slots — peaking sharply at **Blocks 30–35** (`LOOCV cCos = +0.529`, `100%` anime-vs-live separation, `3–5×` above raw VAE) before falling to chance at **Block 40**.
- Because MiniMax-H3's DiT spatial patch stride (`16×` Video VAE × `2×2` DiT patch = **`32×32` px/token**) matches `Qwen3-VL-32B`'s merged vision patch grid (`16×` ViT × `2×2` merger = **`32×32` px/token**) 1-to-1, 20 training clips (`24,300` aligned patches) suffice to fit a closed-form linear readout in ~34 s with zero gradient descent.

### Stage 1B — Multi-Domain Scaling (`N = 20 → 420`) & Honest OOD Calibration Limits
- Scaling exact shifted-mean FP64 Ridge across **420 strictly scene-disjoint videos (`510,300` patches)** and fusing **`[Block 30, Block 35]`** delivered a steep, non-saturating scaling law (`diverse20 R²`: `+0.0651 → +0.1757`, `cCos`: `0.2822 → 0.4212`; `3.92×` over raw VAE; `<0.0003` drift under 2% simulated quantization noise).
- On native H3 held-out clips (`heldout_pilot5`), zero-pixel `Stage 1B + cProjCos` reranking beat the 20-video pilot **`5/5`**, beat raw VAE **`4/5`**, and hit **`98.3%`** of the real-pixel ViT Oracle's `cProjCos` (`+0.1498` vs `+0.1523`).
- **Crucial Scientific Boundary:** On out-of-distribution real-world camera footage (`ood_gopro3`, `heldout_diverse20`), denoiser `cProjCos` scored generic vague hallucinations above even the real-pixel ViT Oracle (`+0.1209` vs `+0.0918`), because real camera latents sit slightly off H3's native velocity manifold.

### Stage 1C — Pure-MI Direct `H3 DiT → Qwen3-VL TE` Backpropagation
- Removes all ViT training targets, chat-caption decoding, and domain-bound Ridge bottlenecks completely: optimizes **discrete Qwen3-VL token IDs directly through frozen MiniMax-H3 DiT BF16 → frozen Qwen3-VL TE (`49 → 0`)**.
- **Stage 1C v2** (implemented & `16/16` CPU-verified in `scripts/stage1c/`) combines:
  1. `video_shift=12.0` high-noise sigma grid (`σ ∈ {0.82, 0.90, 0.95, 0.985}`),
  2. CFG-directional velocity + `cProjCos` objective (`s = 5.0`),
  3. **H3 `B24..40` Attention-Sharpness-Weighted FP64 Ridge (`Exp X6`)** (`ridge_rel = 0.05`, weighting each text slot by chunked zero-backprop video→text focus to eliminate uniform-Ridge blur),
  4. **Straight-Through Discrete PEZ (`StraightThroughPEZState`)** with exact 0-ULP discrete forward passes and frozen BOS Token-0 sink.

---

## 2. Convergence With Basin Geometry & `TARA-H3` (`Exp T1–T4`, Companion Space `MATLOWAI/turbo-shrink`)

Our companion MiniMax-H3 mechanistic studies (published live at [`MATLOWAI/turbo-shrink`](https://huggingface.co/spaces/MATLOWAI/turbo-shrink)) revealed four structural laws that directly govern how to inject *new* capabilities (reasoning, audio, FEA physics) into MiniMax-H3 without corrupting its attention routing:

1. **Late-Block `V`-Only Subspace Law (`Exp T1A` & `T1B`):**
   - In MiniMax-H3 `Blocks 24..49`, keeping `Q/K` projections full-rank while compressing or steering **only `V [14336:21504]` + `out_proj` + `MLP`** beat full-`QKV` edits by **`+7.27 dB` PSNR (`25.48 → 32.75 dB`)** and **`+9.14 dB` Audio SI-SNR (`+4.72 → +13.86 dB`, `r = 0.980`)** on `portrait_expr` (`+3.67 dB` on `action_duel`), and cut macro close-up `RGB_drift` **`2.2×`** (`+2.80 dB`).
   - *Design rule:* **`Q/K` is H3's spatial/temporal RoPE router — freeze it; `V + out_proj + MLP` in `B24..49` is H3's safe semantic/physical injection bay.**
2. **Analysis-Only (`no_grad`) Closed-Loop `x0_pred` Feedback (`Exp T2`):**
   - Measuring `<0.5 ms` pure-latent `x0_pred` velocity/jerk diagnostics on step `n` and adjusting clean DiT attention levers on step `n+1` (zero gradient injection into `x0_pred`) adds `0.00s` overhead while neutralizing catastrophic drift (`RGB_drift 38–56 → 3.9–5.9`, Audio `+11.59 dB`).
3. **Pure-Latent Backdrop Isolation (`Exp T3`) & CodecOPSD Reference Token Drop (`Exp T4`):**
   - Dropping `50–65%` of non-I-frame reference tokens reaches **`40.34 dB` (`1.44×` faster)** / **`34.17 dB` (`1.64×` faster)** while preserving latent frame `0` as a temporal anchor.

---

## 3. Future Directions (Ranked Research Roadmap)

### Rank #1 — Stage 1C v2 Dual-GPU Benchmark on MiniMax-H3
- Run `scripts/stage1c/s1c_03_e2e_dit_to_te_backprop.py` across `p5b_windowcrash`, `anime_rooftop`, `p5b_wolflunge`, and `vftest_p109726` comparing cold-start Straight-Through PEZ vs. `Exp X6` attention-sharpness Ridge warm-start PEZ, evaluated via held-out `{0.86, 0.93, 0.97}` CFG velocity + 20-step closed-loop MiniMax-H3 visual re-renders.

### Rank #2 — Bidirectional `Qwen4-35B-A3B ↔ MiniMax-H3` ("Chimera-World")
MiniMax-H3 currently spends `~64 GiB` BF16 running a static, non-reasoning `Qwen3-VL-32B (0..49)` prompt encoder. Replacing or augmenting that static bridge with `Qwen4-35B-A3B` (`3B`-active MoE, `~22 GiB` NVFP4, 30 recurrent GDN layers + 10 sparse attention layers, Layer-2 PLE N-grams, and persistent `.kvb` memory bricks via `matlowai/kvdeck`) unlocks:
- **Level 1 (`Qwen4 → H3` Conditioning Bridge):** `Exp X6` sharpness-Ridge warm-start + short E2E KL linear projector (`2048 → 5376`, `gate = 0` exact preservation of native `Qwen3-VL`) enabling persistent multi-shot world state (`.kvb` scripts, character sheets, floorplans), pre-render `<think>` physical-causality planning, and exact-hash constant lookups.
- **Level 2 (`H3 → Qwen4` Spatiotemporal Visual Cortex):** Linearly graft `MiniMax-H3 [B30, B35]` spatiotemporal features into `Qwen4-35B-A3B`'s 10 sparse attention layers (30 GDN layers untouched, `0.000000` Base-KV KL at `gate = 0`) — giving a reasoning LLM direct latent spatiotemporal sight with zero pixel decode and zero ViT.
- **Level 3 (`H3-Duplex-JEPA` Mid-Denoising Trajectory Critic):** Combine `Exp T2` `<1 ms` `no_grad` step-`n → n+1` feedback with a lightweight latent Violation-of-Expectation (VoE) surprise sensor over `σ ∈ [0.85, 0.98]` to catch gravity flips, object teleportation, or clipping during global layout formation.

### Rank #3 — Modular FEA Fluid & Contact Physics Cartridges for MiniMax-H3
Instead of brute-force fine-tuning MiniMax-H3 on flat-shaded physics renders (which destroys photorealistic aesthetics and causes catastrophic forgetting), isolate compact, toggleable physical-law cartridges:
1. **Paired Counterfactual Simulation (`Fork-JEPA`):** Render pairs from identical FEA/fluid simulation resets changing *one* physical parameter (viscosity, stiffness, gravity, surface tension) so visual nuisance cancels out.
2. **Photorealistic Sim-to-Real Teacher Bridge (Zero Aesthetic Collapse):**
   - Pipe raw FEA counterfactuals through **`NVIDIA Cosmos3-Nano-Sim-Transfer`** (OpenMDW-1.1) and pair with fast open-weight physical-scenario teachers (**`IFM/FastPAN2`**, Apache 2.0, `Physics-IQ ~48.24` / `RBench ~56.97`) + offline **`Cosmos-Reason2-2B`** plausibility scoring, then encode photorealistic paired trajectories into **MiniMax-H3's Video VAE**.
3. **Surgical Subspace Isolation (`V`-Only `B24..49`, Rank-4, Null-Space Orthogonal Projection):**
   - Confine physics updates to MiniMax-H3's `B24..49` `V + out_proj + MLP` bay (`Q/K` frozen per `Exp T1A`), project gradients onto `(I - U_base U_base^T) g` to preserve general aesthetics, and compress via `DeTangle` spectral SVD (`r = 32 → 4`).
4. **`MoP` vs. `MoE` Composition & `α = 0` Surprise Gating:**
   - Compose additive orthogonal forces (gravity + wind + drag) via zero-init detangled residual gates; route competing physical regimes (shatter vs. bounce vs. splash) via hard top-1 switching; keep cartridges at `α = 0` (`0.000000` harm on general video) until a high-noise latent surprise spike engages them.

### Rank #4 — Zero-Training Physics Subspace X-Ray & `VSA2` Sparse Attention Port
- Run CPU-only `DeTangle` SVD audits on open physics-RL / Physics-DPO video checkpoints (`PhyWorld`, `PhysRVG`) to empirically measure what block depth, `Q/K` vs `V/MLP` split, and singular-value power law real DiT physics occupies *before* spending GPU hours on FEA training.
- Benchmark `IFM/FastPAN2`'s Apache 2.0 **`VSA2`** (`90%` 3D-tile sparse block attention) on **MiniMax-H3** alongside `Spark-Attn`, `Sol-Attn`, and `LiteCa`.
