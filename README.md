# PlatoRead-H3

**Zero-Pixel Video-Latent-to-Prompt Recovery & Mechanistic Interpretability for MiniMax-H3**

[![ComfyUI Nodes](https://img.shields.io/badge/ComfyUI-matlowai%2FComfyUI--PlatoRead-orange)](https://github.com/matlowai/ComfyUI-PlatoRead)
[![HF Weights](https://img.shields.io/badge/🤗%20Bridge%20Weights-MATLOWAI%2FPlatoRead--H3-yellow)](https://huggingface.co/MATLOWAI/PlatoRead-H3)
[![Interactive HF Space](https://img.shields.io/badge/🤗%20Interactive%20Demo-MATLOWAI%2FPlatoRead-blue)](https://huggingface.co/spaces/MATLOWAI/PlatoRead)
[![Companion Basin Space](https://img.shields.io/badge/🤗%20Companion%20Lab-MATLOWAI%2Fturbo--shrink-purple)](https://huggingface.co/spaces/MATLOWAI/turbo-shrink)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

> **Want to run PlatoRead directly inside ComfyUI (`Video / LATENT -> Native [Shot 1] Prompt`, zero extra pip deps)?**  
> 👉 Custom Nodes: **[`matlowai/ComfyUI-PlatoRead`](https://github.com/matlowai/ComfyUI-PlatoRead)** · Pretrained FP16 Bridge Weights: **[`MATLOWAI/PlatoRead-H3`](https://huggingface.co/MATLOWAI/PlatoRead-H3)** · Build Chronicle & Compute-Tiered Scaling Playbook: **[`docs/ROADMAP_AND_SCALING_PLAYBOOK.md`](docs/ROADMAP_AND_SCALING_PLAYBOOK.md)**

> **Interactive Visual Showcase (side-by-side Input vs. Output videos + 2s pauseable prompt cards, synced 3-way players, contact strips, scaling charts, and verbatim untruncated prompts):**  
> 👉 **[`https://huggingface.co/spaces/MATLOWAI/PlatoRead`](https://huggingface.co/spaces/MATLOWAI/PlatoRead)**

> **Untruncated v2 Verified (`2026-12-17`, BF16 `Qwen3-VL-32B`, `max_new_tokens = 1024`):**  
> All **`128 / 128`** decodes across the `16` held-out clips terminated naturally on `<|im_end|>` EOS (**`MeanGen = 278.49`**, **`MaxGen = 418`**, **`Cutoffs = 0`**, **`Loops = 0`**). Zero pixels, zero ViT, zero LLM rewriting.

---

## What Is PlatoRead?

We hand an input video directly to **MiniMax-H3's video DiT** (`[24, T, H, W]` latent only — **zero pixels decoded**, **zero ViT vision tower**, **zero VLM chat-captioning of source frames**, and **zero LLM prompt rewriting**), read out MiniMax-H3's internal **Blocks 30 + 35** via the **PlatoRead** bridge to recover the native text prompt, and then pass that plain text prompt right back into **MiniMax-H3's Text Encoder (TE)** to regenerate the video from scratch:

```text
1. Input Video ─▶ 2. MiniMax-H3 DiT (Blocks 30+35) ─▶ 3. PlatoRead Bridge ─▶ 4. Recovered Prompt ─▶ 5. H3 Text Encoder (TE) ─▶ 6. Re-Rendered H3 Video
```

**PlatoRead** documents our three-stage mechanistic progression on **MiniMax-H3** (and why each step led to the next):

1. **Stage 1A — Pilot `txt_readout` & `32×32` Spacetime Patch Bridge (`N = 20` videos, `24,300` patches):**
   - Discovered that feeding an 8-token dummy prompt alongside a clean H3 video latent (`σ = 0.001`) turns H3's single-stream text slots into a **zero-training Reverse Q-Former**, peaking sharply at **Blocks 30–35** (`cCos = +0.529`, **`100%` anime-vs-live separation**, `3–5×` above raw VAE) before dropping to chance at **Block 40**.
   - Exploited an exact **1-to-1 `32×32` px/token grid identity** between H3 DiT patches (`16×` VAE × `2×2` DiT patch) and `Qwen3-VL-32B`'s merged grid (`16×` ViT × `2×2` merger) to fit closed-form linear maps (`5376 → 5120`) in ~34 s with zero gradient descent.
2. **Stage 1B — Multi-Domain Linear Scaling (`N = 20 → 420` videos, `510,300` patches) + `cProjCos` Calibration:**
   - Scaling exact shifted-mean FP64 Ridge across **420 scene-disjoint videos** and fusing H3's semantic peak **`[Block 30, Block 35]`** lifted unseen `diverse20` `R²` **`2.46×`** (`+0.0714 → +0.1757`, `cCos = 0.4212`; `3.92×` over `raw_vae`) with **<0.0003** drift under 2% simulated quantization noise.
   - On the 5 native H3 held-out clips (`heldout_pilot5`), zero-pixel `Stage 1B + cProjCos` reranking beat the 20-video pilot **`5/5`**, beat raw VAE **`4/5`**, and reached **`+0.1498` vs `+0.1523` `cProjCos`** (**`98.3%`** of the real-pixel ViT Oracle!).
   - **Honest OOD Discovery:** On out-of-distribution real-camera footage (`ood_gopro3` & `heldout_diverse20`), denoiser `cProjCos` scored vague hallucinations higher than even the real-pixel ViT Oracle (`+0.1209` vs `+0.0918`) — exposing the limits of domain-bound linear bridges and motivating direct gradient inversion.
3. **Stage 1C — Pure-MI Direct `H3 DiT → Qwen3-VL TE` Backpropagation (Active Frontier):**
   - **Strict Zero-Cheat Contract:** Sole input = video latent `z`. Sole models touched = frozen `MiniMax-H3 DiT BF16` + frozen `Qwen3-VL-32B TE (0..49)` + native tail (`50..63 → lm_head`) for raw parameter-free logit lens & intrinsic TE fluency NLL. Zero ViT, zero pixel decode, zero VLM chat prompt, zero LLM rewriting.
   - **v1 Diagnosis (`2026-12-15`):** Surfaced real zero-pixel keywords (`"action"` + `"sword"` straight from `anime_rooftop`'s latent), and exposed 3 verified failure mechanisms: `video_shift=12.0` sigma mismatch (`14/20 = 70%` of H3 denoising is at `σ > 0.85`), unconstrained off-manifold continuous `c*`, and 1-token GCG stalls.
   - **v2 Implementation (`2026-12-17`, `16/16` CPU tests passing):** Upgrades `s1c_03` to dual-GPU exact end-to-end **Straight-Through Discrete PEZ** (`0`-ULP bit-identical real Qwen3-VL tokens on every forward pass + frozen BOS Token-0 sink), **`shift=12` high-noise sigmas (`{0.82, 0.90, 0.95, 0.985}`)**, **CFG-directional velocity loss**, and **H3 `B24..40` Attention-Sharpness-Weighted Ridge (`Exp X6`)** warm-start.

---

## Verified Quantitative Results

### 1. Stage 1A — H3 `txt_readout` Reverse Q-Former Peak (`N = 25` LOOCV)

| Feature Source (`[24, 22, 30, 54]` latents) | Target (`Qwen3-VL L50`) | Procrustes `cCos` | Ridge `cCos` | Top-5 / Rank | Anime vs Live |
| :--- | :--- | ---: | ---: | ---: | ---: |
| *Chance baseline (`N = 25`)* | — | `0.000` | `0.000` | `20% / 13.0` | `~55%` |
| Raw VAE control (`vae_ch_stats`, `d = 48`) | `raw_mean` | `+0.103` | `+0.234` | `20% / 10.4` | `76%` |
| Raw VAE control (`vae_grid`, `d = 720`) | `raw_mean` | `+0.126` | `+0.316` | `40% / 9.0` | `80%` |
| H3 DiT `vid_mean` Block 30 (`σ = 0.30`) | `raw_mean` | `+0.294` | `+0.440` | `56% / 5.7` | `88%` |
| **H3 DiT `txt_readout` Block 30** (`σ = 0.001`) | `raw_mean` | **`+0.350`** | **`+0.529`** | `68% / 5.4` | **`100%`** |
| **H3 DiT `txt_readout` Block 35** (`σ = 0.001`) | `raw_mean` | `+0.345` | **`+0.529`** | **`72% / 5.3`** | **`100%`** |
| H3 DiT `txt_readout` Block 40 (`σ = 0.001`) | `raw_mean` | `-0.008` | `+0.180` *(B45)* | `16% / 11.1` | `52%` |
| **H3 DiT `txt_readout` Block 30** (`σ = 0.001`) | **`elicit_last1`** | **`+0.575`** | **`+0.662`** | `68% / 5.6` | **`100%`** |

### 2. Stage 1B — Linear Manifold Scaling (`N = 20 → 420` Scene-Disjoint Videos)

| `N` Videos | Aligned Patches | `raw_vae` `diverse20 R²` | `dit_b30` `diverse20 R²` (`cCos`) | **`dit_b30_b35` `diverse20 R²` (`cCos`)** | **`dit_b30_b35` `ds0 R²`** | **`dit_b30_b35` `pilot5 R²` (`cCos`)** |
|---:|---:|---:|---:|---:|---:|---:|
| `20` | `24,300` | `+0.0062` | `+0.0714` (`0.290`) | `+0.0651` (`0.282`) | `+0.2738` | `+0.0893` (`0.305`) |
| `50` | `60,750` | `+0.0189` | `+0.1152` (`0.350`) | `+0.1158` (`0.346`) | `+0.3345` | `+0.1173` (`0.346`) |
| `100` | `121,500` | `+0.0324` | `+0.1377` (`0.374`) | `+0.1389` (`0.376`) | `+0.3596` | `+0.1322` (`0.369`) |
| `200` | `243,000` | `+0.0407` | `+0.1550` (`0.395`) | `+0.1582` (`0.400`) | `+0.3791` | `+0.1388` (`0.379`) |
| `300` | `364,500` | `+0.0437` | `+0.1641` (`0.408`) | `+0.1676` (`0.413`) | `+0.3866` | `+0.1418` (`0.388`) |
| **`420`** | **`510,300`** | `+0.0448` | `+0.1703` (`0.415`) | **`+0.1757` (`0.421`)** | **`+0.3915`** | **`+0.1452` (`0.390`)** |

*Self-identity transport check passed (`max_abs_err = 0.000000`, `R² = 1.00000`); 2% simulated activation quantization noise caused only `-0.00025` `R²` drift (`+0.17570 → +0.17545`).*

### 3. Stage 1B Untruncated v2 Closed-Loop Evaluation (`16` Held-Out Clips, `σ ∈ {0.55, 0.70, 0.85, 0.93, 0.97}`, `128/128` Natural EOS)

| Split (`N`) | `raw_vae` `cProjCos` | `Pilot 20-vid` `cProjCos` | **`Stage 1B 420-vid + cProjCos`** | `ViT Pixel Oracle` | `Original Prompt` |
|---|---:|---:|---:|---:|---:|
| **`heldout_pilot5` (`N = 5`, native H3)** | `+0.17740` | `+0.16611` | **`+0.20305`** *(93.5% of pixel oracle; 4/5 vs N=20)* | `+0.21725` | `+0.26680` |
| `ood_gopro3` (`N = 3`, GoPro OOD) | `+0.13730` | `+0.13417` | `+0.10277` *(94.4% of pixel oracle; see OOD caveat)* | `+0.10883` | `+0.12853` |
| `heldout_diverse20` (`N = 8`, unseen web/real) | `+0.17574` | `+0.18358` | `+0.16781` *(beats pixel oracle `+0.13391`)* | `+0.13391` | — |

*Generation Telemetry (`BF16 Qwen3-VL-32B`, `max_new_tokens = 1024`): **`Total = 128`**, **`MeanGen = 278.49`**, **`MaxGen = 418`**, **`Cutoffs = 0`**, **`RepeatLoops = 0`**, **`EOS = 100.0%`**.*

> **Full visual side-by-side videos & clean 3-row contact strips** (`1. Original Input` | `2. Earlier Pilot 20-vid` | `3. Stage 1B 420-vid + cProjCos`) for `p5b_windowcrash`, `anime_rooftop`, `p5b_wolflunge`, and `rapidata_0087` are hosted live at **[`MATLOWAI/PlatoRead`](https://huggingface.co/spaces/MATLOWAI/PlatoRead)**.

---

## Repository Structure

```text
PlatoRead-H3/
├── README.md
├── LICENSE                                  # Apache-2.0
├── THANKS.md                                # Dedicated external attributions (Alisson Anjos, Hazy Research, etc.)
├── docs/
│   ├── METHODOLOGY_AND_ROADMAP.md           # Full scientific arc & Future Directions (Stage 1C v2, Chimera-World, FEA cartridges)
│   └── STAGE1C_V1_DIAGNOSIS.md              # Honest Stage 1C v1 root-cause diagnosis & Stage 1C v2 PEZ design
├── scripts/
│   ├── pilot/
│   │   ├── phase1_txt_readout/              # Stage 1A: txt_readout LOOCV + L50->63 tail swaps + 8-tok bridge
│   │   └── phase2_patch_layer0/             # Stage 1A: 32x32 patch-aligned DiT B30 -> Qwen3-VL Layer 0 + DeepStack
│   ├── stage1b/                             # Stage 1B: 420-vid streaming FP64 Ridge scaling & cProjCos calibration
│   └── stage1c/                             # Stage 1C: Pure-MI H3 DiT -> Qwen3-VL TE backprop (v1 + v2 PEZ + Exp X6 + 16 CPU tests)
└── results/
    ├── pilot_loocv_summary.json
    ├── pilot_patch_generated_prompts.json
    ├── pilot_patch_alignment_metrics.json
    ├── pilot_patch_closed_loop_mse.json
    ├── stage1b_scaling_metrics.json
    ├── stage1b_closeloop_results.json       # Sanitized (zero LLM-tweak entries)
    ├── stage1c_step2_metrics_gpu0.json
    └── stage1c_step2_metrics_gpu1.json
```

---

## Quickstart & CPU Verification

### Run the Pure-MI Stage 1C v2 CPU Test Suite (`16` Tests, Zero GPU Needed)

Requires `torch`, `pytest`, and [`musubi-tuner`](https://github.com/kohya-ss/musubi-tuner) (`src/` on `PYTHONPATH`, containing `musubi_tuner.minimax_h3`):

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=/path/to/musubi-tuner/src \
  pytest -v scripts/stage1c/test_s1c_backprop_math.py
```

The test suite constructs a real tiny `MiniMaxH3Model` + `Qwen3VLTextModel` on CPU and verifies:
- `shift=12` high-noise sigma grids,
- CFG-directional velocity loss & non-zero gradients,
- `Exp X6` attention-sharpness-weighted FP64 Ridge + chunked zero-backprop video→text attention hook,
- `StraightThroughPEZState` exact 0-ULP bit-identical discrete forward pass, frozen BOS Token-0 sink, and identity STE backward gradient,
- exact dual-device chain rule matching single-device autograd (`max_abs_diff < 1e-6`),
- static zero-cheat guardrail verifying zero VLM chat-captioning or LLM-rewriting code in Stage 1C.

### Run Stage 1C v2 Dual-GPU E2E Inversion (2× `96 GiB` GPUs)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH=/path/to/musubi-tuner/src

python scripts/stage1c/s1c_03_e2e_dit_to_te_backprop.py \
  --clips p5b_windowcrash,anime_rooftop,p5b_wolflunge,vftest_p109726 \
  --dit-device cuda:0 \
  --te-device cuda:1 \
  --out-dir /path/to/output_stage1c_v2
```

---

## Future Directions (Anchored on MiniMax-H3)

See [docs/METHODOLOGY_AND_ROADMAP.md](docs/METHODOLOGY_AND_ROADMAP.md) for the full technical roadmap:
1. **Stage 1C v2 Dual-GPU Benchmark:** Evaluate `StraightThroughPEZState` + `Exp X6` attention-sharpness Ridge on MiniMax-H3 across the 4 benchmark clips.
2. **Bidirectional `Qwen4-35B-A3B ↔ MiniMax-H3` ("Chimera-World"):** Couple `Qwen4-35B-A3B`'s sparse attention layers, persistent `.kvb` world-memory bricks (`matlowai/kvdeck`), and `<think>` physics planning directly to MiniMax-H3 with `gate = 0` exact preservation (`Base-KV KL = 0.000000`).
3. **FEA Fluid/Contact Physics Cartridges in MiniMax-H3 (`V`-Only `B24..49`, Rank-4):** Pair counterfactual FEA simulations (`Fork-JEPA`) through photorealistic sim-to-real bridges (`NVIDIA Cosmos3-Nano-Sim-Transfer`) and fast physics teachers (`IFM/FastPAN2`) to isolate minimal-rank physical laws inside MiniMax-H3's late-block `V` subspace (building directly on our [`MATLOWAI/turbo-shrink`](https://huggingface.co/spaces/MATLOWAI/turbo-shrink) `Exp T1A` finding) with null-space orthogonal projection so MiniMax-H3's production video+audio quality never collapses.

---

## Citation & Credits

See [THANKS.md](THANKS.md) for full external acknowledgements — especially **Alisson Anjos** (`alisson-anjos/ComfyUI-H3-Text-Encoders` & `alisson-anjos/TARA-H3`) and **Stanford Hazy Research** (*Plato's Key*).

```bibtex
@misc{matlow2026platoread,
  title  = {PlatoRead-H3: Zero-Pixel Video-Latent-to-Prompt Recovery and Mechanistic Interpretability in MiniMax-H3},
  author = {Matlow, Dylan (MATLOWAI)},
  year   = {2026},
  url    = {https://github.com/matlowai/PlatoRead-H3}
}
```
