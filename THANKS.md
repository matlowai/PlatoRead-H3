# Acknowledgements & Prior Art (`THANKS.md`)

**PlatoRead-H3** builds on open research, model architectures, and empirical engineering write-ups from the broader open-source ML community. This file gives explicit credit to the researchers and maintainers whose work informed these experiments.

---

## Alisson Anjos (`alisson-anjos` / Hugging Face `Alissonerdx`)

Alisson Anjos's open-source MiniMax-H3 ecosystem and Plato's Key engineering documentation directly informed our understanding of H3's conditioning quirks, attention-sink geometry, temporal RoPE alignment, multi-layer bridges, and late-block `V`-only interventions:

- **[`alisson-anjos/ComfyUI-H3-Text-Encoders`](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders)** & **[`HF: Alissonerdx/TE-PK-Minimax-H3`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3)**
  - Forward drop-in Plato's Key & `pk_lora` / `pk_lora_vision` adapters mapping alternative LLMs/VLMs (`Qwen 3.5`, `Qwen 3.8`, `Qwen 4 35B-A3B`, `Gemma 4`, `Inkling-2-Mini`) into MiniMax-H3's native `Qwen3-VL-32B` Layer-50 conditioning space without changing DiT weights.
  - **`docs/ENGINEERING_NOTES.md` & `platos_key_core.py`:** Documented why anisotropic outlier channels in `Qwen3-VL-32B` Layer 50 cause rigid Orthogonal Procrustes to stall while closed-form Ridge reaches `R² = 0.990–0.992` (`147×` lower MSE), plus variance-restored Ridge (`norm_variance` / `spread_scale`).
  - **`docs/PK_LORA.md`:** Documented `Qwen3-VL-32B`'s near-constant Token-0 attention sink (`rms ≈ 224`, `cos = 0.99998`) and `<0.5%` visual attention-sink outlier filtering (`tok_rms < 40.0`).
  - **`CHAR_OVERLAP_V6.md`:** Exact row-stochastic Character-Overlap resampling (`A @ H`), `<bos>` parity, dropping divergent `layer -1`, and shifted-mean `fp64` covariance with simulated quantization-noise `λ` selection.
  - **`qwen4_native.py`:** Zero-`transformers` native ComfyUI Qwen4 encoder keeping Qwen4's 128-shard PLE n-gram table lazy on disk via `safe_open`.
  - **`docs/REFERENCE_SWAP_BENCHMARK.md`:** Blind 50-pair end-to-end generation benchmark reinforcing that embedding MSE alone is never a substitute for rendered evaluation.
- **[`HF: Alissonerdx/PlatosKey-H3-Calibration-Dataset`](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset)**
  - Public pre-cached `Qwen3-VL-32B` Layer-50 calibration dataset.
- **[`alisson-anjos/TARA-H3`](https://github.com/alisson-anjos/TARA-H3)** ([technical report](https://github.com/alisson-anjos/TARA-H3/blob/main/research/README.md), [`docs/TARA_UNIVERSAL_SWAP.md`](https://github.com/alisson-anjos/TARA-H3/blob/main/docs/TARA_UNIVERSAL_SWAP.md), [`docs/TARA_REDISTRIBUTE.md`](https://github.com/alisson-anjos/TARA-H3/blob/main/docs/TARA_REDISTRIBUTE.md), [`docs/H3_FLASH_PARTITIONS.md`](https://github.com/alisson-anjos/TARA-H3/blob/main/docs/H3_FLASH_PARTITIONS.md))
  - Temporally Aligned Reference Attention for MiniMax-H3: shared temporal RoPE clock alignment + bounded quadratic temporal attention bias, LSE-preserving attention mass redistribution, late-block `V`-only softening (`Blocks 24..42`) without pooling post-RoPE `K`, analysis-only (`no_grad`) closed-loop step feedback (`cos_in/cos_out`), pure-latent border-connected `<Picture 1>` backdrop flood-fill (`mask_ref_bg`), CodecOPSD-inspired reference token drop, and empirical macro close-up failure boundary of spatial mean subtraction (`cov ≥ 75%`).
- **[`alisson-anjos/SuperSAM`](https://github.com/alisson-anjos/SuperSAM)** & **[`alisson-anjos/LatentFlow`](https://github.com/alisson-anjos/LatentFlow)**
  - Multi-layer internal-state Plato's Key bridge (`Molmo-3 4B → SAM 3.1`) and pure-PyTorch multi-GPU block-parallel MiniMax-H3 training studio.

---

## Foundational Research & Open Models

- **Stanford Hazy Research — [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (`2026-11-25`):** Closed-form representation alignment across independently trained models that inspired both forward and reverse alignment bridges here.
- **Huh et al. — *The Platonic Representation Hypothesis* (ICML 2024):** Conceptual framing of shared statistical structure across vision and language representations.
- **Wen et al. — *Hard Prompts Made Easy: Gradient-Based Discrete Optimization for Prompt Tuning and Discovery* (PEZ, NeurIPS 2023):** Straight-through discrete nearest-neighbor projection adopted in Stage 1C v2 (`StraightThroughPEZState`).
- **MiniMax (`MiniMax-H3`) & Qwen (`Qwen3-VL-32B`, `Qwen4-35B-A3B`):** Underlying open-weight video+audio DiT and text/vision-language models studied in this repository.
- **`kohya-ss/musubi-tuner`:** Clean PyTorch MiniMax-H3 DiT & VAE implementation used by these scripts.
- **MBZUAI IFM (`IFM/PAN2`, `IFM/FastPAN2`) & NVIDIA (`Cosmos 3 Interactive Suite`, `Cosmos-Reason2-2B`):** Open-weight physics-grounded world models referenced in our physics-cartridge roadmap (serving strictly as physics teachers, sim-to-real bridges, and offline critics feeding into MiniMax-H3).

---

## Companion `MATLOWAI` Research Spaces & Repositories

- **Interactive PlatoRead Demo Space:** [`MATLOWAI/PlatoRead`](https://huggingface.co/spaces/MATLOWAI/PlatoRead)
- **Turbo-Shrink & Basin Atlas Space (incl. Exp T1–T4 TARA Synergy):** [`MATLOWAI/turbo-shrink`](https://huggingface.co/spaces/MATLOWAI/turbo-shrink)
- **Sibling `MATLOWAI` Open-Source Tools:** `matlowai/ComfyUI-MAINodes`, `matlowai/ComfyUI-Dials`, `matlowai/DeTangle`, `matlowai/kvdeck`, `matlowai/ComfyUI-H3-Probe`, `matlowai/flipbook`.
