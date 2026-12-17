import json
import os
import time
from pathlib import Path

os.environ["HF_HOME"] = "/mnt/weights/ai/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/inductor_cache"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import Qwen3VLConfig, Qwen3VLProcessor
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

import musubi_tuner.minimax_h3.text_encoder as te_mod
from musubi_tuner.minimax_h3.text_encoder import load_h3_text_encoder

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
H3_SNAP = Path("/mnt/weights/ai/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe")
TE_PATH = Path("/mnt/weights/ai/comfyui/models/text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors").resolve()
TAIL_DIR = Path("/mnt/weights/ai/model-packages/qwen/Qwen3-VL-32B-Instruct-tail")

ELICIT_PREFIX = "Study this video description carefully:\n"
ELICIT_SUFFIX = "\n\nNow write a concise one-sentence video prompt describing the style, setting, subject, and action:\n[Shot 1]"
NEUTRAL_CARRIER_TEXT = f"{ELICIT_PREFIX}A video clip.{ELICIT_SUFFIX}"


def load_qwen3vl_tail(device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
    """Load layers 50..63 + final RMSNorm + lm_head as a standalone 14-layer Qwen3VLTextModel + lm_head."""
    full_cfg = Qwen3VLConfig.from_pretrained(str(TAIL_DIR), local_files_only=True)
    tail_text_cfg = full_cfg.text_config
    tail_text_cfg.num_hidden_layers = 14
    tail_text_cfg.use_cache = True

    with init_empty_weights():
        tail_model = Qwen3VLTextModel(tail_text_cfg)
        lm_head = nn.Linear(tail_text_cfg.hidden_size, tail_text_cfg.vocab_size, bias=False, dtype=dtype)

    # Read weight_map and pull layers 50..63 (remapped to 0..13), norm, and lm_head directly onto device
    with open(TAIL_DIR / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]

    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if k == "lm_head.weight" or k == "model.language_model.norm.weight":
            shard_to_keys.setdefault(shard, []).append(k)
        elif k.startswith("model.language_model.layers."):
            layer_num = int(k.split(".")[3])
            if 50 <= layer_num <= 63:
                shard_to_keys.setdefault(shard, []).append(k)

    tail_sd = {}
    lm_head_weight = None
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(TAIL_DIR / shard), framework="pt", device=device) as f:
            for k in keys:
                t = f.get_tensor(k).to(dtype=dtype)
                if k == "lm_head.weight":
                    lm_head_weight = t
                elif k == "model.language_model.norm.weight":
                    tail_sd["norm.weight"] = t
                else:
                    parts = k.split(".")
                    new_idx = int(parts[3]) - 50
                    new_k = ".".join(["layers", str(new_idx), *parts[4:]])
                    tail_sd[new_k] = t

    # Unused embed_tokens stays tiny dummy on device so strict/assign works cleanly
    tail_sd["embed_tokens.weight"] = torch.empty((1, tail_text_cfg.hidden_size), dtype=dtype, device=device)
    tail_model.embed_tokens = nn.Embedding(1, tail_text_cfg.hidden_size, device="meta")
    missing, unexpected = tail_model.load_state_dict(tail_sd, strict=False, assign=True)
    # Only embed_tokens dummy or rotary should be ignored; verify no real weights missing
    real_missing = [m for m in missing if "rotary_emb" not in m and "embed_tokens" not in m]
    assert not real_missing, f"Missing tail weights: {real_missing}"
    assert lm_head_weight is not None
    lm_head.load_state_dict({"weight": lm_head_weight}, strict=True, assign=True)

    tail_model.eval()
    lm_head.eval()
    return tail_model, lm_head


@torch.no_grad()
def generate_with_layer50_swap(
    head_lm,
    tail_lm,
    lm_head,
    tokenizer,
    carrier_ids: torch.Tensor,
    swap_h50: torch.Tensor | None,
    max_new_tokens: int = 56,
):
    """
    Exact Plato's Key Layer-50 Swap generation:
    1. Prefill carrier_ids through layers 0..49 -> h50 [1, L, 5120] + head_cache
    2. If swap_h50 is given ([K, 5120] or [1, K, 5120]), overwrite h50[:, -K:, :] = swap_h50
    3. Run h50 through layers 50..63 -> populates tail_cache (so ALL subsequent tokens attend to the swapped keys!)
    4. Decode greedily for max_new_tokens, running each new token through layers 0..49 -> 50..63 -> lm_head.
    """
    device = carrier_ids.device
    L = carrier_ids.shape[1]
    head_cache = DynamicCache()
    tail_cache = DynamicCache()

    # Step 1: Prefill layers 0..49
    cache_pos = torch.arange(0, L, device=device)
    h50 = head_lm(
        input_ids=carrier_ids,
        past_key_values=head_cache,
        use_cache=True,
        cache_position=cache_pos,
    ).last_hidden_state  # [1, L, 5120] pre-norm!

    # Step 2: Layer-50 swap
    if swap_h50 is not None:
        if swap_h50.ndim == 1:
            swap_h50 = swap_h50.view(1, 1, -1)
        elif swap_h50.ndim == 2:
            swap_h50 = swap_h50.unsqueeze(0)
        K = swap_h50.shape[1]
        h50 = h50.clone()
        h50[:, -K:, :] = swap_h50.to(device=device, dtype=h50.dtype)

    # Step 3: Prefill layers 50..63 + norm + lm_head
    out_tail = tail_lm(
        inputs_embeds=h50,
        past_key_values=tail_cache,
        use_cache=True,
        cache_position=cache_pos,
    ).last_hidden_state
    logits = lm_head(out_tail[:, -1:, :])  # [1, 1, V]
    probs_first = F.softmax(logits[0, 0].float(), dim=-1)
    top5_p, top5_i = torch.topk(probs_first, 5)
    top5_first = [(tokenizer.decode([int(i)]), float(p)) for p, i in zip(top5_p, top5_i)]

    next_id = int(torch.argmax(logits[0, 0]).item())
    gen_ids = [next_id]
    eos_ids = {tokenizer.eos_token_id, 151645, 151643}

    # Step 4: Autoregressive decode
    for step in range(1, max_new_tokens):
        if next_id in eos_ids:
            break
        cur_pos = torch.tensor([L + step - 1], device=device)
        tok = torch.tensor([[next_id]], device=device, dtype=torch.long)
        h50_step = head_lm(
            input_ids=tok,
            past_key_values=head_cache,
            use_cache=True,
            cache_position=cur_pos,
        ).last_hidden_state
        out_step = tail_lm(
            inputs_embeds=h50_step,
            past_key_values=tail_cache,
            use_cache=True,
            cache_position=cur_pos,
        ).last_hidden_state
        logits_step = lm_head(out_step[:, -1:, :])
        next_id = int(torch.argmax(logits_step[0, 0]).item())
        if next_id in eos_ids:
            break
        gen_ids.append(next_id)
        # Stop cleanly after a newline once we have enough text
        if step > 15 and "\n" in tokenizer.decode([next_id]):
            break

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, top5_first


def main():
    t0 = time.time()
    te_mod.H3_REPO_ID = str(H3_SNAP)

    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)
    held_items = [x for x in items if x["split"] == "heldout"]
    ood_items = [x for x in items if x["split"] == "ood"]

    print("Loading processor + 50-layer NVFP4 head + 14-layer BF16 tail on cuda:0 ...")
    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    tokenizer = processor.tokenizer
    head_full = load_h3_text_encoder(TE_PATH, device="cuda:0", dtype=torch.bfloat16)
    head_full.language_model.config.use_cache = True
    head_lm = head_full.language_model
    tail_lm, lm_head = load_qwen3vl_tail(device="cuda:0", dtype=torch.bfloat16)
    # Share exact live rotary_emb module from head_lm (avoids meta inv_freq and guarantees identical mRoPE)
    tail_lm.rotary_emb = head_lm.rotary_emb
    print(f"Full 64-layer stitched Qwen3-VL-32B ready in {time.time() - t0:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    carrier_ids = tokenizer(NEUTRAL_CARRIER_TEXT, return_tensors="pt").input_ids.to("cuda:0")
    print(f"Neutral carrier length: {carrier_ids.shape[1]} tokens")

    # Sanity check 0: No swap baseline
    base_txt, base_top5 = generate_with_layer50_swap(head_lm, tail_lm, lm_head, tokenizer, carrier_ids, None)
    print("\n=== BASELINE (NO SWAP — neutral carrier only) ===")
    print(f"  top5 tok1: {base_top5}")
    print(f"  decoded  : [Shot 1] {base_txt}")

    # Load oracle true layer-50 states and mapped video->layer-50 states
    with safe_open(str(OUT_DIR / "text_states.safetensors"), framework="pt") as f_te, \
         safe_open(str(OUT_DIR / "mapped_predictions.safetensors"), framework="pt") as f_mp:

        results = {"baseline": {"text": base_txt, "top5": base_top5}, "heldout": [], "ood": []}

        print("\n" + "=" * 95)
        print("HELD-OUT 5 OFFICIAL VIDEOS: ORACLE SELF-SWAP vs PLATO'S KEY (PROCRUSTES & RIDGE) VIDEO SWAP")
        print("=" * 95)
        for idx, item in enumerate(held_items):
            cid = item["id"]
            rec = {"id": cid, "style": item["style"], "true_caption": item["caption"][:220], "decodes": {}}
            print(f"\n--- [{idx+1}/5] {cid} ({item['style']}) ---")
            print(f"  TRUE PROMPT : {item['caption'][:180]}...")

            # Oracle ceiling: swap TRUE prompt's elicit_last1 and elicit_last8
            for kname, tensor in [
                ("oracle_last1", f_te.get_tensor(f"{cid}__elicit_last1")),
                ("oracle_last8", f_te.get_tensor(f"{cid}__elicit_last8")),
                ("procrustes_last1", f_mp.get_tensor("procrustes_elicit_last1_held")[idx]),
                ("procrustes_last8", f_mp.get_tensor("procrustes_elicit_last8_held")[idx]),
                ("ridge_last1", f_mp.get_tensor("ridge_elicit_last1_held")[idx]),
                ("ridge_last8", f_mp.get_tensor("ridge_elicit_last8_held")[idx]),
            ]:
                txt, top5 = generate_with_layer50_swap(head_lm, tail_lm, lm_head, tokenizer, carrier_ids, tensor)
                rec["decodes"][kname] = {"text": txt, "top5": top5}
                print(f"  {kname:18s}: [Shot 1] {txt}")
            results["heldout"].append(rec)

        print("\n" + "=" * 95)
        print("BONUS 3 OOD VIDEOS: PLATO'S KEY VIDEO SWAP")
        print("=" * 95)
        for idx, item in enumerate(ood_items):
            cid = item["id"]
            rec = {"id": cid, "style": item["style"], "true_caption": item["caption"], "decodes": {}}
            print(f"\n--- [OOD {idx+1}/3] {cid} ---")
            print(f"  TRUE CAPTION: {item['caption']}")
            for kname, tensor in [
                ("oracle_last8", f_te.get_tensor(f"{cid}__elicit_last8")),
                ("procrustes_last8", f_mp.get_tensor("procrustes_elicit_last8_ood")[idx]),
                ("ridge_last8", f_mp.get_tensor("ridge_elicit_last8_ood")[idx]),
            ]:
                txt, top5 = generate_with_layer50_swap(head_lm, tail_lm, lm_head, tokenizer, carrier_ids, tensor)
                rec["decodes"][kname] = {"text": txt, "top5": top5}
                print(f"  {kname:18s}: [Shot 1] {txt}")
            results["ood"].append(rec)

    with open(OUT_DIR / "tail_decode_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved tail decode results in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
