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

VIDEO_TOKEN_ID = 151656
NUM_VIDEO_TOKENS = 1215
VIDEO_GRID_THW = torch.tensor([[3, 30, 54]], dtype=torch.long)

USER_INSTRUCTION = (
    "Write a concise official MiniMax-H3 video generation prompt for this clip. "
    "Start directly with '[Shot 1]' and state the visual medium (2D anime, cel-shaded or Live-action, cinematic), "
    "camera framing and movement, setting, lighting/time of day, subjects, clothing/appearance, and exact motion/action in 2 to 4 vivid sentences."
)


def load_qwen3vl_tail(device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
    full_cfg = Qwen3VLConfig.from_pretrained(str(TAIL_DIR), local_files_only=True)
    tail_text_cfg = full_cfg.text_config
    tail_text_cfg.num_hidden_layers = 14
    tail_text_cfg.use_cache = True

    with init_empty_weights():
        tail_model = Qwen3VLTextModel(tail_text_cfg)
        lm_head = nn.Linear(tail_text_cfg.hidden_size, tail_text_cfg.vocab_size, bias=False, dtype=dtype)

    with open(TAIL_DIR / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if k in ("lm_head.weight", "model.language_model.norm.weight"):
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
                    tail_sd[".".join(["layers", str(new_idx), *parts[4:]])] = t

    tail_sd["embed_tokens.weight"] = torch.empty((1, tail_text_cfg.hidden_size), dtype=dtype, device=device)
    tail_model.embed_tokens = nn.Embedding(1, tail_text_cfg.hidden_size, device="meta")
    tail_model.load_state_dict(tail_sd, strict=False, assign=True)
    lm_head.load_state_dict({"weight": lm_head_weight}, strict=True, assign=True)
    tail_model.eval()
    lm_head.eval()
    return tail_model, lm_head


@torch.no_grad()
def generate_from_vision_slots(
    head_full,
    tail_lm,
    lm_head,
    tokenizer,
    input_ids: torch.Tensor,
    video_embeds: torch.Tensor,
    deepstack_embeds: list[torch.Tensor],
    max_new_tokens: int = 1024,
) -> str:
    """
    Full 64-layer Qwen3-VL-32B generation injecting [1215, 5120] video_embeds at Layer 0
    and 3 DeepStack tensors at LLM layers 0, 1, 2 (exact Qwen3-VL multimodal path!).
    """
    device = input_ids.device
    head_lm = head_full.language_model
    L = input_ids.shape[1]

    # Build Layer-0 inputs_embeds and scatter video_embeds into <|video_pad|> positions
    inputs_embeds = head_lm.embed_tokens(input_ids).clone()  # [1, L, 5120]
    video_mask_1d = (input_ids == VIDEO_TOKEN_ID)  # [1, L]
    assert int(video_mask_1d.sum().item()) == NUM_VIDEO_TOKENS
    inputs_embeds[video_mask_1d] = video_embeds.to(device=device, dtype=inputs_embeds.dtype)

    ds_list = [d.to(device=device, dtype=inputs_embeds.dtype) for d in deepstack_embeds]

    # Exact Qwen3-VL 3D mRoPE position_ids and rope_deltas
    position_ids, rope_deltas = head_full.get_rope_index(
        input_ids=input_ids,
        image_grid_thw=None,
        video_grid_thw=VIDEO_GRID_THW.to(device),
        attention_mask=torch.ones_like(input_ids),
    )

    hc = DynamicCache()
    tc = DynamicCache()
    cache_pos = torch.arange(0, L, device=device)

    # Prefill layers 0..49 with Layer-0 embeds + DeepStack (0, 1, 2)
    h50 = head_lm(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        past_key_values=hc,
        use_cache=True,
        cache_position=cache_pos,
        visual_pos_masks=video_mask_1d,
        deepstack_visual_embeds=ds_list,
    ).last_hidden_state

    # Prefill layers 50..63 + norm + lm_head
    out_tail = tail_lm(
        inputs_embeds=h50,
        position_ids=position_ids,
        past_key_values=tc,
        use_cache=True,
        cache_position=cache_pos,
    ).last_hidden_state

    nxt = int(torch.argmax(lm_head(out_tail[:, -1, :])[0]).item())
    eos_ids = {tokenizer.eos_token_id, 151645, 151643}
    gen_ids = []
    if nxt not in eos_ids:
        gen_ids.append(nxt)

    # Autoregressive decode — ALL 64 layers now attend directly to the 1,215 video KV slots!
    for step in range(1, max_new_tokens):
        if nxt in eos_ids:
            break
        cur_idx = L + step - 1
        cp = torch.tensor([cur_idx], device=device)
        # Exact mRoPE delta position for decode token
        delta_pos = (cp + rope_deltas.to(device)).view(1, 1).expand(3, 1, 1)
        tok_t = torch.tensor([[nxt]], device=device, dtype=torch.long)

        h50_s = head_lm(
            input_ids=tok_t,
            position_ids=delta_pos,
            past_key_values=hc,
            use_cache=True,
            cache_position=cp,
        ).last_hidden_state
        out_s = tail_lm(
            inputs_embeds=h50_s,
            position_ids=delta_pos,
            past_key_values=tc,
            use_cache=True,
            cache_position=cp,
        ).last_hidden_state
        nxt = int(torch.argmax(lm_head(out_s[:, -1, :])[0]).item())
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)

    return "[Shot 1]" + tokenizer.decode(gen_ids, skip_special_tokens=True)


def main():
    t0 = time.time()
    te_mod.H3_REPO_ID = str(H3_SNAP)
    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)
    test_items = [x for x in items if x["split"] in ("heldout", "ood")]

    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    tok = processor.tokenizer

    # Build exact chat prompt with 1,215 <|video_pad|> tokens
    video_pads = "<|video_pad|>" * NUM_VIDEO_TOKENS
    prompt_str = (
        f"<|im_start|>user\n<|vision_start|>{video_pads}<|vision_end|>\n"
        f"{USER_INSTRUCTION}<|im_end|>\n<|im_start|>assistant\n[Shot 1]"
    )
    input_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
    assert int((input_ids == VIDEO_TOKEN_ID).sum().item()) == NUM_VIDEO_TOKENS
    print(f"Prompt length={input_ids.shape[1]} tokens (video_pad={NUM_VIDEO_TOKENS})")

    print("Loading stitched 64-layer Qwen3-VL-32B-Instruct onto cuda:0 ...")
    head_full = load_h3_text_encoder(TE_PATH, device="cuda:0", dtype=torch.bfloat16)
    head_full.language_model.config.use_cache = True
    tail_lm, lm_head = load_qwen3vl_tail(device="cuda:0", dtype=torch.bfloat16)
    tail_lm.rotary_emb = head_full.language_model.rotary_emb
    print(f"Ready in {time.time() - t0:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    f_vit = safe_open(str(OUT_DIR / "patch_vit_targets.safetensors"), framework="pt")
    f_mp = safe_open(str(OUT_DIR / "patch_mapped_preds.safetensors"), framework="pt")

    METHODS = [
        ("oracle_vit_pixels", lambda cid: (f_vit.get_tensor(f"{cid}__vit_emb"), [f_vit.get_tensor(f"{cid}__vit_ds{i}") for i in range(3)])),
        ("plato_ridge_b30", lambda cid: (f_mp.get_tensor(f"{cid}__ridge_b30__vit_emb"), [f_mp.get_tensor(f"{cid}__ridge_b30__vit_ds{i}") for i in range(3)])),
        ("plato_procrustes_b30", lambda cid: (f_mp.get_tensor(f"{cid}__procrustes_b30__vit_emb"), [f_mp.get_tensor(f"{cid}__procrustes_b30__vit_ds{i}") for i in range(3)])),
        ("raw_vae_control", lambda cid: (f_mp.get_tensor(f"{cid}__raw_vae__vit_emb"), [f_mp.get_tensor(f"{cid}__raw_vae__vit_ds{i}") for i in range(3)])),
    ]

    results = []
    for idx, it in enumerate(test_items):
        cid = it["id"]
        rec = {"id": cid, "split": it["split"], "style": it["style"], "true_prompt": it["caption"], "generated": {}}
        print("\n" + "=" * 100)
        print(f"[{idx+1}/{len(test_items)}] {cid} ({it['split']}, {it['style']})")
        print(f"  TRUE PROMPT         : {it['caption'].replace(chr(10), ' ')[:260]}...")
        for mname, loader in METHODS:
            emb, ds = loader(cid)
            t_gen = time.time()
            gen_txt = generate_from_vision_slots(head_full, tail_lm, lm_head, tok, input_ids, emb, ds, max_new_tokens=1024)
            gen_clean = gen_txt.replace("\n", " ").strip()
            rec["generated"][mname] = gen_clean
            print(f"  {mname:20s}: {gen_clean}  ({time.time()-t_gen:.1f}s)")
        results.append(rec)

    with open(OUT_DIR / "patch_generated_prompts.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all 32 full multi-sentence prompts in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
