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


def fit_ridge(X_tr, Y_tr, alpha=0.5):
    mu_x = X_tr.mean(0, keepdim=True)
    mu_y = Y_tr.mean(0, keepdim=True)
    Xc, Yc = X_tr - mu_x, Y_tr - mu_y
    lam = alpha * (Xc * Xc).sum(1).mean().clamp_min(1e-8)
    dual = torch.linalg.solve(Xc @ Xc.T + lam * torch.eye(Xc.shape[0], device=Xc.device), Yc)
    return mu_x, mu_y, Xc.T @ dual


def fit_procrustes(X_tr, Y_tr, rank=12):
    mu_x = X_tr.mean(0, keepdim=True)
    mu_y = Y_tr.mean(0, keepdim=True)
    Xc, Yc = X_tr - mu_x, Y_tr - mu_y
    r = min(rank, Xc.shape[0] - 1)
    _, _, Vxh = torch.linalg.svd(Xc, full_matrices=False)
    _, _, Vyh = torch.linalg.svd(Yc, full_matrices=False)
    Ux, Uy = Vxh[:r].T, Vyh[:r].T
    Zx, Zy = Xc @ Ux, Yc @ Uy
    U, S, Vh = torch.linalg.svd(Zx.T @ Zy, full_matrices=False)
    scale = S.sum() / (Zx * Zx).sum().clamp_min(1e-12)
    return mu_x, mu_y, scale * (Ux @ (U @ Vh) @ Uy.T)


@torch.no_grad()
def topk_str(logits_1d, tok, k=5):
    probs = F.softmax(logits_1d.float(), dim=-1)
    ps, ids = torch.topk(probs, k)
    return [(tok.decode([int(i)]).replace("\n", "\\n"), round(float(p), 3)) for p, i in zip(ps, ids)]


@torch.no_grad()
def logit_lens_readout(tail_lm, lm_head, tok, h50_vec, k=5):
    """Direct layer-50 logit lens: lm_head(final_norm(h50))."""
    x = h50_vec.view(1, 1, -1).to(device="cuda:0", dtype=torch.bfloat16)
    logits = lm_head(tail_lm.norm(x))[0, 0]
    return topk_str(logits, tok, k)


@torch.no_grad()
def recipient_swap_readout(tail_lm, lm_head, tok, carrier_h50, swap_vec, k=5):
    """
    Exact Stanford Plato's Key Recipient Swap at Layer 50:
    Take a well-formed recipient prompt's layer-50 sequence `carrier_h50` [1, L, 5120]
    (preserving BOS/attention sinks + syntax!), overwrite ONLY the final token `h50[:, -1]`
    with `swap_vec`, run layers 50..63 -> norm -> lm_head, read next-token distribution!
    """
    h = carrier_h50.clone()
    h[:, -1, :] = swap_vec.to(device=h.device, dtype=h.dtype)
    pos = torch.arange(0, h.shape[1], device=h.device)
    out = tail_lm(inputs_embeds=h, use_cache=False, cache_position=pos).last_hidden_state
    logits = lm_head(out[:, -1, :])[0]
    return topk_str(logits, tok, k)


@torch.no_grad()
def recipient_swap_generate(head_lm, tail_lm, lm_head, tok, carrier_ids, carrier_h50, swap_vec, max_new=24):
    """
    Wait: What if we swap at layer 50 on prefill AND keep the swapped vector's KV in tail_cache,
    using a minimal carrier prompt ('[Shot 1]') so layers 0..49 don't have a conflicting 'A video clip.' scene?
    """
    L = carrier_ids.shape[1]
    hc = DynamicCache()
    tc = DynamicCache()
    pos = torch.arange(0, L, device="cuda:0")
    h50 = head_lm(input_ids=carrier_ids, past_key_values=hc, use_cache=True, cache_position=pos).last_hidden_state
    h50 = h50.clone()
    h50[:, -1, :] = swap_vec.to(device=h50.device, dtype=h50.dtype)
    out = tail_lm(inputs_embeds=h50, past_key_values=tc, use_cache=True, cache_position=pos).last_hidden_state
    nxt = int(torch.argmax(lm_head(out[:, -1, :])[0]).item())
    gen = [nxt]
    for step in range(1, max_new):
        if nxt in (tok.eos_token_id, 151645, 151643):
            break
        cp = torch.tensor([L + step - 1], device="cuda:0")
        h_s = head_lm(input_ids=torch.tensor([[nxt]], device="cuda:0"), past_key_values=hc, use_cache=True, cache_position=cp).last_hidden_state
        o_s = tail_lm(inputs_embeds=h_s, past_key_values=tc, use_cache=True, cache_position=cp).last_hidden_state
        nxt = int(torch.argmax(lm_head(o_s[:, -1, :])[0]).item())
        if nxt in (tok.eos_token_id, 151645, 151643):
            break
        gen.append(nxt)
    return tok.decode(gen, skip_special_tokens=True).replace("\n", " ").strip()


def main():
    t0 = time.time()
    te_mod.H3_REPO_ID = str(H3_SNAP)
    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)
    official = [x for x in items if x["split"] in ("train", "heldout")]
    train_idx = [i for i, x in enumerate(official) if x["split"] == "train"]
    held_idx = [i for i, x in enumerate(official) if x["split"] == "heldout"]
    ood_items = [x for x in items if x["split"] == "ood"]

    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    tok = processor.tokenizer
    head_full = load_h3_text_encoder(TE_PATH, device="cuda:0", dtype=torch.bfloat16)
    head_full.language_model.config.use_cache = True
    head_lm = head_full.language_model
    tail_lm, lm_head = load_qwen3vl_tail(device="cuda:0", dtype=torch.bfloat16)
    tail_lm.rotary_emb = head_lm.rotary_emb
    print(f"Loaded stitched Qwen3-VL-32B in {time.time() - t0:.1f}s")

    # Load DiT Block 30 txt_readout features (index 6)
    with safe_open(str(OUT_DIR / "dit_activations.safetensors"), framework="pt") as f:
        X_off = torch.stack([f.get_tensor(f"{x['id']}__dit_s001_txt_readout")[6].float() for x in official]).to("cuda:0")
        X_ood = torch.stack([f.get_tensor(f"{x['id']}__dit_s001_txt_readout")[6].float() for x in ood_items]).to("cuda:0")
    X_tr, X_he = X_off[train_idx], X_off[held_idx]

    PROBES = {
        "style": (
            "\n\nAnswer in one word.\nVisual style (anime or live-action):",
            "Video description:\n[UNKNOWN]\n\nAnswer in one word.\nVisual style (anime or live-action):",
        ),
        "setting": (
            "\n\nAnswer in one word.\nSetting (rooftop, street, water, forest, indoor, snow, studio, sky):",
            "Video description:\n[UNKNOWN]\n\nAnswer in one word.\nSetting (rooftop, street, water, forest, indoor, snow, studio, sky):",
        ),
        "time": (
            "\n\nAnswer in one word.\nTime of day (night, day, dusk, dawn):",
            "Video description:\n[UNKNOWN]\n\nAnswer in one word.\nTime of day (night, day, dusk, dawn):",
        ),
        "action": (
            "\n\nAnswer in one word.\nMain action (fighting, running, crashing, splashing, leaping, breaking, riding, kicking):",
            "Video description:\n[UNKNOWN]\n\nAnswer in one word.\nMain action (fighting, running, crashing, splashing, leaping, breaking, riding, kicking):",
        ),
        "shot_start": (
            "\n\nRewrite the prompt starting directly with the style and shot:\n[Shot 1]",
            "Rewrite the prompt starting directly with the style and shot:\n[Shot 1]",
        ),
    }

    all_results = {}
    for pname, (donor_suffix, recip_prompt) in PROBES.items():
        print("\n" + "=" * 105)
        print(f"PROBE: {pname} | Recipient: {recip_prompt.replace(chr(10), ' / ')}")
        print("=" * 105)

        # Prefill recipient carrier through layers 0..49
        r_ids = tok(recip_prompt, return_tensors="pt").input_ids.to("cuda:0")
        r_pos = torch.arange(0, r_ids.shape[1], device="cuda:0")
        with torch.no_grad():
            carrier_h50 = head_lm(input_ids=r_ids, use_cache=False, cache_position=r_pos).last_hidden_state
            base_top = recipient_swap_readout(tail_lm, lm_head, tok, carrier_h50, carrier_h50[0, -1], 5)
        print(f"  [UNSWAPPED RECIPIENT BASELINE] top5 = {base_top}")

        # Collect donor layer-50 states
        Y_off_list, Y_ood_list = [], []
        with torch.no_grad():
            for it in official:
                ids = tok(f"Video description:\n{it['caption']}{donor_suffix}", return_tensors="pt").input_ids.to("cuda:0")
                pos = torch.arange(0, ids.shape[1], device="cuda:0")
                Y_off_list.append(head_lm(input_ids=ids, use_cache=False, cache_position=pos).last_hidden_state[0, -1].float())
            for it in ood_items:
                ids = tok(f"Video description:\n{it['caption']}{donor_suffix}", return_tensors="pt").input_ids.to("cuda:0")
                pos = torch.arange(0, ids.shape[1], device="cuda:0")
                Y_ood_list.append(head_lm(input_ids=ids, use_cache=False, cache_position=pos).last_hidden_state[0, -1].float())
        Y_off = torch.stack(Y_off_list, dim=0)
        Y_ood = torch.stack(Y_ood_list, dim=0)

        # Fit Procrustes (r=12) and Ridge (a=0.5) strictly on the 20 training videos
        mx_p, my_p, W_p = fit_procrustes(X_tr, Y_off[train_idx], rank=12)
        mx_r, my_r, W_r = fit_ridge(X_tr, Y_off[train_idx], alpha=0.5)

        Y_he_p = my_p + (X_he - mx_p) @ W_p
        Y_he_r = my_r + (X_he - mx_r) @ W_r
        Y_ood_p = my_p + (X_ood - mx_p) @ W_p
        Y_ood_r = my_r + (X_ood - mx_r) @ W_r

        recs = []
        for grp, grp_items, Y_true, Y_p, Y_r in [
            ("HELDOUT", [official[i] for i in held_idx], Y_off[held_idx], Y_he_p, Y_he_r),
            ("OOD", ood_items, Y_ood, Y_ood_p, Y_ood_r),
        ]:
            for j, it in enumerate(grp_items):
                # 1. Exact Recipient Swap at Layer 50 -> Layers 50..63 -> lm_head
                sw_or = recipient_swap_readout(tail_lm, lm_head, tok, carrier_h50, Y_true[j], 3)
                sw_pr = recipient_swap_readout(tail_lm, lm_head, tok, carrier_h50, Y_p[j], 3)
                sw_ri = recipient_swap_readout(tail_lm, lm_head, tok, carrier_h50, Y_r[j], 3)
                # 2. Direct Layer-50 Logit Lens (skip layers 50..63!)
                ll_or = logit_lens_readout(tail_lm, lm_head, tok, Y_true[j], 3)
                ll_ri = logit_lens_readout(tail_lm, lm_head, tok, Y_r[j], 3)
                ccos_p = F.cosine_similarity((Y_p[j:j+1] - my_p), (Y_true[j:j+1] - my_p)).item()
                ccos_r = F.cosine_similarity((Y_r[j:j+1] - my_r), (Y_true[j:j+1] - my_r)).item()
                print(
                    f"  [{grp:7s}] {it['id']:17s} | "
                    f"SWAP Oracle={sw_or[0][0]:10s}({sw_or[0][1]:.2f}) | "
                    f"Procrustes({ccos_p:+.2f})={sw_pr[0][0]:10s}({sw_pr[0][1]:.2f})/{sw_pr[1][0]} | "
                    f"Ridge({ccos_r:+.2f})={sw_ri[0][0]:10s}({sw_ri[0][1]:.2f})/{sw_ri[1][0]} | "
                    f"L50Lens Or={ll_or[0][0]}/{ll_ri[0][0]}"
                )
                rec = {
                    "group": grp, "id": it["id"], "style": it["style"],
                    "ccos_proc": ccos_p, "ccos_ridge": ccos_r,
                    "swap_oracle": sw_or, "swap_proc": sw_pr, "swap_ridge": sw_ri,
                    "lens_oracle": ll_or, "lens_ridge": ll_ri,
                }
                if pname == "shot_start" and grp == "HELDOUT":
                    # Also print short autoregressive decode from the minimal '[Shot 1]' carrier!
                    g_or = recipient_swap_generate(head_lm, tail_lm, lm_head, tok, r_ids, carrier_h50, Y_true[j], 20)
                    g_pr = recipient_swap_generate(head_lm, tail_lm, lm_head, tok, r_ids, carrier_h50, Y_p[j], 20)
                    g_ri = recipient_swap_generate(head_lm, tail_lm, lm_head, tok, r_ids, carrier_h50, Y_r[j], 20)
                    print(f"      GEN Oracle    : [Shot 1] {g_or}")
                    print(f"      GEN Procrustes: [Shot 1] {g_pr}")
                    print(f"      GEN Ridge     : [Shot 1] {g_ri}")
                    rec["gen"] = {"oracle": g_or, "procrustes": g_pr, "ridge": g_ri}
                recs.append(rec)
        all_results[pname] = {"baseline": base_top, "rows": recs}

    with open(OUT_DIR / "platos_key_swap_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
