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


@torch.no_grad()
def topk_next(logits_1d, tokenizer, k=8):
    probs = F.softmax(logits_1d.float(), dim=-1)
    ps, ids = torch.topk(probs, k)
    return [(tokenizer.decode([int(i)]).replace("\n", "\\n"), round(float(p), 3)) for p, i in zip(ps, ids)]


@torch.no_grad()
def run_full_generate(head_lm, tail_lm, lm_head, tokenizer, prompt: str, max_new: int = 24):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
    L = ids.shape[1]
    hc, tc = DynamicCache(), DynamicCache()
    pos = torch.arange(0, L, device="cuda:0")
    h50 = head_lm(input_ids=ids, past_key_values=hc, use_cache=True, cache_position=pos).last_hidden_state
    out = tail_lm(inputs_embeds=h50, past_key_values=tc, use_cache=True, cache_position=pos).last_hidden_state
    logits = lm_head(out[:, -1:, :])[0, 0]
    top5 = topk_next(logits, tokenizer, 5)
    nxt = int(torch.argmax(logits).item())
    gen = [nxt]
    for step in range(1, max_new):
        if nxt in (tokenizer.eos_token_id, 151645, 151643):
            break
        cp = torch.tensor([L + step - 1], device="cuda:0")
        h = head_lm(input_ids=torch.tensor([[nxt]], device="cuda:0"), past_key_values=hc, use_cache=True, cache_position=cp).last_hidden_state
        o = tail_lm(inputs_embeds=h, past_key_values=tc, use_cache=True, cache_position=cp).last_hidden_state
        nxt = int(torch.argmax(lm_head(o[:, -1:, :])[0, 0]).item())
        gen.append(nxt)
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), top5, h50[0, -1].detach().float().cpu()


@torch.no_grad()
def standalone_tail_readout(tail_lm, lm_head, tokenizer, h50_vec: torch.Tensor, k=8):
    """Feed ONLY the swapped layer-50 vector(s) into layers 50..63 -> norm -> lm_head (zero carrier dilution!)."""
    if h50_vec.ndim == 1:
        h50_vec = h50_vec.view(1, 1, -1)
    elif h50_vec.ndim == 2:
        h50_vec = h50_vec.unsqueeze(0)
    h50_vec = h50_vec.to(device="cuda:0", dtype=torch.bfloat16)
    pos = torch.arange(0, h50_vec.shape[1], device="cuda:0")
    out = tail_lm(inputs_embeds=h50_vec, use_cache=False, cache_position=pos).last_hidden_state
    logits = lm_head(out[:, -1, :])[0]
    return topk_next(logits, tokenizer, k)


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
    print(f"Stitched 64-layer Qwen3-VL-32B loaded in {time.time() - t0:.1f}s")

    # 1. Sanity check: does stitched 64-layer model answer factual / caption questions properly?
    txt_cap, top5_cap, _ = run_full_generate(head_lm, tail_lm, lm_head, tok, "The capital of France is", max_new=6)
    print(f"\n[STITCH SANITY 1] 'The capital of France is' -> {txt_cap!r} | top5={top5_cap}")

    # Sanity check 2: unswapped donor prompt for anime_rooftop and p5b_wavepier!
    for check_id in ["anime_rooftop", "p5b_wavepier"]:
        it = next(x for x in official if x["id"] == check_id)
        p = f"Video caption:\n{it['caption']}\n\nAnswer with one word.\nVisual style (anime or live-action):"
        ans, t5, h_last = run_full_generate(head_lm, tail_lm, lm_head, tok, p, max_new=6)
        direct_t5 = standalone_tail_readout(tail_lm, lm_head, tok, h_last, 5)
        print(f"[STITCH SANITY 2] {check_id} full -> {ans!r} | full_top5={t5[:3]} | standalone_h50_top5={direct_t5[:3]}")

    # 2. TRUE PLATO'S KEY ONE-TOKEN ATTRIBUTE PROBES AT LAYER 50!
    # For each attribute probe, collect donor layer-50 states across all 25 clips (+3 OOD),
    # fit Procrustes & Ridge ONLY on the 20 training clips (using H3 DiT s001 txt_readout Block 30),
    # and run standalone layer-50->63 readout (ZERO neutral carrier dilution!) on the 5 HELD-OUT + 3 OOD clips!
    PROBES = {
        "style": "\n\nAnswer in one word. Visual medium (anime or live-action):",
        "setting": "\n\nAnswer in one word. Primary location/setting (rooftop, street, water, forest, indoor, snow, studio, sky):",
        "time": "\n\nAnswer in one word. Time of day (night, day, dusk, dawn):",
        "action": "\n\nAnswer in one word. Main action verb (fighting, running, crashing, splashing, leaping, breaking, riding, kicking):",
        "open_shot": "\n\nWrite the very first descriptor word of the shot ([Shot 1]): [Shot 1]",
    }

    # Load DiT Block 30 txt_readout features (index 6 in HOOK_BLOCKS=[0,5,10,15,20,25,30,35,40,45,49])
    with safe_open(str(OUT_DIR / "dit_activations.safetensors"), framework="pt") as f:
        X_off = torch.stack([f.get_tensor(f"{x['id']}__dit_s001_txt_readout")[6].float() for x in official]).to("cuda:0")
        X_ood = torch.stack([f.get_tensor(f"{x['id']}__dit_s001_txt_readout")[6].float() for x in ood_items]).to("cuda:0")
    X_tr, X_he = X_off[train_idx], X_off[held_idx]

    probe_results = {}
    for pname, psuffix in PROBES.items():
        print("\n" + "=" * 95)
        print(f"PLATO'S KEY LAYER-50->63 PROBE: '{pname}'  (suffix={psuffix.strip()!r})")
        print("=" * 95)

        # Extract true donor h50 at the final prompt token for all 25 official + 3 OOD clips
        Y_off_list = []
        for it in official:
            ids = tok(f"Video description:\n{it['caption']}{psuffix}", return_tensors="pt").input_ids.to("cuda:0")
            pos = torch.arange(0, ids.shape[1], device="cuda:0")
            h = head_lm(input_ids=ids, use_cache=False, cache_position=pos).last_hidden_state[0, -1].float()
            Y_off_list.append(h)
        Y_off = torch.stack(Y_off_list, dim=0)  # [25, 5120]

        Y_ood_list = []
        for it in ood_items:
            ids = tok(f"Video description:\n{it['caption']}{psuffix}", return_tensors="pt").input_ids.to("cuda:0")
            pos = torch.arange(0, ids.shape[1], device="cuda:0")
            h = head_lm(input_ids=ids, use_cache=False, cache_position=pos).last_hidden_state[0, -1].float()
            Y_ood_list.append(h)
        Y_ood = torch.stack(Y_ood_list, dim=0)

        # Fit Procrustes (r=12) and Ridge (a=0.5) ONLY on the 20 training clips!
        mx_p, my_p, W_p = fit_procrustes(X_tr, Y_off[train_idx], rank=12)
        mx_r, my_r, W_r = fit_ridge(X_tr, Y_off[train_idx], alpha=0.5)

        Y_he_proc = my_p + (X_he - mx_p) @ W_p
        Y_he_ridge = my_r + (X_he - mx_r) @ W_r
        Y_ood_proc = my_p + (X_ood - mx_p) @ W_p
        Y_ood_ridge = my_r + (X_ood - mx_r) @ W_r

        # Evaluate on 5 HELD-OUT + 3 OOD clips
        recs = []
        for grp, grp_items, Y_true, Y_p, Y_r in [
            ("HELDOUT", [official[i] for i in held_idx], Y_off[held_idx], Y_he_proc, Y_he_ridge),
            ("OOD", ood_items, Y_ood, Y_ood_proc, Y_ood_ridge),
        ]:
            for j, it in enumerate(grp_items):
                t_or = standalone_tail_readout(tail_lm, lm_head, tok, Y_true[j], 4)
                t_pr = standalone_tail_readout(tail_lm, lm_head, tok, Y_p[j], 4)
                t_ri = standalone_tail_readout(tail_lm, lm_head, tok, Y_r[j], 4)
                ccos_p = F.cosine_similarity((Y_p[j:j+1] - my_p), (Y_true[j:j+1] - my_p)).item()
                ccos_r = F.cosine_similarity((Y_r[j:j+1] - my_r), (Y_true[j:j+1] - my_r)).item()
                print(
                    f"  [{grp:7s}] {it['id']:17s} | "
                    f"Oracle={t_or[0][0]:11s}({t_or[0][1]:.2f}) | "
                    f"Procrustes(c={ccos_p:+.2f})={t_pr[0][0]:11s}({t_pr[0][1]:.2f})/{t_pr[1][0]} | "
                    f"Ridge(c={ccos_r:+.2f})={t_ri[0][0]:11s}({t_ri[0][1]:.2f})/{t_ri[1][0]}"
                )
                recs.append({
                    "group": grp, "id": it["id"], "style": it["style"],
                    "ccos_proc": ccos_p, "ccos_ridge": ccos_r,
                    "oracle_top4": t_or, "proc_top4": t_pr, "ridge_top4": t_ri,
                })
        probe_results[pname] = recs

    # 3. BONUS: What if we do FULL 16-TOKEN AUTOREGRESSIVE GENERATION FROM JUST THE 14-LAYER TAIL?
    # Wait: test standalone 1-token -> multi-token ONLY through layers 50..63 vs steering layer 50 at every step?
    # Even cleaner: test multi-token prompt generation when swapping at layer 50 using `elicit_last8` WITHOUT a contradicting "A video clip." prefix
    # (just passing the 8 swapped layer-50 tokens directly into tail_lm to seed tail_cache, and empty/BOS head_cache!)
    print("\n" + "=" * 95)
    print("TEST 3: STANDALONE TAIL-ONLY DECODING (SEEDING tail_cache WITH 8 SWAPPED LAYER-50 TOKENS, NO 'A video clip.' BIAS)")
    print("=" * 95)
    with safe_open(str(OUT_DIR / "text_states.safetensors"), framework="pt") as f_te, \
         safe_open(str(OUT_DIR / "mapped_predictions.safetensors"), framework="pt") as f_mp:

        def decode_from_h50_prefix(h50_prefix: torch.Tensor, max_new: int = 32):
            # h50_prefix: [K, 5120] -> seeds tail_cache directly!
            # Subsequent tokens enter head_lm with ONLY their own generated tokens (NO "A video clip." prefix!)
            # and attend to [h50_prefix | generated] in layers 50..63!
            K = h50_prefix.shape[0]
            h50 = h50_prefix.unsqueeze(0).to(device="cuda:0", dtype=torch.bfloat16)
            tc = DynamicCache()
            hc = DynamicCache()
            pos_t = torch.arange(0, K, device="cuda:0")
            out = tail_lm(inputs_embeds=h50, past_key_values=tc, use_cache=True, cache_position=pos_t).last_hidden_state
            nxt = int(torch.argmax(lm_head(out[:, -1:, :])[0, 0]).item())
            gen = [nxt]
            for step in range(1, max_new):
                if nxt in (tok.eos_token_id, 151645, 151643):
                    break
                tok_t = torch.tensor([[nxt]], device="cuda:0")
                pos_h = torch.tensor([step - 1], device="cuda:0")
                pos_tail = torch.tensor([K + step - 1], device="cuda:0")
                h_step = head_lm(input_ids=tok_t, past_key_values=hc, use_cache=True, cache_position=pos_h).last_hidden_state
                o_step = tail_lm(inputs_embeds=h_step, past_key_values=tc, use_cache=True, cache_position=pos_tail).last_hidden_state
                nxt = int(torch.argmax(lm_head(o_step[:, -1:, :])[0, 0]).item())
                if nxt in (tok.eos_token_id, 151645, 151643):
                    break
                gen.append(nxt)
            return tok.decode(gen, skip_special_tokens=True).replace("\n", " ").strip()

        free_decodes = []
        for idx, it in enumerate([official[i] for i in held_idx]):
            cid = it["id"]
            or_txt = decode_from_h50_prefix(f_te.get_tensor(f"{cid}__elicit_last8"))
            pr_txt = decode_from_h50_prefix(f_mp.get_tensor("procrustes_elicit_last8_held")[idx])
            ri_txt = decode_from_h50_prefix(f_mp.get_tensor("ridge_elicit_last8_held")[idx])
            print(f"\n  {cid} ({it['style']}):")
            print(f"    TRUE      : {it['caption'][:140]}...")
            print(f"    ORACLE-8  : [Shot 1] {or_txt}")
            print(f"    PROCRUSTES: [Shot 1] {pr_txt}")
            print(f"    RIDGE     : [Shot 1] {ri_txt}")
            free_decodes.append({"id": cid, "style": it["style"], "oracle": or_txt, "procrustes": pr_txt, "ridge": ri_txt})

    with open(OUT_DIR / "tail_probe_results.json", "w") as f:
        json.dump({"probes": probe_results, "free_decodes": free_decodes}, f, indent=2)
    print(f"\nFinished all tail probes & decodes in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
