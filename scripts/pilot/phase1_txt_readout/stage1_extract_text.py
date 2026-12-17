import json
import os
import re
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
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLModel, Qwen3VLProcessor

from musubi_tuner.minimax_h3.text_encoder import (
    H3Presentation,
    encode_h3_presentation,
    load_h3_text_encoder,
)

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
OUT_DIR.mkdir(parents=True, exist_ok=True)

H3_SNAP = Path("/mnt/weights/ai/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe")
TE_PATH = Path("/mnt/weights/ai/comfyui/models/text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors").resolve()

HELDOUT_IDS = {
    "p5b_windowcrash",
    "p5b_wavepier",
    "anime_rooftop",
    "p5b_wallrunanime",
    "p5b_wolflunge",
}

OOD_RUNG_KEYS = {
    "S2_N01": "S2_N01__rg_native_flow__864x480_124",
    "S2_N06": "S2_N06__rg_native_flow__864x480_124",
    "E033": "E033__rg_native_flow__864x480_124",
}

ELICIT_PREFIX = "Study this video description carefully:\n"
ELICIT_SUFFIX = "\n\nNow write a concise one-sentence video prompt describing the style, setting, subject, and action:\n[Shot 1]"
NEUTRAL_CARRIER_TEXT = f"{ELICIT_PREFIX}A video clip.{ELICIT_SUFFIX}"


def normalize_caption(cap: str) -> str:
    cap = cap.strip()
    if cap.startswith("integrated_multimodal_description:"):
        cap = cap[len("integrated_multimodal_description:"):].strip()
    return cap


def infer_style(cap: str) -> str:
    low = cap.lower()
    if "2d anime" in low or "cel-shaded" in low:
        return "anime"
    return "live_action"


def build_manifest() -> list[dict]:
    items = []
    # 1. 19 official H3 action clips from h3_pairs/v1_1
    with open("/mnt/weights/ai/datasets/h3_pairs/v1_1/manifest.jsonl") as f:
        for line in f:
            r = json.loads(line)
            clip_id = r["sample_id"].replace("__pair", "")
            cap = normalize_caption(r["caption"])
            items.append({
                "id": clip_id,
                "source": "h3_pairs_v1_1",
                "split": "heldout" if clip_id in HELDOUT_IDS else "train",
                "style": infer_style(cap),
                "latent_path": r["latent_path"],
                "latent_key": "latent",
                "caption": cap,
            })

    # 2. 6 official H3 anime clips + 3 bonus OOD clips from run_g_dataset_flow
    rung_cache = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/run_g_dataset_flow/cache/864x480_124")
    with open("/mnt/weights/ai/datasets/h3_motion_clock_phase2/run_g_dataset_flow/train_864x480_124.jsonl") as f:
        for line in f:
            r = json.loads(line)
            vp = r["video_path"]
            if "native_flow" not in vp:
                continue
            stem = Path(vp).stem
            lat_file = rung_cache / f"{stem}_00000-124_0864x0480_mmh3.safetensors"
            if stem.startswith("anime_"):
                clip_id = stem.split("__")[0]
                cap = normalize_caption(r["caption"])
                items.append({
                    "id": clip_id,
                    "source": "run_g_anime",
                    "split": "heldout" if clip_id in HELDOUT_IDS else "train",
                    "style": infer_style(cap),
                    "latent_path": str(lat_file),
                    "latent_key": "latents_37x30x54_float32",
                    "caption": cap,
                })
            else:
                for ood_id, ood_stem in OOD_RUNG_KEYS.items():
                    if stem == ood_stem:
                        cap = normalize_caption(r["caption"])
                        items.append({
                            "id": ood_id,
                            "source": "run_g_ood",
                            "split": "ood",
                            "style": "live_action",
                            "latent_path": str(lat_file),
                            "latent_key": "latents_37x30x54_float32",
                            "caption": cap,
                        })

    # Verify splits
    n_train = sum(x["split"] == "train" for x in items)
    n_held = sum(x["split"] == "heldout" for x in items)
    n_ood = sum(x["split"] == "ood" for x in items)
    print(f"Manifest built: total={len(items)} (train={n_train}, heldout={n_held}, ood={n_ood})")
    assert n_train == 20 and n_held == 5 and n_ood == 3, f"Unexpected counts: {n_train}, {n_held}, {n_ood}"
    return items


def chunk_pool(h: torch.Tensor, k: int = 8) -> torch.Tensor:
    # h: [L, D] -> [k, D]
    L, D = h.shape
    edges = torch.linspace(0, L, k + 1).long()
    out = []
    for i in range(k):
        a, b = int(edges[i]), max(int(edges[i + 1]), int(edges[i]) + 1)
        b = min(b, L)
        a = min(a, L - 1)
        out.append(h[a:b].float().mean(dim=0))
    return torch.stack(out, dim=0)


def main():
    t0 = time.time()
    items = build_manifest()
    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(items, f, indent=2)

    # Monkey-patch H3_REPO_ID in text_encoder module to local offline snapshot so load_h3_text_encoder stays 100% offline
    import musubi_tuner.minimax_h3.text_encoder as te_mod
    te_mod.H3_REPO_ID = str(H3_SNAP)

    print(f"Loading processor from {H3_SNAP}/processor ...")
    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    print(f"Loading H3 50-layer NVFP4 text encoder from {TE_PATH} onto cuda:0 ...")
    te = load_h3_text_encoder(TE_PATH, device="cuda:0", dtype=torch.bfloat16)
    print(f"Text encoder loaded in {time.time() - t0:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    tensors = {}

    def encode_text(text: str):
        pres = H3Presentation(text=text, processor_text=text)
        h, tags = encode_h3_presentation(processor, te, pres)
        return h.detach().cpu(), tags.detach().cpu()

    # Encode uncond (" ") and neutral DiT probe ("A video clip showing an action scene.") and neutral Plato's Key carrier
    for name, txt in [
        ("uncond", " "),
        ("probe_neutral", "A video clip showing an action scene."),
        ("carrier_elicit", NEUTRAL_CARRIER_TEXT),
    ]:
        h, tags = encode_text(txt)
        tensors[f"special_{name}_full"] = h.to(torch.bfloat16)
        tensors[f"special_{name}_tags"] = tags
        print(f"Encoded special '{name}': shape={tuple(h.shape)}")

    # Encode each clip
    for idx, item in enumerate(items):
        cid = item["id"]
        cap = item["caption"]
        h_raw, tags_raw = encode_text(cap)
        tensors[f"{cid}__raw_mean"] = h_raw.float().mean(dim=0)
        tensors[f"{cid}__raw_last"] = h_raw[-1].float()
        tensors[f"{cid}__raw_chunks8"] = chunk_pool(h_raw, 8)
        tensors[f"{cid}__raw_full"] = h_raw.to(torch.bfloat16)
        tensors[f"{cid}__raw_tags"] = tags_raw

        # Elicitation prompt for Plato's Key layer-50->63 tail swap
        elicit_txt = f"{ELICIT_PREFIX}{cap}{ELICIT_SUFFIX}"
        h_el, _ = encode_text(elicit_txt)
        tensors[f"{cid}__elicit_last1"] = h_el[-1].float()
        tensors[f"{cid}__elicit_last8"] = h_el[-8:].float()

        # Also encode short first-sentence style/setting/subject lead (for cleaner signal check!)
        first_sent = cap.split("\n")[0]
        h_s1, _ = encode_text(first_sent)
        tensors[f"{cid}__s1_mean"] = h_s1.float().mean(dim=0)
        tensors[f"{cid}__s1_last"] = h_s1[-1].float()

        if (idx + 1) % 7 == 0 or idx == len(items) - 1:
            print(f"[{idx+1}/{len(items)}] {cid}: raw_len={h_raw.shape[0]}, elicit_len={h_el.shape[0]}")

    out_path = OUT_DIR / "text_states.safetensors"
    save_file(tensors, str(out_path))
    print(f"Saved {len(tensors)} tensors to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
