import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
HOOK_BLOCKS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49]
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def fit_procrustes(X_tr: torch.Tensor, Y_tr: torch.Tensor, rank: int):
    """Stanford Plato's Key: centering + top-r PCA + Orthogonal Procrustes rotation + global scalar."""
    mu_x = X_tr.mean(dim=0, keepdim=True)
    mu_y = Y_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y

    r = min(rank, Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1])
    _, _, Vxh = torch.linalg.svd(Xc, full_matrices=False)
    _, _, Vyh = torch.linalg.svd(Yc, full_matrices=False)
    Ux = Vxh[:r].T  # [dx, r]
    Uy = Vyh[:r].T  # [dy, r]

    Zx = Xc @ Ux    # [N, r]
    Zy = Yc @ Uy    # [N, r]

    # Orthogonal Procrustes: min_{Q in O(r), s>0} || s * Zx @ Q - Zy ||_F^2
    U, S, Vh = torch.linalg.svd(Zx.T @ Zy, full_matrices=False)
    Q = U @ Vh      # [r, r]
    denom = (Zx * Zx).sum().clamp_min(1e-12)
    scale = S.sum() / denom

    # Combined linear operator W = scale * Ux @ Q @ Uy.T
    W = scale * (Ux @ Q @ Uy.T)  # [dx, dy]
    return mu_x, mu_y, W


def fit_ridge(X_tr: torch.Tensor, Y_tr: torch.Tensor, alpha: float):
    """Dual closed-form Ridge regression (exact, fast for N << D)."""
    mu_x = X_tr.mean(dim=0, keepdim=True)
    mu_y = Y_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    # Scale alpha relative to mean squared norm of Xc for consistent regularization across layers
    avg_norm2 = (Xc * Xc).sum(dim=1).mean().clamp_min(1e-8)
    lam = alpha * avg_norm2
    K = Xc @ Xc.T + lam * torch.eye(Xc.shape[0], device=Xc.device, dtype=Xc.dtype)
    dual = torch.linalg.solve(K, Yc)  # [N, dy]
    W = Xc.T @ dual  # [dx, dy]
    return mu_x, mu_y, W


def eval_loocv(X: torch.Tensor, Y: torch.Tensor, styles: list[str], method: str, param: float):
    """Strict Leave-One-Out Cross-Validation over N samples."""
    N = X.shape[0]
    preds = torch.zeros_like(Y)
    centered_cos = []
    raw_cos = []
    margins = []
    ranks = []
    style_correct = 0

    for i in range(N):
        mask = torch.ones(N, dtype=torch.bool, device=X.device)
        mask[i] = False
        X_tr, Y_tr = X[mask], Y[mask]
        if method == "procrustes":
            mu_x, mu_y, W = fit_procrustes(X_tr, Y_tr, int(param))
        else:
            mu_x, mu_y, W = fit_ridge(X_tr, Y_tr, float(param))

        y_hat = mu_y + (X[i:i+1] - mu_x) @ W  # [1, dy]
        preds[i] = y_hat[0]

        # Centered cosine against ALL N true vectors (centered by train mean mu_y!)
        yc_all = Y - mu_y
        yh_c = y_hat - mu_y
        sims = F.cosine_similarity(yh_c, yc_all, dim=-1)  # [N]
        c_true = sims[i].item()
        centered_cos.append(c_true)
        raw_cos.append(F.cosine_similarity(y_hat, Y[i:i+1], dim=-1).item())
        other_mean = sims[mask].mean().item()
        margins.append(c_true - other_mean)

        # Rank of true prompt among all N (1 = best)
        rank_i = int((sims > c_true).sum().item()) + 1
        ranks.append(rank_i)

        # Zero-shot style classification via nearest neighbor among the N-1 training prompts
        tr_sims = sims[mask]
        nn_idx = int(torch.argmax(tr_sims).item())
        tr_styles = [styles[j] for j in range(N) if j != i]
        if tr_styles[nn_idx] == styles[i]:
            style_correct += 1

    ranks_t = torch.tensor(ranks, dtype=torch.float32)
    return {
        "n": N,
        "centered_cos": float(sum(centered_cos) / N),
        "raw_cos": float(sum(raw_cos) / N),
        "margin": float(sum(margins) / N),
        "mean_rank": float(ranks_t.mean().item()),
        "top1": float((ranks_t <= 1).float().mean().item()),
        "top3": float((ranks_t <= 3).float().mean().item()),
        "top5": float((ranks_t <= 5).float().mean().item()),
        "style_acc": float(style_correct / N),
        "preds": preds,
    }


def main():
    t0 = time.time()
    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)

    official = [x for x in items if x["split"] in ("train", "heldout")]
    train_idx = [i for i, x in enumerate(official) if x["split"] == "train"]
    held_idx = [i for i, x in enumerate(official) if x["split"] == "heldout"]
    ood_items = [x for x in items if x["split"] == "ood"]
    styles = [x["style"] for x in official]

    print(f"Loaded {len(official)} official clips (train={len(train_idx)}, heldout={len(held_idx)}) + {len(ood_items)} OOD clips on {DEVICE}")

    # Load all tensors
    te_data = {}
    with safe_open(str(OUT_DIR / "text_states.safetensors"), framework="pt") as f:
        for k in f.keys():
            if not k.endswith("_full") and not k.endswith("_tags"):
                te_data[k] = f.get_tensor(k).float().to(DEVICE)

    dit_data = {}
    with safe_open(str(OUT_DIR / "dit_activations.safetensors"), framework="pt") as f:
        for k in f.keys():
            dit_data[k] = f.get_tensor(k).float().to(DEVICE)

    def stack_feat(group, suffix, block_idx=None, flatten=False):
        rows = []
        for x in group:
            t = dit_data[f"{x['id']}__{suffix}"]
            if block_idx is not None:
                t = t[block_idx]
            if flatten:
                t = t.flatten()
            rows.append(t)
        return torch.stack(rows, dim=0)

    def stack_text(group, suffix):
        return torch.stack([te_data[f"{x['id']}__{suffix}"] for x in group], dim=0)

    Y_raw_mean = stack_text(official, "raw_mean")
    Y_s1_mean = stack_text(official, "s1_mean")
    Y_elicit1 = stack_text(official, "elicit_last1")
    Y_elicit8 = stack_text(official, "elicit_last8")  # [25, 8, 5120]
    Y_chunks8 = stack_text(official, "raw_chunks8")   # [25, 8, 5120]

    print("\n" + "=" * 95)
    print("PART 1: 25-FOLD LOOCV — RAW VAE CONTROLS vs H3 DiT LAYERS (Target: Official Prompt Layer-50 Mean)")
    print("Chance baselines (N=25): Top-1 = 4.0%, Top-3 = 12.0%, Top-5 = 20.0%, MeanRank = 13.0, CentCos = 0.00")
    print("=" * 95)

    # First check raw VAE controls
    print("\n--- Control Baseline: Raw VAE Latents (NO DiT) ---")
    for ctrl in ["vae_ch_stats", "vae_t4", "vae_patch_stats", "vae_grid"]:
        X = stack_feat(official, ctrl)
        best_p = max(
            [eval_loocv(X, Y_raw_mean, styles, "procrustes", r) | {"param": r} for r in [4, 8, 12, 16]],
            key=lambda d: d["centered_cos"],
        )
        best_r = max(
            [eval_loocv(X, Y_raw_mean, styles, "ridge", a) | {"param": a} for a in [0.1, 0.5, 1.0, 3.0, 10.0]],
            key=lambda d: d["centered_cos"],
        )
        print(
            f"{ctrl:18s} (d={X.shape[1]:4d}) | "
            f"Procrustes(r={best_p['param']:2d}): cCos={best_p['centered_cos']:+.3f} Top1={best_p['top1']*100:4.1f}% Top5={best_p['top5']*100:4.1f}% Rank={best_p['mean_rank']:4.1f} Style={best_p['style_acc']*100:4.1f}% | "
            f"Ridge(a={best_r['param']:4.1f}): cCos={best_r['centered_cos']:+.3f} Top1={best_r['top1']*100:4.1f}% Top5={best_r['top5']*100:4.1f}% Rank={best_r['mean_rank']:4.1f} Style={best_r['style_acc']*100:4.1f}%"
        )

    # Layer-by-layer sweep across H3 DiT blocks (both sigmas, vid_mean vs vid_t4 vs txt_readout)
    best_overall = None
    summary_rows = []
    for sig_tag in ["s001", "s300"]:
        for stream, flat in [("vid_mean", False), ("txt_readout", False), ("vid_t4", True)]:
            print(f"\n--- H3 DiT {sig_tag} | stream={stream} ---")
            for bi, bnum in enumerate(HOOK_BLOCKS):
                X = stack_feat(official, f"dit_{sig_tag}_{stream}", block_idx=bi, flatten=flat)
                best_p = max(
                    [eval_loocv(X, Y_raw_mean, styles, "procrustes", r) | {"param": r} for r in [4, 8, 12, 16]],
                    key=lambda d: d["centered_cos"],
                )
                best_r = max(
                    [eval_loocv(X, Y_raw_mean, styles, "ridge", a) | {"param": a} for a in [0.1, 0.5, 1.0, 3.0, 10.0]],
                    key=lambda d: d["centered_cos"],
                )
                print(
                    f"  Block {bnum:2d} | "
                    f"Procrustes(r={best_p['param']:2d}): cCos={best_p['centered_cos']:+.3f} Top1={best_p['top1']*100:4.1f}% Top3={best_p['top3']*100:4.1f}% Top5={best_p['top5']*100:4.1f}% Rank={best_p['mean_rank']:4.1f} Style={best_p['style_acc']*100:4.1f}% | "
                    f"Ridge(a={best_r['param']:4.1f}): cCos={best_r['centered_cos']:+.3f} Top1={best_r['top1']*100:4.1f}% Top3={best_r['top3']*100:4.1f}% Top5={best_r['top5']*100:4.1f}% Rank={best_r['mean_rank']:4.1f} Style={best_r['style_acc']*100:4.1f}%"
                )
                row = {
                    "sig": sig_tag, "stream": stream, "block_idx": bi, "block_num": bnum, "flat": flat,
                    "proc": {k: v for k, v in best_p.items() if k != "preds"},
                    "ridge": {k: v for k, v in best_r.items() if k != "preds"},
                }
                summary_rows.append(row)
                for mname, res in [("procrustes", best_p), ("ridge", best_r)]:
                    cand = (res["centered_cos"], mname, sig_tag, stream, bi, bnum, flat, res["param"], res)
                    if best_overall is None or cand[0] > best_overall[0]:
                        best_overall = cand

    _, best_m, best_sig, best_stream, best_bi, best_bnum, best_flat, best_param, best_res = best_overall
    print("\n" + "=" * 95)
    print(f"BEST LOOCV CONFIG: {best_m} (param={best_param}) on DiT {best_sig} {best_stream} Block {best_bnum}")
    print(
        f"  cCos={best_res['centered_cos']:+.3f}, rawCos={best_res['raw_cos']:.4f}, margin={best_res['margin']:+.3f}, "
        f"Top1={best_res['top1']*100:.1f}%, Top3={best_res['top3']*100:.1f}%, Top5={best_res['top5']*100:.1f}%, "
        f"MeanRank={best_res['mean_rank']:.2f}/25, StyleAcc={best_res['style_acc']*100:.1f}%"
    )
    print("=" * 95)

    # Also test best block on elicit_last1 and s1_mean targets!
    X_best = stack_feat(official, f"dit_{best_sig}_{best_stream}", block_idx=best_bi, flatten=best_flat)
    X_best_proc = X_best
    print("\n--- Best DiT Feature on Alternative Layer-50 Targets (25-fold LOOCV) ---")
    for tname, Y_t in [("raw_mean", Y_raw_mean), ("s1_mean (visual shot lead)", Y_s1_mean), ("elicit_last1 (swap slot)", Y_elicit1)]:
        rp = max([eval_loocv(X_best, Y_t, styles, "procrustes", r) | {"param": r} for r in [4, 8, 12, 16]], key=lambda d: d["centered_cos"])
        rr = max([eval_loocv(X_best, Y_t, styles, "ridge", a) | {"param": a} for a in [0.1, 0.5, 1.0, 3.0, 10.0]], key=lambda d: d["centered_cos"])
        print(
            f"  Target {tname:26s} | "
            f"Procrustes(r={rp['param']:2d}): cCos={rp['centered_cos']:+.3f} Top1={rp['top1']*100:4.1f}% Top5={rp['top5']*100:4.1f}% Rank={rp['mean_rank']:4.1f} Style={rp['style_acc']*100:4.1f}% | "
            f"Ridge(a={rr['param']:4.1f}): cCos={rr['centered_cos']:+.3f} Top1={rr['top1']*100:4.1f}% Top5={rr['top5']*100:4.1f}% Rank={rr['mean_rank']:4.1f} Style={rr['style_acc']*100:4.1f}%"
        )

    # PART 2: STRICT 20-VIDEO FIT -> 5 HELD-OUT SIMILAR VIDEOS + 3 OOD VIDEOS!
    print("\n" + "=" * 95)
    print("PART 2: STRICT 20-VIDEO TRAIN -> 5 NEVER-SEEN SIMILAR VIDEOS + 3 OOD VIDEOS")
    print("=" * 95)
    X_tr = X_best[train_idx]
    X_he = X_best[held_idx]
    X_ood = stack_feat(ood_items, f"dit_{best_sig}_{best_stream}", block_idx=best_bi, flatten=best_flat)

    # Also test BOTH pure Procrustes (best r) AND Ridge (best a) on the 20-video fit!
    Y_tr_raw = Y_raw_mean[train_idx]
    Y_he_raw = Y_raw_mean[held_idx]
    Y_tr_el1 = Y_elicit1[train_idx]
    Y_tr_el8 = Y_elicit8[train_idx].reshape(len(train_idx), -1)  # [20, 8*5120]
    Y_tr_ch8 = Y_chunks8[train_idx].reshape(len(train_idx), -1)  # [20, 8*5120]

    train_items = [official[i] for i in train_idx]
    held_items = [official[i] for i in held_idx]

    saved_maps = {}
    for mname, fit_fn, param in [
        ("procrustes", fit_procrustes, 8),
        ("ridge", fit_ridge, 1.0),
    ]:
        mu_x, mu_y, W = fit_fn(X_tr, Y_tr_raw, param)
        print(f"\n>>> Method: {mname} (param={param}) fit ONLY on 20 training videos (feature: {best_sig} {best_stream} block {best_bnum})")
        Y_all_c = Y_raw_mean - mu_y
        Y_tr_c = Y_tr_raw - mu_y

        for grp_name, grp_items, X_g, has_true in [
            ("5 HELD-OUT OFFICIAL VIDEOS", held_items, X_he, True),
            ("3 BONUS OOD VIDEOS", ood_items, X_ood, False),
        ]:
            print(f"  [{grp_name}]")
            Y_hat = mu_y + (X_g - mu_x) @ W
            saved_maps[f"{mname}_raw_mean_{'held' if has_true else 'ood'}"] = Y_hat.cpu()
            for j, item in enumerate(grp_items):
                yh_c = Y_hat[j:j+1] - mu_y
                # Nearest neighbors ONLY in the 20 training videos (what similar prompts does it map to?)
                tr_sims = F.cosine_similarity(yh_c, Y_tr_c, dim=-1)
                top3_idx = torch.topk(tr_sims, 3).indices.tolist()
                nn_str = ", ".join(f"{train_items[k]['id']}({tr_sims[k].item():+.2f})" for k in top3_idx)
                if has_true:
                    # Also check centered cos + rank against ALL 25 official prompts (including its own unseen true prompt!)
                    all_sims = F.cosine_similarity(yh_c, Y_all_c, dim=-1)
                    true_pos = held_idx[j]
                    c_true = all_sims[true_pos].item()
                    r_true = int((all_sims > c_true).sum().item()) + 1
                    print(f"    {item['id']:18s} ({item['style']:11s}) | true cCos={c_true:+.3f} (rank {r_true:2d}/25) | top-3 train cousins: {nn_str}")
                else:
                    print(f"    {item['id']:18s} ({item['style']:11s}) | top-3 train cousins: {nn_str} | cap: {item['caption'][:55]}")

        # Fit & save elicit_last1, elicit_last8, and raw_chunks8 maps for Stage 4 & Stage 5!
        for target_name, Y_tr_target, reshape_k in [
            ("elicit_last1", Y_tr_el1, None),
            ("elicit_last8", Y_tr_el8, 8),
            ("raw_chunks8", Y_tr_ch8, 8),
        ]:
            mx, my, Wt = fit_fn(X_tr, Y_tr_target, param)
            for tag, X_g in [("held", X_he), ("ood", X_ood)]:
                pred = my + (X_g - mx) @ Wt
                if reshape_k is not None:
                    pred = pred.view(X_g.shape[0], reshape_k, 5120)
                saved_maps[f"{mname}_{target_name}_{tag}"] = pred.cpu()

    save_file(saved_maps, str(OUT_DIR / "mapped_predictions.safetensors"))
    with open(OUT_DIR / "loocv_summary.json", "w") as f:
        json.dump({
            "best": {
                "method": best_m, "sig": best_sig, "stream": best_stream,
                "block_idx": best_bi, "block_num": best_bnum, "param": best_param,
                "metrics": {k: v for k, v in best_res.items() if k != "preds"},
            },
            "rows": summary_rows,
        }, f, indent=2)
    print(f"\nSaved mapped predictions and summary in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
