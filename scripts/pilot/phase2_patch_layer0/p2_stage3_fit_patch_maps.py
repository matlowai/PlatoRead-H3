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
DEVICE = torch.device("cuda:0")
TARGETS = ["vit_emb", "vit_ds0", "vit_ds1", "vit_ds2"]


def eval_patch_metrics(Y_pred: torch.Tensor, Y_true: torch.Tensor, mu_y: torch.Tensor):
    # Y_pred, Y_true: [M, 5120]
    raw_cos = F.cosine_similarity(Y_pred, Y_true, dim=-1).mean().item()
    c_cos = F.cosine_similarity(Y_pred - mu_y, Y_true - mu_y, dim=-1).mean().item()
    ss_res = ((Y_pred - Y_true) ** 2).sum().item()
    ss_tot = ((Y_true - mu_y) ** 2).sum().item()
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"raw_cos": raw_cos, "c_cos": c_cos, "r2": r2}


def fit_procrustes_full(X_tr: torch.Tensor, Y_tr: torch.Tensor):
    """Exact closed-form Orthogonal Procrustes + global scale + centering on GPU."""
    mu_x = X_tr.mean(dim=0, keepdim=True)
    mu_y = Y_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    C = Xc.T @ Yc  # [dx, dy]
    U, S, Vh = torch.linalg.svd(C, full_matrices=False)
    Q = U @ Vh  # [dx, dy] with orthonormal columns (dy <= dx)
    scale = S.sum() / (Xc * Xc).sum().clamp_min(1e-12)
    W = scale * Q
    return mu_x, mu_y, W


def fit_ridge_primal(X_tr: torch.Tensor, Y_tr: torch.Tensor, alpha: float):
    """Exact primal closed-form Ridge on GPU: (Xc^T Xc + lam I) W = Xc^T Yc."""
    mu_x = X_tr.mean(dim=0, keepdim=True)
    mu_y = Y_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    XtX = Xc.T @ Xc  # [dx, dx]
    mean_diag = XtX.diagonal().mean().clamp_min(1e-8)
    XtX.diagonal().add_(alpha * mean_diag)
    XtY = Xc.T @ Yc  # [dx, dy]
    W = torch.linalg.solve(XtX, XtY)
    return mu_x, mu_y, W


@torch.no_grad()
def main():
    t0 = time.time()
    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)

    train_items = [x for x in items if x["split"] == "train"]
    held_items = [x for x in items if x["split"] == "heldout"]
    ood_items = [x for x in items if x["split"] == "ood"]
    test_items = held_items + ood_items
    print(f"Patch alignment: train={len(train_items)} videos ({len(train_items)*1215} patches), heldout={len(held_items)}, ood={len(ood_items)}")

    f_vit = safe_open(str(OUT_DIR / "patch_vit_targets.safetensors"), framework="pt")
    f_dit = safe_open(str(OUT_DIR / "patch_dit_feats.safetensors"), framework="pt")

    def load_stack(group, handle, key_fn):
        return torch.cat([key_fn(handle, x["id"]) for x in group], dim=0).float().to(DEVICE)

    # Load features
    print("Loading patch feature stacks onto GPU ...")
    X_vae_tr = load_stack(train_items, f_dit, lambda h, cid: h.get_tensor(f"{cid}__vae_p3x3"))
    X_vae_te = load_stack(test_items, f_dit, lambda h, cid: h.get_tensor(f"{cid}__vae_p3x3"))

    X_b30_tr = load_stack(train_items, f_dit, lambda h, cid: h.get_tensor(f"{cid}__dit_b30"))
    X_b30_te = load_stack(test_items, f_dit, lambda h, cid: h.get_tensor(f"{cid}__dit_b30"))

    # Multi-depth [b10, b20, b30] -> [N, 16128]
    X_multi_tr = load_stack(
        train_items, f_dit,
        lambda h, cid: torch.cat([h.get_tensor(f"{cid}__dit_b10"), h.get_tensor(f"{cid}__dit_b20"), h.get_tensor(f"{cid}__dit_b30")], dim=-1),
    )
    X_multi_te = load_stack(
        test_items, f_dit,
        lambda h, cid: torch.cat([h.get_tensor(f"{cid}__dit_b10"), h.get_tensor(f"{cid}__dit_b20"), h.get_tensor(f"{cid}__dit_b30")], dim=-1),
    )

    # Use last 2 of the 20 train videos (18 train / 2 internal val) ONLY to pick Ridge alpha (ZERO peeking at heldout!)
    n_iv_tr = 18 * 1215

    saved_preds = {}
    metrics_report = {}

    for tname in TARGETS:
        Y_tr = load_stack(train_items, f_vit, lambda h, cid: h.get_tensor(f"{cid}__{tname}"))
        Y_te = load_stack(test_items, f_vit, lambda h, cid: h.get_tensor(f"{cid}__{tname}"))
        Y_he_true = Y_te[: len(held_items) * 1215]
        Y_ood_true = Y_te[len(held_items) * 1215 :]
        mu_y_tr = Y_tr.mean(dim=0, keepdim=True)

        print(f"\n=== Target: {tname} (train patches={Y_tr.shape[0]}, dim={Y_tr.shape[1]}) ===")
        metrics_report[tname] = {}

        # 1. Raw VAE 3x3 control (Ridge)
        best_a_vae = max(
            [0.05, 0.2, 1.0, 5.0],
            key=lambda a: eval_patch_metrics(
                (lambda mx, my, W: my + (X_vae_tr[n_iv_tr:] - mx) @ W)(*fit_ridge_primal(X_vae_tr[:n_iv_tr], Y_tr[:n_iv_tr], a)),
                Y_tr[n_iv_tr:], Y_tr[:n_iv_tr].mean(0, keepdim=True)
            )["r2"],
        )
        mx, my, W = fit_ridge_primal(X_vae_tr, Y_tr, best_a_vae)
        P_vae = my + (X_vae_te - mx) @ W
        m_he = eval_patch_metrics(P_vae[: len(held_items) * 1215], Y_he_true, mu_y_tr)
        m_ood = eval_patch_metrics(P_vae[len(held_items) * 1215 :], Y_ood_true, mu_y_tr)
        print(f"  raw_vae_ridge(a={best_a_vae:4.2f})   | HELDOUT: rawCos={m_he['raw_cos']:.3f} cCos={m_he['c_cos']:.3f} R2={m_he['r2']:+.3f} | OOD: cCos={m_ood['c_cos']:.3f} R2={m_ood['r2']:+.3f}")
        metrics_report[tname]["raw_vae"] = {"alpha": best_a_vae, "heldout": m_he, "ood": m_ood}
        for j, it in enumerate(test_items):
            saved_preds[f"{it['id']}__raw_vae__{tname}"] = P_vae[j*1215:(j+1)*1215].to(torch.bfloat16).cpu()

        # 2. Pure Plato's Key Procrustes (DiT Block 30 -> target, ZERO hyperparameters!)
        mx, my, W = fit_procrustes_full(X_b30_tr, Y_tr)
        P_proc = my + (X_b30_te - mx) @ W
        m_he = eval_patch_metrics(P_proc[: len(held_items) * 1215], Y_he_true, mu_y_tr)
        m_ood = eval_patch_metrics(P_proc[len(held_items) * 1215 :], Y_ood_true, mu_y_tr)
        print(f"  plato_procrustes_b30  | HELDOUT: rawCos={m_he['raw_cos']:.3f} cCos={m_he['c_cos']:.3f} R2={m_he['r2']:+.3f} | OOD: cCos={m_ood['c_cos']:.3f} R2={m_ood['r2']:+.3f}")
        metrics_report[tname]["procrustes_b30"] = {"heldout": m_he, "ood": m_ood}
        for j, it in enumerate(test_items):
            saved_preds[f"{it['id']}__procrustes_b30__{tname}"] = P_proc[j*1215:(j+1)*1215].to(torch.bfloat16).cpu()

        # 3. Single-block Ridge (DiT Block 30 -> target)
        best_a_b30 = max(
            [0.2, 1.0, 5.0, 20.0],
            key=lambda a: eval_patch_metrics(
                (lambda mx, my, W: my + (X_b30_tr[n_iv_tr:] - mx) @ W)(*fit_ridge_primal(X_b30_tr[:n_iv_tr], Y_tr[:n_iv_tr], a)),
                Y_tr[n_iv_tr:], Y_tr[:n_iv_tr].mean(0, keepdim=True)
            )["r2"],
        )
        mx, my, W = fit_ridge_primal(X_b30_tr, Y_tr, best_a_b30)
        P_b30 = my + (X_b30_te - mx) @ W
        m_he = eval_patch_metrics(P_b30[: len(held_items) * 1215], Y_he_true, mu_y_tr)
        m_ood = eval_patch_metrics(P_b30[len(held_items) * 1215 :], Y_ood_true, mu_y_tr)
        print(f"  ridge_b30(a={best_a_b30:5.2f})    | HELDOUT: rawCos={m_he['raw_cos']:.3f} cCos={m_he['c_cos']:.3f} R2={m_he['r2']:+.3f} | OOD: cCos={m_ood['c_cos']:.3f} R2={m_ood['r2']:+.3f}")
        metrics_report[tname]["ridge_b30"] = {"alpha": best_a_b30, "heldout": m_he, "ood": m_ood}
        for j, it in enumerate(test_items):
            saved_preds[f"{it['id']}__ridge_b30__{tname}"] = P_b30[j*1215:(j+1)*1215].to(torch.bfloat16).cpu()

        # 4. Multi-depth Ridge (DiT Blocks 10+20+30 -> target)
        best_a_m = max(
            [1.0, 5.0, 20.0, 50.0],
            key=lambda a: eval_patch_metrics(
                (lambda mx, my, W: my + (X_multi_tr[n_iv_tr:] - mx) @ W)(*fit_ridge_primal(X_multi_tr[:n_iv_tr], Y_tr[:n_iv_tr], a)),
                Y_tr[n_iv_tr:], Y_tr[:n_iv_tr].mean(0, keepdim=True)
            )["r2"],
        )
        mx, my, W = fit_ridge_primal(X_multi_tr, Y_tr, best_a_m)
        P_m = my + (X_multi_te - mx) @ W
        m_he = eval_patch_metrics(P_m[: len(held_items) * 1215], Y_he_true, mu_y_tr)
        m_ood = eval_patch_metrics(P_m[len(held_items) * 1215 :], Y_ood_true, mu_y_tr)
        print(f"  ridge_multi(a={best_a_m:5.2f})  | HELDOUT: rawCos={m_he['raw_cos']:.3f} cCos={m_he['c_cos']:.3f} R2={m_he['r2']:+.3f} | OOD: cCos={m_ood['c_cos']:.3f} R2={m_ood['r2']:+.3f}")
        metrics_report[tname]["ridge_multi"] = {"alpha": best_a_m, "heldout": m_he, "ood": m_ood}
        for j, it in enumerate(test_items):
            saved_preds[f"{it['id']}__ridge_multi__{tname}"] = P_m[j*1215:(j+1)*1215].to(torch.bfloat16).cpu()

        del Y_tr, Y_te, P_vae, P_proc, P_b30, P_m
        torch.cuda.empty_cache()

    save_file(saved_preds, str(OUT_DIR / "patch_mapped_preds.safetensors"))
    with open(OUT_DIR / "patch_alignment_metrics.json", "w") as f:
        json.dump(metrics_report, f, indent=2)
    print(f"\nSaved mapped patch predictions & metrics in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
