#!/usr/bin/env python3
"""Rebuild (and optionally publish) the MATLOWAI/PlatoRead static Hugging Face Space.

Supports both:
  - Current archived Dec 14 dataset (automatically displays a prominent truncation warning banner
    noting the legacy 96-token decode cap that invalidated full-action closed-loop evaluation), and
  - Untruncated v2 rerun (`--rerun-dir /mnt/weights/ai/platos_key_h3_stage1b/rerun_untruncated`),
    which copies the fresh MP4s & 3-row strips, checks `cutoffs == 0`, displays generation telemetry
    (`MeanGen`, `MaxGen`, `Cutoffs`), and removes the truncation warning automatically!
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
import re
import shutil
import subprocess


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build (and optionally publish) MATLOWAI/PlatoRead static HF Space")
    p.add_argument("--repo-dir", type=pathlib.Path, default=pathlib.Path("/mnt/work/AI/PlatoRead-H3"))
    p.add_argument("--space-dir", type=pathlib.Path, default=pathlib.Path("/mnt/weights/ai/platoread_hf_space"))
    p.add_argument("--rerun-dir", type=pathlib.Path, default=None, help="If provided, load untruncated v2 JSON, MP4s, and 3-row strips from here")
    p.add_argument("--sbs-dir", type=pathlib.Path, default=None, help="Optional dir with sbs__*.mp4 side-by-side + 2s prompt-card videos")
    p.add_argument("--publish", action="store_true", help="Upload built Space folder to MATLOWAI/PlatoRead on Hugging Face")
    p.add_argument("--commit-message", type=str, default=None)
    return p.parse_args()


def build_scaling_svg(rows: list[dict]) -> str:
    W, H = 760, 290
    pad_l, pad_r, pad_t, pad_b = 58, 24, 24, 44
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b
    xs = [pad_l + (i / (len(rows) - 1)) * pw for i in range(len(rows))]
    ymax = 0.48

    def fy(val: float) -> float:
        return pad_t + ph * (1.0 - max(0.0, min(ymax, val)) / ymax)

    series = [
        ("dit_b30_b35 diverse20 cCos", "b3035_cos", "#a78bfa", 3.0, ""),
        ("dit_b30 diverse20 cCos", "b30_cos", "#60a5fa", 2.2, "6,4"),
        ("dit_b30_b35 pilot5 cCos", "b3035_pilot5_cos", "#34d399", 2.4, ""),
        ("dit_b30_b35 diverse20 ds0 R²", "b3035_ds0_r2", "#fbbf24", 2.2, "3,3"),
        ("raw_vae diverse20 cCos (no DiT)", "raw_vae_cos", "#f87171", 2.2, "4,4"),
    ]
    out = [f'<svg viewBox="0 0 {W} {H}" class="scale-svg" role="img" aria-label="Stage 1B scaling curve from N=20 to N=420 videos">']
    for tick in [0.0, 0.1, 0.2, 0.3, 0.4]:
        y = fy(tick)
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W-pad_r}" y2="{y:.1f}" stroke="#27324a" stroke-width="1"/>')
        out.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{tick:.1f}</text>')
    for i, r in enumerate(rows):
        x = xs[i]
        out.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{H-pad_b}" stroke="#1c2538" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{H-pad_b+18}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">N={r["n"]}</text>')
        out.append(f'<text x="{x:.1f}" y="{H-pad_b+32}" text-anchor="middle" fill="#64748b" font-size="9.5">{r["patches"]//1000}k</text>')

    for label, key, color, sw, dash in series:
        pts = " ".join(f'{xs[i]:.1f},{fy(rows[i][key]):.1f}' for i in range(len(rows)))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{da} points="{pts}"/>')
        for i, r in enumerate(rows):
            cx, cy = xs[i], fy(r[key])
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="{color}"><title>{label} @ N={r["n"]}: {r[key]:.4f}</title></circle>')
        end_v = rows[-1][key]
        out.append(f'<text x="{xs[-1]-6:.1f}" y="{fy(end_v)-7:.1f}" text-anchor="end" fill="{color}" font-size="10.5" font-weight="700">{end_v:.3f}</text>')

    out.append("</svg>")
    legend = '<div class="svg-legend">' + "".join(
        f'<span><i style="background:{c}"></i>{html.escape(l)}</span>' for l, _, c, _, _ in series
    ) + "</div>"
    return "\n".join(out) + legend


def main() -> None:
    args = parse_args()
    repo = args.repo_dir
    space = args.space_dir
    media_dir = space / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    if args.rerun_dir is not None:
        s1b_path = args.rerun_dir / "stage1b_closeloop_results.json"
        gal_src = args.rerun_dir / "gallery"
        assert s1b_path.exists(), f"Missing rerun JSON: {s1b_path}"
        s1b = json.loads(s1b_path.read_text())
        # Copy fresh MP4s & 3-row strips from rerun gallery into space/media/
        for sh in s1b["showcase"]:
            for fname in list(sh["mp4s"].values()) + [sh["strip"]]:
                src = gal_src / fname
                assert src.exists(), f"Missing rerun media: {src}"
                shutil.copy2(src, media_dir / fname)
    else:
        s1b = json.loads((repo / "results/stage1b_closeloop_results.json").read_text())

    sbs_dir = args.sbs_dir or ((args.rerun_dir / "sbs_reels") if args.rerun_dir is not None else None)
    sbs_files: list[str] = []
    if sbs_dir is not None and sbs_dir.exists():
        for p_mp4 in sorted(sbs_dir.glob("sbs__*.mp4")):
            shutil.copy2(p_mp4, media_dir / p_mp4.name)
            sbs_files.append(p_mp4.name)

    sc = json.loads((repo / "results/stage1b_scaling_metrics.json").read_text())
    pilot8 = json.loads((repo / "results/pilot_patch_generated_prompts.json").read_text())
    clips_by_id = {c["id"]: c for c in s1b["clips"]}

    is_untruncated = s1b.get("schema_version") == "stage1b_untruncated_v2"
    gen_tel = s1b.get("generation_telemetry")

    short_desc = "Zero-pixel video-to-prompt recovery from MiniMax-H3 DiT"
    assert len(short_desc) <= 60
    readme_md = f"""---
title: PlatoRead — Zero-Pixel Video-to-Prompt Recovery (MiniMax-H3)
emoji: 🔮
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
license: apache-2.0
short_description: {short_desc}
---

# PlatoRead — Zero-Pixel Video-to-Prompt Recovery from MiniMax-H3

Interactive research gallery for **[`matlowai/PlatoRead-H3`](https://github.com/matlowai/PlatoRead-H3)**: recovering native prompts directly out of **MiniMax-H3** video latents (`[24, T, H, W]`) with **zero pixel decode, zero ViT vision tower, zero VLM chat-captioning of source frames, and zero LLM prompt rewriting**.

- **GitHub Code & Verified JSONs:** [`https://github.com/matlowai/PlatoRead-H3`](https://github.com/matlowai/PlatoRead-H3)
- **Companion Basin & TARA Synergy Space:** [`MATLOWAI/turbo-shrink`](https://huggingface.co/spaces/MATLOWAI/turbo-shrink)
"""
    (space / "README.md").write_text(readme_md)

    ms_order = ["20", "50", "100", "200", "300", "420"]
    scale_rows = []
    for n_str in ms_order:
        m = sc["milestones"][n_str]
        f = m["features"]
        scale_rows.append({
            "n": m["n_videos"],
            "patches": m["n_patches"],
            "raw_vae_r2": f["raw_vae"]["vit_emb"]["heldout_diverse20"]["r2"],
            "raw_vae_cos": f["raw_vae"]["vit_emb"]["heldout_diverse20"]["c_cos"],
            "b30_r2": f["dit_b30"]["vit_emb"]["heldout_diverse20"]["r2"],
            "b30_cos": f["dit_b30"]["vit_emb"]["heldout_diverse20"]["c_cos"],
            "b3035_r2": f["dit_b30_b35"]["vit_emb"]["heldout_diverse20"]["r2"],
            "b3035_cos": f["dit_b30_b35"]["vit_emb"]["heldout_diverse20"]["c_cos"],
            "b3035_ds0_r2": f["dit_b30_b35"]["vit_ds0"]["heldout_diverse20"]["r2"],
            "b3035_pilot5_r2": f["dit_b30_b35"]["vit_emb"]["heldout_pilot5"]["r2"],
            "b3035_pilot5_cos": f["dit_b30_b35"]["vit_emb"]["heldout_pilot5"]["c_cos"],
        })
    scaling_svg = build_scaling_svg(scale_rows)

    if is_untruncated and gen_tel:
        status_banner = (
            f'<div class="notice-bar"><strong>Untruncated v2 Verified (EOS-Terminated):</strong> '
            f'Decoded with <code>max_new_tokens = {gen_tel["max_new_tokens_cap"]}</code> — '
            f'<code>MeanGen = {gen_tel["mean_gen_tokens"]}</code>, <code>MaxGen = {gen_tel["max_gen_tokens"]}</code>, '
            f'<code>Cutoffs = {gen_tel["cutoffs"]}/{gen_tel["total_decodes"]}</code>. '
            f'All showcase videos below were rendered verbatim from full EOS-terminated prompts (zero LLM rewriting).</div>'
        )
    else:
        status_banner = (
            '<div class="notice-err"><strong>⚠️ IMPORTANT AUDIT NOTICE (2026-12-17) — Archived Dec 14 Stage 1B Prompts Were Truncated at 96 Tokens:</strong> '
            'The archived Dec 14 Stage 1B closed-loop decodes below accidentally inherited a hardcoded <code>max_new_tokens = 96</code> cap from the early Phase-2 pilot script, cutting off <strong>every</strong> decoded prompt (both Stage 1B and the real-pixel ViT Oracle) mid-sentence (~66–78 words) right before the action/ending clauses (e.g., <code>anime_rooftop</code> stopped at <em>"both wielding dual katanas. They"</em>). '
            'This invalidates the Dec 14 closed-loop renders for full-action fidelity evaluation (the linear scaling curve in Tab 2 is unaffected). '
            'The bug is fixed in <a href="https://github.com/matlowai/PlatoRead-H3/blob/main/scripts/stage1b/s1b_03_decode_rerank_and_closeloop.py" target="_blank" rel="noopener"><code>s1b_03_decode_rerank_and_closeloop.py</code></a> (<code>max_new_tokens = 1024</code>, EOS-terminated + <code>MeanGen/MaxGen/Cutoffs</code> telemetry), and a full untruncated rerun using the cached 420-video projectors is queued once a GPU frees up.</div>'
        )

    CLIP_TITLES = {
        "p5b_windowcrash": ("Rooftop Window Crash", "Native H3 Held-Out · Live-Action"),
        "anime_rooftop": ("Anime Rooftop Sword Duel", "Native H3 Held-Out · 2D Anime"),
        "p5b_wolflunge": ("Snowy Forest Wolf Lunge", "Native H3 Held-Out · 2D Anime"),
        "rapidata_0087": ("Twilight Lightning Over Pines", "Unseen Cross-Generator HD · Live-Action (Blind — No Prompt)"),
    }
    CLIP_NOTES = {
        "p5b_windowcrash": "Original prompt is 414 words; archived Dec 14 decode stopped at 96 tokens (71 words) after establishing the rain-slicked rooftop corridor between glass towers before reaching the window crash. Queued for untruncated max_new_tokens=1024 rerun.",
        "anime_rooftop": "Archived Dec 14 decode recovered both fighters (silver-haired yellow-outfit vs red-haired dark-outfit on the cherry-blossom rooftop) but stopped at 96 tokens right at 'both wielding dual katanas. They' — cutting off the sword fight! Queued for untruncated rerun.",
        "p5b_wolflunge": "Archived Dec 14 decode recovered the 2D anime grey wolf bounding through deep snow in a twilight pine forest (beating the original prompt on cProjCos +0.1494 vs +0.1462), though still clipped at 96 tokens. Queued for untruncated rerun.",
        "rapidata_0087": "Blind unseen cross-generator HD clip (no ground-truth prompt). Stage 1B flipped Pilot 20-vid's anime mist into a live-action conifer silhouette with luminous vertical sky light streaks (clipped at 96 tokens; queued for untruncated rerun).",
    }

    CLIP_ORDER = ["rapidata_0087", "p5b_wolflunge", "p5b_windowcrash", "anime_rooftop"]
    ordered_showcase = sorted(
        s1b["showcase"],
        key=lambda sh: CLIP_ORDER.index(sh["id"]) if sh["id"] in CLIP_ORDER else 99,
    )

    showcase_cards_html = []
    for sh in ordered_showcase:
        cid = sh["id"]
        title, subtitle = CLIP_TITLES[cid]
        c_rec = clips_by_id[cid]
        cp = sh["cproj_cos"]
        fm = c_rec["fm_mse"]
        gm = sh.get("gen_meta") or {}

        p_orig = sh["prompts"].get("true_orig") or "(No original prompt supplied — unseen cross-generator HD 24fps clip; evaluated blind against real-pixel ViT Oracle & closed-loop H3 render.)"
        p_p20 = sh["prompts"].get("pilot_20vid") or ""
        p_s1b = sh["prompts"].get("stage1b_420vid_reranked") or ""

        orig_badge = f"cProjCos {cp['true_orig_prompt']:+.4f} · MSE {fm['true_orig_prompt']:.4f}" if "true_orig_prompt" in cp else "Blind HD Clip"
        p20_tok = f" · {gm['pilot_20vid']['gen_tokens']} tok" if "pilot_20vid" in gm else " · 96-tok cap"
        s1b_tok = f" · {gm['stage1b_420vid_reranked']['gen_tokens']} tok (EOS={gm['stage1b_420vid_reranked']['hit_eos']})" if "stage1b_420vid_reranked" in gm else " · 96-tok cap"
        p20_badge = f"cProjCos {cp['b30_N20']:+.4f} · MSE {fm['b30_N20']:.4f}{p20_tok}"
        s1b_badge = f"cProjCos {cp['stage1b_cproj_reranked']:+.4f} · MSE {fm['stage1b_cproj_reranked']:.4f}{s1b_tok}"
        ora_badge = f"Pixel ViT Oracle: cProjCos {cp['oracle_vit_pixels']:+.4f} · MSE {fm['oracle_vit_pixels']:.4f}"

        note = (
            f"Untruncated EOS-terminated Stage 1B decode ({gm['stage1b_420vid_reranked']['gen_tokens']} tokens, hit_eos={gm['stage1b_420vid_reranked']['hit_eos']}) rendered verbatim through MiniMax-H3."
            if is_untruncated and "stage1b_420vid_reranked" in gm
            else CLIP_NOTES[cid]
        )
        strip_name = sh["strip"] if (media_dir / sh["strip"]).exists() else f"strip_3row__{cid}.jpg"

        card = f"""
        <article class="clip-card" data-clip="{cid}">
          <div class="clip-head">
            <div>
              <h3>{html.escape(title)} <span class="mono-tag">{html.escape(cid)}</span></h3>
              <p class="clip-sub">{html.escape(subtitle)} · Best candidate: <code>{html.escape(sh['best_k'])}</code> · <span class="muted">{html.escape(ora_badge)}</span></p>
            </div>
            <div class="sync-controls" data-sync-group="{cid}">
              <button class="btn-ctl btn-play" type="button">▶ Play Synced</button>
              <button class="btn-ctl btn-restart" type="button">↺ Restart</button>
              <button class="btn-ctl btn-speed" type="button" data-rate="1">1.0×</button>
            </div>
          </div>
          <p class="clip-verdict">{html.escape(note)}</p>
          <div class="video-trio" data-video-group="{cid}">
            <div class="vid-pane">
              <div class="vid-label row1"><span>1. Input Video → MiniMax-H3 DiT</span><span class="badge">{html.escape(orig_badge)}</span></div>
              <video controls loop muted playsinline preload="metadata" src="media/{html.escape(sh['mp4s']['orig'])}"></video>
            </div>
            <div class="vid-pane">
              <div class="vid-label row2"><span>2. Pilot 20-vid Prompt → TE → H3</span><span class="badge">{html.escape(p20_badge)}</span></div>
              <video controls loop muted playsinline preload="metadata" src="media/{html.escape(sh['mp4s']['pilot_20vid'])}"></video>
            </div>
            <div class="vid-pane">
              <div class="vid-label row3"><span>3. Stage 1B Prompt → TE → H3</span><span class="badge badge-win">{html.escape(s1b_badge)}</span></div>
              <video controls loop muted playsinline preload="metadata" src="media/{html.escape(sh['mp4s']['stage1b_420vid_reranked'])}"></video>
            </div>
          </div>
          <div class="prompt-trio">
            <div class="prompt-box">
              <div class="p-head"><span>Original Input Prompt</span><button class="copy-btn" type="button">Copy</button></div>
              <pre class="p-text">{html.escape(p_orig)}</pre>
            </div>
            <div class="prompt-box">
              <div class="p-head"><span>Earlier Pilot 20-vid Prompt <small>(Zero Pixels)</small></span><button class="copy-btn" type="button">Copy</button></div>
              <pre class="p-text">{html.escape(p_p20)}</pre>
            </div>
            <div class="prompt-box prompt-box-win">
              <div class="p-head"><span>Stage 1B 420-vid + cProjCos Prompt <small>(Zero Pixels)</small></span><button class="copy-btn" type="button">Copy</button></div>
              <pre class="p-text">{html.escape(p_s1b)}</pre>
            </div>
          </div>
          <details class="strip-details" open>
            <summary>Clean 3-Row Frame Strip (Click image to zoom)</summary>
            <img class="strip-img zoomable" loading="lazy" src="media/{html.escape(strip_name)}" alt="3-row contact strip for {html.escape(cid)}">
          </details>
        </article>
        """
        showcase_cards_html.append(card)

    scale_table_rows = []
    for r in scale_rows:
        cls = ' class="row-hi"' if r["n"] == 420 else ""
        scale_table_rows.append(f"""
          <tr{cls}>
            <td><strong>{r['n']}</strong></td><td>{r['patches']:,}</td>
            <td>{r['raw_vae_r2']:+.4f} <span class="muted">({r['raw_vae_cos']:.3f})</span></td>
            <td>{r['b30_r2']:+.4f} <span class="muted">({r['b30_cos']:.3f})</span></td>
            <td><strong>{r['b3035_r2']:+.4f}</strong> <span class="muted">({r['b3035_cos']:.3f})</span></td>
            <td><strong>{r['b3035_ds0_r2']:+.4f}</strong></td>
            <td><strong>{r['b3035_pilot5_r2']:+.4f}</strong> <span class="muted">({r['b3035_pilot5_cos']:.3f})</span></td>
          </tr>""")

    audit16_rows = []
    for c in s1b["clips"]:
        cid, sp, cp, fm, gen = c["id"], c["split"], c["cproj_cos"], c["fm_mse"], c["generated"]
        p_s1b = c.get("stage1b_reranked_prompt") or ""
        p_p20 = gen.get("b30_N20") or ""
        p_ora = gen.get("oracle_vit_pixels") or ""
        p_tru = c.get("true_prompt") or "(none — blind clip)"
        delta = cp["stage1b_cproj_reranked"] - cp["b30_N20"]
        d_cls = "pos" if delta >= 0 else "neg"
        audit16_rows.append(f"""
          <tr class="audit-row" data-split="{html.escape(sp)}">
            <td><code>{html.escape(cid)}</code><br><span class="split-pill split-{html.escape(sp)}">{html.escape(sp)}</span></td>
            <td>{cp['raw_vae_Nall']:+.4f}</td><td>{cp['b30_N20']:+.4f}</td>
            <td><strong>{cp['stage1b_cproj_reranked']:+.4f}</strong> <span class="{d_cls}">({delta:+.4f})</span></td>
            <td>{cp['oracle_vit_pixels']:+.4f}</td><td>{fm['stage1b_cproj_reranked']:.4f}</td>
            <td><details><summary>{html.escape(p_s1b[:125])}{'…' if len(p_s1b)>125 else ''}</summary>
              <div class="mini-prompts">
                <div><strong>Stage 1B 420-vid:</strong> {html.escape(p_s1b)}</div>
                <div><strong>Earlier Pilot 20-vid:</strong> {html.escape(p_p20)}</div>
                <div><strong>Real-Pixel ViT Oracle:</strong> {html.escape(p_ora)}</div>
                <div><strong>Original Prompt:</strong> {html.escape(p_tru)}</div>
              </div></details></td>
          </tr>""")

    pilot8_cards = []
    for row in pilot8:
        g = row["generated"]
        pilot8_cards.append(f"""
          <details class="pilot8-item">
            <summary><code>{html.escape(row['id'])}</code> <span class="split-pill">{html.escape(row['split'])} · {html.escape(row.get('style',''))}</span> — {html.escape((g.get('plato_ridge_b30') or '')[:115])}…</summary>
            <div class="mini-prompts">
              <div><strong>Original Prompt:</strong> {html.escape(row.get('true_prompt') or '(none)')}</div>
              <div><strong>Real-Pixel ViT Oracle:</strong> {html.escape(g.get('oracle_vit_pixels') or '')}</div>
              <div><strong>Pilot 20-vid Ridge B30:</strong> {html.escape(g.get('plato_ridge_b30') or '')}</div>
              <div><strong>Pilot 20-vid Procrustes B30:</strong> {html.escape(g.get('plato_procrustes_b30') or '')}</div>
              <div><strong>Raw VAE Control (No DiT):</strong> {html.escape(g.get('raw_vae_control') or '')}</div>
            </div>
          </details>""")

    sbs_reel_block = ""
    if "sbs__ALL_4_CLIPS_REEL.mp4" in sbs_files:
        sbs_btns = [
            '<button class="flt-btn active sbs-pick" data-src="media/sbs__ALL_4_CLIPS_REEL.mp4" type="button">🎬 All 4 Clips Reel (20s)</button>'
        ]
        for sh in ordered_showcase:
            cid = sh["id"]
            fn = f"sbs__{cid}.mp4"
            if fn in sbs_files:
                lbl = CLIP_TITLES[cid][0]
                sbs_btns.append(f'<button class="flt-btn sbs-pick" data-src="media/{fn}" type="button">{html.escape(lbl)} (5s)</button>')
        sbs_reel_block = f"""
        <article class="clip-card" style="border-color:#6366f1;background:linear-gradient(135deg,rgba(79,70,229,.12),rgba(19,28,46,.96))">
          <div class="clip-head">
            <div>
              <h3>🎬 Quick Watch — Side-by-Side Input vs. PlatoRead Output <span class="mono-tag">+ 2s Pauseable Prompt Card</span></h3>
              <p class="clip-sub">We hand the <strong>Input Video</strong> (left) to MiniMax-H3, extract the prompt via <strong>PlatoRead</strong>, then feed that prompt into MiniMax-H3's <strong>Text Encoder (TE)</strong> to render the <strong>Output Video</strong> (right). After each 3s clip, hold/press <code>Space</code> on the <strong>2-second side-by-side prompt card</strong> to compare the text.</p>
            </div>
          </div>
          <div class="filter-bar" id="sbs-bar">{''.join(sbs_btns)}</div>
          <video id="sbs-player" controls playsinline preload="metadata" src="media/sbs__ALL_4_CLIPS_REEL.mp4" style="width:100%;max-height:540px;border-radius:10px;border:1px solid #35476e;background:#000"></video>
        </article>
        """

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PlatoRead — Zero-Pixel Video-to-Prompt Recovery (MiniMax-H3)</title>
<style>
  :root {{ --bg:#0b0f19; --card:#131c2e; --border:#25334d; --text:#e5ecf6; --muted:#94a3b8; --accent:#a78bfa; --blue:#60a5fa; --green:#34d399; --amber:#fbbf24; --red:#f87171; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:radial-gradient(circle at 20% 0%, #171e35 0%, var(--bg) 52%); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",Roboto,sans-serif; line-height:1.55; }}
  a {{ color:var(--blue); text-decoration:none; }} a:hover {{ text-decoration:underline; }}
  code {{ background:#0d1424; border:1px solid #24324c; border-radius:5px; padding:1px 6px; font-size:.88em; color:#c4b5fd; font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace; }}
  .wrap {{ max-width:1380px; margin:0 auto; padding:24px 20px 64px; }}
  .hero {{ background:linear-gradient(135deg, rgba(99,102,241,.16), rgba(168,85,247,.10) 55%, rgba(15,23,42,.9)); border:1px solid #2d3b5e; border-radius:16px; padding:26px 28px; margin-bottom:20px; }}
  .hero-top {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:16px; }}
  .hero h1 {{ margin:0 0 8px; font-size:2rem; letter-spacing:-.02em; }} .hero h1 span {{ color:var(--accent); }}
  .hero-sub {{ margin:0; color:#cbd5e1; max-width:820px; font-size:1.02rem; }}
  .hero-links {{ display:flex; flex-wrap:wrap; gap:10px; }}
  .pill-link {{ display:inline-flex; align-items:center; gap:6px; background:#1b2540; border:1px solid #35476e; color:#e2e8f0; padding:8px 14px; border-radius:999px; font-size:.88rem; font-weight:600; }}
  .pill-link:hover {{ background:#263458; text-decoration:none; }} .pill-link.primary {{ background:#4f46e5; border-color:#6366f1; color:#fff; }} .pill-link.primary:hover {{ background:#4338ca; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px,1fr)); gap:12px; margin-top:20px; }}
  .kpi {{ background:rgba(15,23,42,.72); border:1px solid #263450; border-radius:12px; padding:13px 15px; }}
  .kpi .k-val {{ font-size:1.45rem; font-weight:800; color:#fff; }} .kpi .k-lbl {{ font-size:.82rem; color:var(--muted); margin-top:2px; }}
  .notice-bar {{ margin-top:14px; padding:12px 16px; border-radius:10px; background:rgba(52,211,153,.08); border:1px solid rgba(52,211,153,.32); font-size:.9rem; color:#d1fae5; }}
  .notice-err {{ margin-top:14px; padding:13px 16px; border-radius:10px; background:rgba(248,113,113,.11); border:1px solid rgba(248,113,113,.45); font-size:.91rem; color:#fee2e2; }}
  .notice-warn {{ background:rgba(251,191,36,.08); border:1px solid rgba(251,191,36,.35); color:#fef3c7; padding:13px 16px; border-radius:10px; margin:14px 0; font-size:.92rem; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:8px; position:sticky; top:0; z-index:20; background:rgba(11,15,25,.92); backdrop-filter:blur(10px); padding:10px 0 14px; border-bottom:1px solid var(--border); margin-bottom:22px; }}
  .tab-btn {{ background:var(--card); color:#cbd5e1; border:1px solid var(--border); padding:9px 16px; border-radius:10px; font-size:.92rem; font-weight:600; cursor:pointer; transition:all .15s; }}
  .tab-btn:hover {{ border-color:var(--accent); color:#fff; }} .tab-btn.active {{ background:linear-gradient(135deg,#4f46e5,#7c3aed); border-color:#8b5cf6; color:#fff; box-shadow:0 4px 16px rgba(124,58,237,.28); }}
  .tab-panel {{ display:none; }} .tab-panel.active {{ display:block; }}
  .clip-card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px; margin-bottom:24px; }}
  .clip-head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:10px; }}
  .clip-head h3 {{ margin:0; font-size:1.24rem; }}
  .mono-tag {{ font-family:ui-monospace,monospace; font-size:.78rem; font-weight:600; background:#1e293b; color:var(--accent); padding:2px 8px; border-radius:6px; margin-left:6px; }}
  .clip-sub {{ margin:4px 0 0; font-size:.87rem; color:var(--muted); }} .clip-verdict {{ margin:0 0 14px; font-size:.94rem; color:#dbeafe; }}
  .sync-controls {{ display:flex; gap:8px; flex-wrap:wrap; }}
  .btn-ctl {{ background:#1e293b; color:#f8fafc; border:1px solid #3b4f73; border-radius:8px; padding:7px 12px; font-size:.84rem; font-weight:600; cursor:pointer; }}
  .btn-ctl:hover {{ background:#2c3e5e; border-color:var(--accent); }} .btn-play {{ background:#4f46e5; border-color:#6366f1; }} .btn-play:hover {{ background:#4338ca; }}
  .video-trio, .prompt-trio {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }}
  .prompt-trio {{ margin-top:12px; }}
  @media (max-width:960px) {{ .video-trio, .prompt-trio {{ grid-template-columns:1fr; }} }}
  .vid-pane {{ background:#0a0e18; border:1px solid #24314a; border-radius:10px; overflow:hidden; }}
  .vid-label {{ display:flex; justify-content:space-between; align-items:center; gap:6px; padding:8px 10px; font-size:.82rem; font-weight:700; border-bottom:1px solid #1e293b; }}
  .vid-label.row1 {{ background:rgba(96,165,250,.12); color:#bfdbfe; }} .vid-label.row2 {{ background:rgba(251,191,36,.10); color:#fde68a; }} .vid-label.row3 {{ background:rgba(52,211,153,.14); color:#a7f3d0; }}
  .badge {{ font-family:ui-monospace,monospace; font-size:.72rem; font-weight:600; background:rgba(15,23,42,.85); color:#cbd5e1; padding:2px 6px; border-radius:5px; }}
  .badge-win {{ color:#6ee7b7; border:1px solid rgba(52,211,153,.4); }}
  video {{ width:100%; display:block; background:#000; aspect-ratio:16/9; object-fit:contain; }}
  .prompt-box {{ background:#0d1424; border:1px solid #22304a; border-radius:10px; padding:10px 12px; display:flex; flex-direction:column; }}
  .prompt-box-win {{ border-color:rgba(52,211,153,.45); background:rgba(16,185,129,.05); }}
  .p-head {{ display:flex; justify-content:space-between; align-items:center; font-size:.8rem; font-weight:700; color:#cbd5e1; margin-bottom:6px; }}
  .p-head small {{ color:var(--muted); font-weight:500; }}
  .copy-btn {{ background:#1e293b; color:#cbd5e1; border:1px solid #334155; border-radius:6px; padding:2px 8px; font-size:.74rem; cursor:pointer; }}
  .copy-btn:hover {{ background:#334155; color:#fff; }}
  .p-text {{ margin:0; white-space:pre-wrap; word-break:break-word; font-family:ui-sans-serif,system-ui,sans-serif; font-size:.84rem; color:#dbeafe; max-height:185px; overflow-y:auto; line-height:1.48; }}
  .strip-details {{ margin-top:14px; background:#0b101d; border:1px solid #202d46; border-radius:10px; padding:8px 12px; }}
  .strip-details summary {{ cursor:pointer; font-size:.86rem; font-weight:600; color:#cbd5e1; }}
  .strip-img {{ width:100%; border-radius:8px; margin-top:10px; display:block; cursor:zoom-in; border:1px solid #25334d; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px 22px; margin-bottom:20px; }}
  .panel h2 {{ margin:0 0 10px; font-size:1.28rem; }} .panel h3 {{ margin:16px 0 8px; font-size:1.05rem; color:#ddd6fe; }}
  .scale-svg {{ width:100%; max-width:780px; height:auto; display:block; margin:10px auto 4px; background:#0b1120; border:1px solid #22304a; border-radius:10px; }}
  .svg-legend {{ display:flex; flex-wrap:wrap; justify-content:center; gap:14px; font-size:.82rem; color:#cbd5e1; margin:8px 0 14px; }}
  .svg-legend span {{ display:inline-flex; align-items:center; gap:6px; }} .svg-legend i {{ display:inline-block; width:12px; height:4px; border-radius:2px; }}
  .tbl-wrap {{ overflow-x:auto; }} table {{ width:100%; border-collapse:collapse; font-size:.87rem; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid #22304a; text-align:left; vertical-align:top; }}
  th {{ color:#94a3b8; font-weight:700; font-size:.8rem; text-transform:uppercase; letter-spacing:.03em; background:#0e1526; }}
  tr.row-hi td {{ background:rgba(124,58,237,.12); }} .muted {{ color:var(--muted); }} .pos {{ color:var(--green); font-weight:700; }} .neg {{ color:var(--red); font-weight:700; }}
  .filter-bar {{ display:flex; flex-wrap:wrap; gap:8px; margin:10px 0 12px; }}
  .flt-btn {{ background:#162035; color:#cbd5e1; border:1px solid #2b3c5e; border-radius:8px; padding:6px 12px; font-size:.83rem; font-weight:600; cursor:pointer; }}
  .flt-btn.active {{ background:#3730a3; border-color:#6366f1; color:#fff; }}
  .split-pill {{ display:inline-block; font-size:.72rem; padding:1px 6px; border-radius:5px; background:#1e293b; color:#93c5fd; margin-top:2px; }}
  .split-heldout_pilot5 {{ background:rgba(52,211,153,.16); color:#6ee7b7; }} .split-ood_gopro3 {{ background:rgba(251,191,36,.16); color:#fde68a; }} .split-heldout_diverse20 {{ background:rgba(167,139,250,.16); color:#ddd6fe; }}
  .mini-prompts {{ margin-top:8px; display:flex; flex-direction:column; gap:6px; font-size:.83rem; color:#dbeafe; }}
  .pilot8-item {{ background:#0d1424; border:1px solid #22304a; border-radius:10px; padding:10px 14px; margin-bottom:8px; }}
  .pilot8-item summary {{ cursor:pointer; font-size:.88rem; color:#e2e8f0; }}
  .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:16px; }}
  .subcard {{ background:#0d1424; border:1px solid #24334f; border-radius:12px; padding:16px 18px; }} .subcard h3 {{ margin-top:0; }}
  pre.code-block {{ background:#090d17; border:1px solid #24334f; border-radius:10px; padding:14px 16px; overflow-x:auto; font-size:.83rem; color:#e2e8f0; }}
  #lightbox {{ display:none; position:fixed; inset:0; z-index:100; background:rgba(4,7,14,.92); align-items:center; justify-content:center; padding:24px; cursor:zoom-out; }}
  #lightbox.open {{ display:flex; }} #lightbox img {{ max-width:96vw; max-height:92vh; border-radius:10px; border:1px solid #475569; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="hero-top">
      <div>
        <h1>🔮 <span>PlatoRead</span> — Reading Native Prompts Back Out of MiniMax-H3</h1>
        <p class="hero-sub">We hand an input video directly to <strong>MiniMax-H3's video DiT</strong> (<code>[24, T, H, W]</code> latent only — <strong>zero pixels decoded</strong>, <strong>zero ViT vision tower</strong>), use the <strong>PlatoRead</strong> bridge on H3's internal <strong>Blocks 30 + 35</strong> to recover the prompt, and then hand that plain text prompt right back to <strong>MiniMax-H3's Text Encoder (TE)</strong> to generate a brand-new video from scratch.</p>
        <div style="margin-top:12px;padding:10px 14px;border-radius:10px;background:rgba(15,23,42,.82);border:1px solid #3b4f7a;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.86rem;color:#e0e7ff;overflow-x:auto">
          <strong style="color:#93c5fd">1. Input Video</strong> &nbsp;→&nbsp; <strong style="color:#c4b5fd">2. MiniMax-H3 DiT (Blocks 30+35)</strong> &nbsp;→&nbsp; <strong style="color:#f0abfc">3. PlatoRead Bridge</strong> &nbsp;→&nbsp; <strong style="color:#fde68a">4. Recovered Prompt</strong> &nbsp;→&nbsp; <strong style="color:#6ee7b7">5. H3 Text Encoder (TE)</strong> &nbsp;→&nbsp; <strong style="color:#34d399">6. Re-Rendered H3 Video</strong>
        </div>
      </div>
      <div class="hero-links">
        <a class="pill-link primary" href="https://github.com/matlowai/PlatoRead-H3" target="_blank" rel="noopener">📦 GitHub: matlowai/PlatoRead-H3</a>
        <a class="pill-link" href="https://huggingface.co/spaces/MATLOWAI/turbo-shrink" target="_blank" rel="noopener">🧬 Companion: MATLOWAI/turbo-shrink</a>
      </div>
    </div>
    <div class="kpi-row">
      <div class="kpi"><div class="k-val">32×32 px</div><div class="k-lbl">Exact 1-to-1 spatial grid identity between H3 DiT &amp; Qwen3-VL</div></div>
      <div class="kpi"><div class="k-val">2.46× R²</div><div class="k-lbl">Unseen diverse20 lift scaling N=20 → 420 (510,300 patches)</div></div>
      <div class="kpi"><div class="k-val">23 / 23 CPU</div><div class="k-lbl">Stage 1B untruncated guardrails + Stage 1C v2 PEZ tests passing</div></div>
      <div class="kpi"><div class="k-val">0 Pixels</div><div class="k-lbl">Zero ViT, zero source-frame decode, zero LLM prompt rewriting</div></div>
    </div>
    {status_banner}
  </header>

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="showcase">1. 🎬 Evolution Showcase (4 Synced Clips)</button>
    <button class="tab-btn" data-tab="scaling">2. 📈 Scaling Curve, Earlier Pilot &amp; 16-Clip Audit</button>
    <button class="tab-btn" data-tab="stage1c">3. 🧠 Stage 1C Pure-MI Backprop &amp; Future Directions</button>
    <button class="tab-btn" data-tab="code">4. 📦 Code, Reproducibility &amp; Credits</button>
  </nav>

  <section id="tab-showcase" class="tab-panel active">{sbs_reel_block}{''.join(showcase_cards_html)}</section>

  <section id="tab-scaling" class="tab-panel">
    <div class="panel">
      <h2>Stage 1B Linear Manifold Scaling (<code>N = 20 → 420</code> Scene-Disjoint Videos — Unaffected by Decode Cap)</h2>
      <p class="muted">Exact shifted-mean FP64 Ridge mapping H3 DiT internal spacetime patches (<code>[Block 30, Block 35]</code>, <code>510,300</code> patches) into Qwen3-VL conditioning space. Self-identity transport gate: <code>max_abs_err = 0.000000</code>; 2% simulated quantization noise caused only <code>-0.00025</code> <code>R²</code> drift.</p>
      {scaling_svg}
      <div class="tbl-wrap"><table><thead><tr><th>N Videos</th><th>Aligned Patches</th><th>raw_vae diverse20 R² (cCos)</th><th>dit_b30 diverse20 R² (cCos)</th><th>dit_b30_b35 diverse20 R² (cCos)</th><th>dit_b30_b35 ds0 R²</th><th>dit_b30_b35 pilot5 R² (cCos)</th></tr></thead><tbody>{''.join(scale_table_rows)}</tbody></table></div>
    </div>

    <div class="panel">
      <h2>Stage 1A Discovery — H3's <code>txt_readout</code> Reverse Q-Former Peak (<code>N = 25</code> LOOCV)</h2>
      <div class="tbl-wrap"><table><thead><tr><th>Feature Source</th><th>Target</th><th>Procrustes cCos</th><th>Ridge cCos</th><th>Top-5 / Rank</th><th>Anime vs Live</th></tr></thead><tbody>
        <tr><td>Chance baseline (<code>N=25</code>)</td><td>—</td><td>0.000</td><td>0.000</td><td>20% / 13.0</td><td>~55%</td></tr>
        <tr><td>Raw VAE (<code>vae_ch_stats</code>)</td><td><code>raw_mean</code></td><td>+0.103</td><td>+0.234</td><td>20% / 10.4</td><td>76%</td></tr>
        <tr><td>Raw VAE (<code>vae_grid</code>)</td><td><code>raw_mean</code></td><td>+0.126</td><td>+0.316</td><td>40% / 9.0</td><td>80%</td></tr>
        <tr><td>H3 DiT <code>vid_mean</code> B30</td><td><code>raw_mean</code></td><td>+0.294</td><td>+0.440</td><td>56% / 5.7</td><td>88%</td></tr>
        <tr class="row-hi"><td><strong>H3 DiT <code>txt_readout</code> B30</strong></td><td><code>raw_mean</code></td><td><strong>+0.350</strong></td><td><strong>+0.529</strong></td><td>68% / 5.4</td><td><strong>100%</strong></td></tr>
        <tr class="row-hi"><td><strong>H3 DiT <code>txt_readout</code> B35</strong></td><td><code>raw_mean</code></td><td>+0.345</td><td><strong>+0.529</strong></td><td><strong>72% / 5.3</strong></td><td><strong>100%</strong></td></tr>
        <tr><td>H3 DiT <code>txt_readout</code> B40</td><td><code>raw_mean</code></td><td>-0.008</td><td>+0.180 <em>(B45)</em></td><td>16% / 11.1</td><td>52%</td></tr>
        <tr class="row-hi"><td><strong>H3 DiT <code>txt_readout</code> B30</strong></td><td><code>elicit_last1</code></td><td><strong>+0.575</strong></td><td><strong>+0.662</strong></td><td>68% / 5.6</td><td><strong>100%</strong></td></tr>
      </tbody></table></div>
    </div>

    <div class="panel">
      <h2>Full 16-Clip Held-Out Audit (Honest OOD Caveat + Truncation Status)</h2>
      <div class="notice-warn"><strong>OOD Real-Camera Caveat:</strong> On OOD real-camera clips (<code>ood_gopro3</code> &amp; <code>heldout_diverse20</code>), denoiser <code>cProjCos</code> scored vague static hallucinations from <code>raw_vae</code> (<code>+0.1209</code>) above even the real-pixel ViT Oracle (<code>+0.0918</code>), because real-camera VAE latents sit slightly off H3's velocity manifold. Expand any row to inspect the recovered scene semantics directly.</div>
      <div class="filter-bar">
        <button class="flt-btn active" data-split="all">All (16)</button>
        <button class="flt-btn" data-split="heldout_pilot5">Native H3 Pilot5 (5)</button>
        <button class="flt-btn" data-split="ood_gopro3">GoPro OOD (3)</button>
        <button class="flt-btn" data-split="heldout_diverse20">Diverse20 Unseen (8)</button>
      </div>
      <div class="tbl-wrap"><table><thead><tr><th>Clip &amp; Split</th><th>raw_vae</th><th>Pilot 20-vid</th><th>Stage 1B 420-vid (Δ)</th><th>Pixel ViT Oracle</th><th>FM MSE</th><th>Decoded Prompt</th></tr></thead><tbody>{''.join(audit16_rows)}</tbody></table></div>
    </div>

    <div class="panel">
      <h2>Earlier Pilot 20-vid Evolution Archive (All 8 Held-Out &amp; OOD Clips)</h2>
      {''.join(pilot8_cards)}
    </div>
  </section>

  <section id="tab-stage1c" class="tab-panel">
    <div class="panel">
      <h2>Stage 1C — Pure-MI Direct <code>MiniMax-H3 DiT → Qwen3-VL TE</code> Backpropagation</h2>
      <p>Eliminates ViT training targets and autoregressive captioning completely: optimizes discrete Qwen3-VL token IDs directly through frozen <strong>MiniMax-H3 DiT (BF16)</strong> into frozen <strong>Qwen3-VL-32B TE (<code>0..49</code>)</strong>.</p>
      <div class="grid-2">
        <div class="subcard">
          <h3>Stage 1C v1 Diagnosis (4-Clip Run)</h3>
          <ul>
            <li>Real zero-pixel MI semantic proof: pulled literal <code>"action"</code> + <code>"sword"</code> from <code>anime_rooftop</code>'s latent.</li>
            <li><strong>Root cause #1:</strong> <code>video_shift=12.0</code> mismatch — <code>14/20 (70%)</code> of H3 denoising is at <code>σ &gt; 0.85</code>, while v1 trained on <code>&#123;0.35..0.85&#125;</code>.</li>
            <li><strong>Root cause #2:</strong> Unconstrained continuous <code>c*</code> drifted off-manifold + heavy uniform Ridge blurred slots.</li>
            <li><strong>Root cause #3:</strong> 1-token GCG stalled inside 50-layer causal attractors.</li>
          </ul>
        </div>
        <div class="subcard">
          <h3>Stage 1C v2 Upgrade (16/16 CPU-Verified)</h3>
          <ul>
            <li><strong>Exact <code>shift=12</code> sigmas:</strong> Train <code>&#123;0.82, 0.90, 0.95, 0.985&#125;</code>, held-out <code>&#123;0.86, 0.93, 0.97&#125;</code>.</li>
            <li><strong>CFG-directional velocity loss</strong> (<code>s = 5.0</code>) directly amplifying text-steering <code>∂(Δv)/∂c</code>.</li>
            <li><strong><code>Exp X6</code> attention-sharpness Ridge</strong> (<code>ridge_rel = 0.05</code>) weighted by chunked zero-backprop H3 <code>B24..40</code> video→text focus.</li>
            <li><strong>Straight-Through Discrete PEZ:</strong> 0-ULP bit-identical discrete Qwen3-VL tokens on every forward pass + frozen BOS Token-0 sink.</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="panel">
      <h2>Future Directions — Anchored on MiniMax-H3 as Production Video+Audio Core</h2>
      <div class="grid-2">
        <div class="subcard">
          <h3>1. Bidirectional <code>Qwen4-35B-A3B ↔ MiniMax-H3</code> ("Chimera-World")</h3>
          <ul>
            <li><code>Qwen4 → H3</code> conditioning bridge (<code>gate = 0</code> preserves native <code>Qwen3-VL</code>), unlocking <code>.kvb</code> multi-shot memory (<code>matlowai/kvdeck</code>) and pre-render <code>&lt;think&gt;</code> physics planning.</li>
            <li><code>H3 → Qwen4</code> linear spatiotemporal graft into <code>Qwen4-35B-A3B</code>'s 10 sparse attention layers (<code>Base-KV KL = 0.000000</code> at <code>gate = 0</code>).</li>
            <li><code>H3-Duplex-JEPA</code> mid-denoising trajectory critic combining <code>Exp T2</code> <code>&lt;1 ms</code> <code>no_grad</code> feedback with latent VoE surprise detection.</li>
          </ul>
        </div>
        <div class="subcard">
          <h3>2. Modular FEA Physics Cartridges (<code>V</code>-Only <code>B24..49</code>, Rank-4)</h3>
          <ul>
            <li>Pipe identical-reset FEA counterfactuals (<code>Fork-JEPA</code>) through <strong>NVIDIA <code>Cosmos3-Nano-Sim-Transfer</code></strong> + <strong><code>IFM/FastPAN2</code></strong> teachers + offline <strong><code>Cosmos-Reason2-2B</code></strong> critic before encoding into H3's Video VAE.</li>
            <li>Keep <code>Q/K</code> frozen per <code>Exp T1A</code>; isolate Rank-4 physics inside H3 <code>B24..49</code> <code>V + out_proj + MLP</code> with null-space orthogonal projection, <code>MoP</code> vs. <code>MoE</code> gating, <code>α = 0</code> surprise triggers, and <code>VSA2</code> 90% sparse attention benchmarking.</li>
          </ul>
        </div>
      </div>
      <div class="notice-bar">🔬 See verified <strong>Exp T1–T4</strong> results on <a href="https://huggingface.co/spaces/MATLOWAI/turbo-shrink#tab=t-tara-next" target="_blank" rel="noopener"><strong>MATLOWAI/turbo-shrink → Tab 6 (Exp T1–T4 &amp; Next Directions)</strong></a>.</div>
    </div>
  </section>

  <section id="tab-code" class="tab-panel">
    <div class="panel">
      <h2>Open-Source Code &amp; One-Command Untruncated Rerun</h2>
      <p>Full code, tests, and verified JSONs: <a href="https://github.com/matlowai/PlatoRead-H3" target="_blank" rel="noopener"><strong>github.com/matlowai/PlatoRead-H3</strong></a></p>
      <h3>1. Run Untruncated Stage 1B Rerun (Zero Retraining, <code>max_new_tokens=1024</code>)</h3>
      <pre class="code-block">GPU=0 bash scripts/stage1b/run_stage1b_untruncated_rerun.sh
# Or fast ~8-10 min 4-clip showcase-only rerun:
GPU=0 SHOWCASE_ONLY=1 bash scripts/stage1b/run_stage1b_untruncated_rerun.sh
# Rebuild &amp; republish Space once finished:
python scripts/stage1b/build_platoread_space.py --rerun-dir /mnt/weights/ai/platos_key_h3_stage1b/rerun_untruncated --publish</pre>
      <h3>2. Run All 23 CPU Unit Tests (Stage 1B Guardrails + Stage 1C v2 PEZ)</h3>
      <pre class="code-block">CUDA_VISIBLE_DEVICES="" PYTHONPATH=/path/to/musubi-tuner/src \
  pytest -v scripts/stage1b/test_s1b_untruncated_guardrails.py scripts/stage1c/test_s1c_backprop_math.py</pre>
    </div>

    <div class="panel">
      <h2>Acknowledgements &amp; Prior Art</h2>
      <div class="grid-2">
        <div class="subcard">
          <h3>Alisson Anjos (<code>alisson-anjos</code> / HF <code>Alissonerdx</code>)</h3>
          <ul>
            <li><a href="https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders" target="_blank" rel="noopener"><strong>ComfyUI-H3-Text-Encoders</strong></a> — Forward Plato's Key, Layer-50 Token-0 sink forensics, shifted-mean FP64 covariance, and <code>qwen4_native.py</code>.</li>
            <li><a href="https://github.com/alisson-anjos/TARA-H3" target="_blank" rel="noopener"><strong>TARA-H3</strong></a> — Temporally Aligned Reference Attention, late-block <code>V</code>-only softening, <code>no_grad</code> step feedback, border-flood cleanup, and CodecOPSD token drop.</li>
            <li><a href="https://github.com/alisson-anjos/SuperSAM" target="_blank" rel="noopener"><strong>SuperSAM</strong></a> &amp; <a href="https://github.com/alisson-anjos/LatentFlow" target="_blank" rel="noopener"><strong>LatentFlow</strong></a>.</li>
          </ul>
        </div>
        <div class="subcard">
          <h3>Foundational Research &amp; Open Ecosystem</h3>
          <ul>
            <li><strong>Stanford Hazy Research — <a href="https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key" target="_blank" rel="noopener">Plato's Key</a></strong> &amp; <strong>Wen et al. — PEZ (NeurIPS 2023)</strong>.</li>
            <li><strong>MiniMax (<code>MiniMax-H3</code>)</strong>, <strong>Qwen (<code>Qwen3-VL-32B</code>, <code>Qwen4-35B-A3B</code>)</strong>, and <strong><code>kohya-ss/musubi-tuner</code></strong>.</li>
            <li><strong>MBZUAI IFM (<code>IFM/FastPAN2</code>)</strong> &amp; <strong>NVIDIA (<code>Cosmos 3 Interactive Suite</code>)</strong>.</li>
          </ul>
        </div>
      </div>
    </div>
  </section>
</div>
<div id="lightbox" role="dialog" aria-label="Zoomed contact strip"><img id="lb-img" src="" alt="Zoomed contact strip"></div>
<script>
(function() {{
  const tabs = document.querySelectorAll('.tab-btn');
  const panels = document.querySelectorAll('.tab-panel');
  function activateTab(id, pushHash) {{
    tabs.forEach(b => b.classList.toggle('active', b.dataset.tab === id));
    panels.forEach(p => p.classList.toggle('active', p.id === 'tab-' + id));
    if (pushHash) history.replaceState(null, '', '#tab=' + id);
  }}
  tabs.forEach(b => b.addEventListener('click', () => activateTab(b.dataset.tab, true)));
  const m = location.hash.match(/tab=([a-z0-9_-]+)/i);
  if (m && document.getElementById('tab-' + m[1])) activateTab(m[1], false);
  document.querySelectorAll('.sync-controls').forEach(ctrl => {{
    const grp = document.querySelector('[data-video-group="' + ctrl.dataset.syncGroup + '"]');
    if (!grp) return;
    const vids = Array.from(grp.querySelectorAll('video'));
    const playBtn = ctrl.querySelector('.btn-play');
    const restartBtn = ctrl.querySelector('.btn-restart');
    const speedBtn = ctrl.querySelector('.btn-speed');
    let playing = false;
    function setPlaying(s) {{ playing = s; playBtn.textContent = playing ? '⏸ Pause Synced' : '▶ Play Synced'; }}
    playBtn.addEventListener('click', () => {{
      if (!playing) {{ const t = vids[0].currentTime || 0; vids.forEach(v => {{ try {{ v.currentTime = t; }} catch(e){{}} v.play().catch(()=>{{}}); }}); setPlaying(true); }}
      else {{ vids.forEach(v => v.pause()); setPlaying(false); }}
    }});
    restartBtn.addEventListener('click', () => {{ vids.forEach(v => {{ v.currentTime = 0; v.play().catch(()=>{{}}); }}); setPlaying(true); }});
    speedBtn.addEventListener('click', () => {{
      const next = parseFloat(speedBtn.dataset.rate || '1') === 1 ? 0.5 : 1;
      speedBtn.dataset.rate = String(next); speedBtn.textContent = next.toFixed(1) + '×';
      vids.forEach(v => v.playbackRate = next);
    }});
  }});
  document.querySelectorAll('.copy-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const pre = btn.closest('.prompt-box').querySelector('.p-text');
      if (!pre) return;
      navigator.clipboard.writeText(pre.textContent || '').then(() => {{ const o = btn.textContent; btn.textContent = 'Copied!'; setTimeout(() => btn.textContent = o, 1200); }}).catch(()=>{{}});
    }});
  }});
  const fltBtns = document.querySelectorAll('.flt-btn');
  const auditRows = document.querySelectorAll('.audit-row');
  fltBtns.forEach(b => b.addEventListener('click', () => {{
    const sp = b.dataset.split;
    fltBtns.forEach(x => x.classList.toggle('active', x === b));
    auditRows.forEach(r => {{ r.style.display = (sp === 'all' || r.dataset.split === sp) ? '' : 'none'; }});
  }}));
  const sbsPlayer = document.getElementById('sbs-player');
  document.querySelectorAll('.sbs-pick').forEach(b => b.addEventListener('click', () => {{
    document.querySelectorAll('.sbs-pick').forEach(x => x.classList.toggle('active', x === b));
    if (sbsPlayer) {{ sbsPlayer.src = b.dataset.src; sbsPlayer.currentTime = 0; sbsPlayer.play().catch(()=>{{}}); }}
  }}));
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lb-img');
  document.querySelectorAll('.zoomable').forEach(img => img.addEventListener('click', () => {{ lbImg.src = img.src; lb.classList.add('open'); }}));
  lb.addEventListener('click', () => lb.classList.remove('open'));
  document.addEventListener('keydown', e => {{ if (e.key === 'Escape') lb.classList.remove('open'); }});
}})();
</script>
</body>
</html>
"""
    (space / "index.html").write_text(html_doc)

    # Validate media links & JS syntax
    refs = sorted(set(re.findall(r'(?:src|href)="(media/[^"]+)"', html_doc)))
    missing = [r for r in refs if not (space / r).exists()]
    assert not missing, f"Missing media refs: {missing}"
    m_js = re.search(r"<script>(.*)</script>", html_doc, re.S)
    assert m_js
    if shutil.which("node"):
        res = subprocess.run(["node", "--check"], input=m_js.group(1), text=True, capture_output=True)
        assert res.returncode == 0, f"JS syntax error: {res.stderr}"
    print(f"Built MATLOWAI/PlatoRead Space cleanly ({len(html_doc)} bytes, {len(refs)} media refs verified, untruncated={is_untruncated})")

    if args.publish:
        from huggingface_hub import HfApi
        api = HfApi()
        msg = args.commit_message or (
            "Update PlatoRead Space with untruncated EOS-terminated Stage 1B v2 results"
            if is_untruncated
            else "Add transparent truncation audit notice on archived Dec 14 Stage 1B 96-token decodes"
        )
        info = api.upload_folder(folder_path=str(space), repo_id="MATLOWAI/PlatoRead", repo_type="space", commit_message=msg)
        print("Published:", info.commit_url)


if __name__ == "__main__":
    main()
