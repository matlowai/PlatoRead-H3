#!/usr/bin/env python3
"""Render clean side-by-side Input vs. PlatoRead Output MP4 videos with a 2-second
pauseable side-by-side full-prompt comparison card appended cleanly at the end.

Canvas: 1728 x 720 (exact 2 x 864 px width -> zero horizontal scaling blur on 864x480 clips):
  - Part 1 (3.04 s, 73f @ 24 fps): Left = Original Input | Right = PlatoRead Output (with H3 audio)
  - Part 2 (2.00 s, 48f @ 24 fps): Pauseable side-by-side full prompt text card (Original vs. Recovered)
Also concatenates all showcase clips into `sbs__ALL_4_CLIPS_REEL.mp4` (~20.2 s).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import tempfile
from PIL import Image, ImageDraw, ImageFont

FONT_REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

CANVAS_W = 1728
CANVAS_H = 720
VID_W = 864
VID_H = 480
HEADER_H = 92
FPS = 24

CLIP_TITLES = {
    "p5b_windowcrash": "Rooftop Window Crash (Live-Action · Native H3 Held-Out)",
    "anime_rooftop": "Anime Rooftop Sword Duel (2D Anime · Native H3 Held-Out)",
    "p5b_wolflunge": "Snowy Forest Wolf Lunge (2D Anime · Native H3 Held-Out)",
    "rapidata_0087": "Twilight Lightning Over Pines (Live-Action · Blind Cross-Generator HD)",
}


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def wrap_text_pixels(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.replace("\n", " ").split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit_text_block(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    max_height: int,
    max_size: int = 21,
    min_size: int = 12,
) -> tuple[ImageFont.FreeTypeFont, list[str], int]:
    """Choose the largest readable font size where 100% of the prompt fits without clipping."""
    for sz in range(max_size, min_size - 1, -1):
        font = load_font(FONT_REG, sz)
        lines = wrap_text_pixels(draw, text, font, max_width)
        line_h = int(round(sz * 1.38))
        if len(lines) * line_h <= max_height:
            return font, lines, line_h
    font = load_font(FONT_REG, min_size)
    lines = wrap_text_pixels(draw, text, font, max_width)
    return font, lines, int(round(min_size * 1.32))


def make_video_frame_overlay(
    cid: str,
    title: str,
    cproj_orig: float | None,
    cproj_s1b: float,
    gen_tokens: int | None,
    hit_eos: bool | None,
) -> Image.Image:
    """Create the RGBA overlay template (top header + center divider + bottom telemetry bar)."""
    im = Image.new("RGBA", (CANVAS_W, CANVAS_H), (11, 15, 25, 255))
    draw = ImageDraw.Draw(im)

    # Clear transparent hole for the 1728x480 side-by-side video strip
    draw.rectangle((0, HEADER_H, CANVAS_W, HEADER_H + VID_H), fill=(0, 0, 0, 0))
    # Subtle 2px center vertical divider
    draw.rectangle((VID_W - 1, HEADER_H, VID_W + 1, HEADER_H + VID_H), fill=(48, 66, 98, 255))

    # Top main bar
    f_title = load_font(FONT_BOLD, 24)
    f_sub = load_font(FONT_MONO, 15)
    f_col = load_font(FONT_BOLD, 17)
    f_small = load_font(FONT_REG, 15)

    draw.rectangle((0, 0, CANVAS_W, 50), fill=(15, 22, 38, 255))
    draw.line((0, 50, CANVAS_W, 50), fill=(45, 62, 95, 255), width=1)
    draw.text((22, 11), f"PlatoRead  |  {title}", font=f_title, fill=(236, 242, 252, 255))
    tag = "ZERO PIXELS  ·  ZERO ViT  ·  ZERO LLM TWEAK"
    tw = draw.textbbox((0, 0), tag, font=f_sub)[2]
    draw.text((CANVAS_W - tw - 22, 16), tag, font=f_sub, fill=(167, 139, 250, 255))

    # Left/Right subheaders (y=50..92)
    draw.rectangle((0, 51, VID_W - 1, HEADER_H - 1), fill=(20, 34, 60, 255))
    draw.rectangle((VID_W + 1, 51, CANVAS_W, HEADER_H - 1), fill=(15, 44, 42, 255))
    orig_txt = f"INPUT VIDEO  (MiniMax-H3 Latent Only)" + (f"   ·   orig cProjCos {cproj_orig:+.4f}" if cproj_orig is not None else "   ·   blind HD clip")
    s1b_tok_str = f"{gen_tokens} tok, EOS={'OK' if hit_eos else 'CAP'}" if gen_tokens is not None else "Stage 1B 420-vid"
    out_txt = f"PLATOREAD OUTPUT  (Zero-Pixel Prompt -> H3)   ·   cProjCos {cproj_s1b:+.4f}   ·   {s1b_tok_str}"
    draw.text((20, 61), orig_txt, font=f_col, fill=(191, 219, 254, 255))
    draw.text((VID_W + 20, 61), out_txt, font=f_col, fill=(167, 243, 208, 255))

    # Bottom footer bar (y=572..720)
    y0 = HEADER_H + VID_H
    draw.rectangle((0, y0, CANVAS_W, CANVAS_H), fill=(13, 19, 32, 255))
    draw.line((0, y0, CANVAS_W, y0), fill=(45, 62, 95, 255), width=1)
    f_foot_b = load_font(FONT_BOLD, 19)
    f_foot_m = load_font(FONT_MONO, 15)
    draw.text(
        (24, y0 + 24),
        "How this works:  Video Latent [24, 22, 30, 54]  ->  H3 DiT [Blocks 30 + 35]  ->  Closed-Form Linear Map  ->  Full Native Prompt  ->  MiniMax-H3 Re-Render",
        font=f_small,
        fill=(203, 213, 225, 255),
    )
    draw.text(
        (24, y0 + 62),
        "[PAUSE AT END]  A 2-second PAUSEABLE side-by-side prompt comparison card appears right after this clip finishes!",
        font=f_foot_b,
        fill=(251, 191, 36, 255),
    )
    draw.text(
        (24, y0 + 104),
        f"clip={cid}   ·   huggingface.co/spaces/MATLOWAI/PlatoRead   ·   github.com/matlowai/PlatoRead-H3",
        font=f_foot_m,
        fill=(148, 163, 184, 255),
    )
    return im


def make_prompt_end_card(
    cid: str,
    title: str,
    orig_prompt: str,
    rec_prompt: str,
    cproj_orig: float | None,
    cproj_s1b: float,
    gen_tokens: int | None,
    hit_eos: bool | None,
) -> Image.Image:
    """Create the crisp 1728 x 720 2-second pauseable side-by-side prompt comparison card."""
    im = Image.new("RGB", (CANVAS_W, CANVAS_H), (11, 15, 25))
    draw = ImageDraw.Draw(im)

    f_title = load_font(FONT_BOLD, 22)
    f_pill = load_font(FONT_BOLD, 16)
    f_head = load_font(FONT_BOLD, 17)
    f_meta = load_font(FONT_MONO, 13)

    # Top header bar (0..62)
    draw.rectangle((0, 0, CANVAS_W, 62), fill=(17, 24, 42))
    draw.line((0, 62, CANVAS_W, 62), fill=(56, 75, 112), width=2)
    draw.text((24, 17), f"[PAUSE TO READ · 2s HOLD]  —  {title}", font=f_title, fill=(251, 191, 36))
    badge = f"clip: {cid}"
    bw = draw.textbbox((0, 0), badge, font=f_pill)[2]
    draw.text((CANVAS_W - bw - 24, 21), badge, font=f_pill, fill=(167, 139, 250))

    # Two side-by-side prompt boxes
    pad_x = 22
    gap_x = 20
    box_w = (CANVAS_W - 2 * pad_x - gap_x) // 2  # 832 px each
    box_y0 = 76
    box_y1 = CANVAS_H - 42
    box_h = box_y1 - box_y0

    orig_display = orig_prompt.strip() if orig_prompt.strip() else (
        "(No original prompt supplied — unseen cross-generator HD 24fps clip evaluated completely blind. "
        "Compare the PlatoRead recovered prompt on the right directly against the input video!)"
    )

    panels = [
        (
            pad_x,
            "1. ORIGINAL INPUT PROMPT",
            f"{len(orig_prompt.split())} words" + (f"  ·  cProjCos {cproj_orig:+.4f}" if cproj_orig is not None else "  ·  blind clip"),
            orig_display,
            (21, 32, 54),
            (72, 118, 196),
            (191, 219, 254),
        ),
        (
            pad_x + box_w + gap_x,
            "2. PLATOREAD PROMPT (ZERO PIXELS)",
            f"{len(rec_prompt.split())}w" + (f" · {gen_tokens}tok" if gen_tokens is not None else "") + f" · cProj {cproj_s1b:+.4f}",
            rec_prompt.strip(),
            (14, 38, 36),
            (52, 211, 153),
            (167, 243, 208),
        ),
    ]

    for x0, heading, sub_meta, body, head_bg, border_col, head_fg in panels:
        draw.rounded_rectangle((x0, box_y0, x0 + box_w, box_y1), radius=12, fill=(16, 23, 39), outline=border_col, width=2)
        draw.rounded_rectangle((x0 + 2, box_y0 + 2, x0 + box_w - 2, box_y0 + 46), radius=10, fill=head_bg)
        draw.line((x0, box_y0 + 46, x0 + box_w, box_y0 + 46), fill=border_col, width=1)
        draw.text((x0 + 16, box_y0 + 12), heading, font=f_head, fill=head_fg)
        mw = draw.textbbox((0, 0), sub_meta, font=f_meta)[2]
        draw.text((x0 + box_w - mw - 14, box_y0 + 15), sub_meta, font=f_meta, fill=(203, 213, 225))

        text_x = x0 + 18
        text_y = box_y0 + 58
        avail_w = box_w - 36
        avail_h = (box_y1 - 14) - text_y
        font_body, lines, line_h = fit_text_block(draw, body, avail_w, avail_h, max_size=20, min_size=12)
        for li, line in enumerate(lines):
            yy = text_y + li * line_h
            if yy + line_h > box_y1 - 6:
                break
            draw.text((text_x, yy), line, font=font_body, fill=(232, 240, 252))

    # Footer
    footer = "PlatoRead-H3 (MiniMax-H3 DiT [B30+B35] Zero-Pixel Inversion)   ·   huggingface.co/spaces/MATLOWAI/PlatoRead   ·   github.com/matlowai/PlatoRead-H3"
    draw.text((24, CANVAS_H - 30), footer, font=f_meta, fill=(148, 163, 184))
    return im


def build_clip_sbs_mp4(
    orig_mp4: pathlib.Path,
    out_mp4: pathlib.Path,
    overlay_png: pathlib.Path,
    endcard_png: pathlib.Path,
    dst_mp4: pathlib.Path,
    hold_sec: float = 2.0,
) -> None:
    """Compose side-by-side video (with output audio) + 2-second pauseable silent prompt end-card."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Use ffmpeg filter_complex:
    #   [0:v] = orig input (864x480), [1:v] = plato output (864x480),
    #   [2:v] = RGBA overlay (1728x720), [3:v] = endcard PNG looped for hold_sec @ 24fps.
    #   Audio: [1:a] padded with hold_sec silence (or synthetic silence if missing).
    fc = (
        f"[0:v]scale={VID_W}:{VID_H},fps={FPS},setsar=1[vL];"
        f"[1:v]scale={VID_W}:{VID_H},fps={FPS},setsar=1[vR];"
        f"[vL][vR]hstack=inputs=2[vPair];"
        f"[vPair]pad={CANVAS_W}:{CANVAS_H}:0:{HEADER_H}:color=#0b0f19[vPad];"
        f"[vPad][2:v]overlay=0:0:repeatlast=1[vMain];"
        f"[3:v]fps={FPS},scale={CANVAS_W}:{CANVAS_H},setsar=1[vCard];"
        f"[vMain][vCard]concat=n=2:v=1:a=0,format=yuv420p[vOut];"
        f"[1:a]afade=t=out:st=2.85:d=0.18,apad=pad_dur={hold_sec}[aOut]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(orig_mp4),
        "-i", str(out_mp4),
        "-i", str(overlay_png),
        "-loop", "1", "-t", f"{hold_sec:.2f}", "-i", str(endcard_png),
        "-filter_complex", fc,
        "-map", "[vOut]", "-map", "[aOut]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "160k", "-shortest",
        "-movflags", "+faststart",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build side-by-side Input vs Output videos with 2s pauseable prompt cards")
    p.add_argument("--rerun-dir", type=pathlib.Path, required=True, help="Dir containing stage1b_closeloop_results.json and gallery/")
    p.add_argument("--out-dir", type=pathlib.Path, default=None, help="Output directory (defaults to <rerun-dir>/sbs_reels)")
    p.add_argument("--hold-sec", type=float, default=2.0, help="Duration (seconds) of the pauseable prompt end card")
    args = p.parse_args()

    s1b = json.loads((args.rerun_dir / "stage1b_closeloop_results.json").read_text())
    gal = args.rerun_dir / "gallery"
    out_dir = args.out_dir or (args.rerun_dir / "sbs_reels")
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_order = ["rapidata_0087", "p5b_wolflunge", "p5b_windowcrash", "anime_rooftop"]
    ordered_showcase = sorted(
        s1b["showcase"],
        key=lambda sh: clip_order.index(sh["id"]) if sh["id"] in clip_order else 99,
    )
    clip_mp4s: list[pathlib.Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        for sh in ordered_showcase:
            cid = sh["id"]
            title = CLIP_TITLES.get(cid, cid)
            cp = sh["cproj_cos"]
            gm = (sh.get("gen_meta") or {}).get("stage1b_420vid_reranked") or {}
            orig_p = sh["prompts"].get("true_orig") or ""
            rec_p = sh["prompts"].get("stage1b_420vid_reranked") or ""

            ov_png = tmp_p / f"ov_{cid}.png"
            ec_png = out_dir / f"endcard__{cid}.png"
            make_video_frame_overlay(
                cid, title, cp.get("true_orig_prompt"), cp["stage1b_cproj_reranked"],
                gm.get("gen_tokens"), gm.get("hit_eos"),
            ).save(ov_png)
            make_prompt_end_card(
                cid, title, orig_p, rec_p, cp.get("true_orig_prompt"), cp["stage1b_cproj_reranked"],
                gm.get("gen_tokens"), gm.get("hit_eos"),
            ).save(ec_png)

            orig_mp4 = gal / sh["mp4s"]["orig"]
            rec_mp4 = gal / sh["mp4s"]["stage1b_420vid_reranked"]
            dst_mp4 = out_dir / f"sbs__{cid}.mp4"
            build_clip_sbs_mp4(orig_mp4, rec_mp4, ov_png, ec_png, dst_mp4, hold_sec=args.hold_sec)
            clip_mp4s.append(dst_mp4)
            print(f"Built {dst_mp4.name} ({dst_mp4.stat().st_size/1e6:.2f} MB) + {ec_png.name}")

        # Concatenate all 4 clips cleanly into a combined highlight reel
        concat_txt = tmp_p / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{m.resolve()}'" for m in clip_mp4s) + "\n")
        reel_mp4 = out_dir / "sbs__ALL_4_CLIPS_REEL.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", "-movflags", "+faststart", str(reel_mp4)],
            check=True,
        )
        print(f"Built combined reel: {reel_mp4} ({reel_mp4.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
