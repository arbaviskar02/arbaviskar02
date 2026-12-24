#!/usr/bin/env python3
"""
Infinity Legacy — 8-second logo reveal renderer for logo/source.png.

Preserves the exact source artwork without redrawing or replacing it:
  - Grades green scales almost to black (ancient obsidian steel)
  - Preserves crisp aged bone highlights (teeth, horns, crest, loop rim)
  - Adds subtle deep blood-red rim light derived from the artwork's silhouette
  - Sequence (8.0s @ 60 fps = 480 frames):
      0–2s : darkness, red mist, center pair of eyes ignites, then the others
      2–4s : a light sweep traces the infinity loop
      4–6s : the hydra emerges from shadow with slow push-in and drifting embers
      6–8s : one heartbeat pulse, then hold the finished emblem

Usage:
  python3 logo/render.py --stills   # renders 3 preview stills at 960x540
  python3 logo/render.py --video    # renders 3840x2160 60fps H.264 MP4 via ffmpeg
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
SOURCE_PATH = HERE / "source.png"
STILLS_DIR = HERE / "stills"
VIDEO_OUT = HERE / "infinity_legacy.mp4"

DURATION = 8.0
FPS = 60

# Source resolution is 460x460. Pad with 48px black margin so outer glows never clip at ROI edge.
SRC_PAD = 48
# Peak emblem visual height is ~36% of frame (~777px at 4K = ~1.69x of 460px source).
BASE_EMBLEM_FRAC_OF_HEIGHT = 0.36

# Exact eye centroids measured from logo/source.png (460x460 coordinates)
EYE_GROUPS = [
    # (ignite_start, ignite_dur, [(x, y, radius_px), ...])
    (0.28, 0.55, [(207.4, 164.2, 6.2), (251.0, 164.1, 6.2)]),  # Center main head pair
    (0.96, 0.42, [(129.5, 67.5, 5.0), (328.7, 67.4, 5.0)]),    # Top pair
    (1.24, 0.42, [(78.5, 168.0, 4.6), (381.0, 169.5, 4.6)]),   # Mid pair
    (1.50, 0.42, [(113.4, 386.9, 4.8), (344.6, 387.0, 4.8)]),  # Bottom pair
]


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0 + 1e-8)))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def infinity_point(u: float) -> tuple[float, float]:
    """Parametric figure-8 aligned to the painted infinity ribbon in source.png (460x460)."""
    cx, cy = 230.0, 266.0
    ax, ay = 204.0, 178.0
    su = math.sin(u)
    x = cx + ax * math.copysign(abs(su) ** 0.90, su)
    y = cy + (ay * 0.5) * math.sin(2.0 * u) * (1.0 - 0.12 * (su ** 2))
    return x + SRC_PAD, y + SRC_PAD


def blur_array(arr: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur via Pillow on float32 2D arrays in [0, 1]."""
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(img, dtype=np.float32) / 255.0


def build_graded_assets() -> dict[str, np.ndarray]:
    """Load source.png untouched onto a padded canvas and precompute graded layers."""
    src_raw = np.asarray(Image.open(SOURCE_PATH).convert("RGB"), dtype=np.float32) / 255.0
    sh, sw, _ = src_raw.shape
    src = np.zeros((sh + 2 * SRC_PAD, sw + 2 * SRC_PAD, 3), dtype=np.float32)
    src[SRC_PAD : SRC_PAD + sh, SRC_PAD : SRC_PAD + sw] = src_raw
    h, w, _ = src.shape

    r, g, b = src[:, :, 0], src[:, :, 1], src[:, :, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

    # Clean matte alpha straight from pure black background
    alpha = np.clip((lum - 0.024) / 0.09, 0.0, 1.0)
    alpha = blur_array(alpha, 0.6)

    # Identify green-slate scale tones vs bright aged bone highlights
    max_rb = np.maximum(r, b)
    green_dom = np.clip((g - max_rb * 0.85) / 0.14, 0.0, 1.0)
    bone = np.clip((lum - 0.31) / 0.42, 0.0, 1.0) * (1.0 - 0.32 * green_dom)
    bone = np.clip(bone ** 1.05, 0.0, 1.0)

    # Push green scales almost to black while keeping fine engraved relief readable
    dark_scale = lum ** 1.9
    obs_r = dark_scale * 0.16 + 0.010
    obs_g = dark_scale * 0.13 + 0.008
    obs_b = dark_scale * 0.14 + 0.010

    # Antique aged bone highlights (clear ivory/parchment contrast against black scales)
    bone_r = np.clip(lum * 1.12 + 0.10, 0.0, 0.96)
    bone_g = np.clip(lum * 1.00 + 0.06, 0.0, 0.87)
    bone_b = np.clip(lum * 0.82 + 0.02, 0.0, 0.73)

    mix = np.clip(bone * 1.05, 0.0, 1.0)
    gr = obs_r * (1.0 - mix) + bone_r * mix
    gg = obs_g * (1.0 - mix) + bone_g * mix
    gb = obs_b * (1.0 - mix) + bone_b * mix

    # Deeper obsidian crush specifically on mid/dark green scales
    crush = 1.0 - 0.66 * green_dom * (1.0 - bone * 0.88)
    graded = np.clip(np.stack([gr * crush, gg * crush, gb * crush], axis=-1), 0.0, 1.0)

    # Refined thin silhouette blood-red rim light (never swallows bone highlights)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    alpha_edge = np.clip((blur_array(alpha, 1.3) - blur_array(alpha, 3.2)) * 2.8, 0.0, 1.0) * alpha
    side_bias = 0.55 + 0.45 * np.clip(np.abs((xx - w * 0.5) / (sw * 0.44)), 0.0, 1.0)
    top_bias = 0.65 + 0.35 * np.clip(1.0 - (yy - SRC_PAD) / (sh * 0.95), 0.0, 1.0)
    rim_inner = alpha_edge * (0.68 * side_bias + 0.32 * top_bias)
    # Padded outer aura smoothly decays to zero before reaching canvas edge
    rim_outer = np.clip(blur_array(alpha, 12.0) - alpha * 0.72, 0.0, 1.0)

    # Infinity ribbon artwork mask (for tight light sweep adhesion)
    ribbon_mask = np.zeros((h, w), dtype=np.float32)
    samples = 600
    for i in range(samples):
        u = (2.0 * math.pi * i) / samples
        px, py = infinity_point(u)
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < w and 0 <= iy < h:
            ribbon_mask[iy, ix] = 1.0
    ribbon_mask = np.clip(blur_array(ribbon_mask, 11.5) * 6.5, 0.0, 1.0)
    ribbon_art = ribbon_mask * np.clip(alpha * 1.15, 0.0, 1.0)

    return {
        "graded": graded,
        "alpha": alpha,
        "rim_inner": rim_inner,
        "rim_outer": rim_outer,
        "ribbon_art": ribbon_art,
        "yy": yy,
        "xx": xx,
    }


def make_seamless_mist() -> np.ndarray:
    """Build 100% periodic fBm smoke texture at canonical resolution so 4K matches previews."""
    rng = np.random.default_rng(77)
    mh, mw = 108, 192
    white = rng.standard_normal((mh, mw))
    spec = np.fft.rfft2(white)
    fy = np.fft.fftfreq(mh)[:, None]
    fx = np.fft.rfftfreq(mw)[None, :]
    freq = np.sqrt((fx * 1.25) ** 2 + fy ** 2)
    # Smooth billowy crimson smoke falloff (suppress pixel noise & huge flat DC)
    filt = np.exp(-((freq / 0.055) ** 2)) * (1.0 - np.exp(-((freq / 0.012) ** 2)))
    field = np.fft.irfft2(spec * filt, s=(mh, mw)).astype(np.float32)
    # Add second finer wisp octave
    white2 = rng.standard_normal((mh, mw))
    spec2 = np.fft.rfft2(white2)
    filt2 = np.exp(-((freq / 0.11) ** 2)) * (1.0 - np.exp(-((freq / 0.025) ** 2)))
    field2 = np.fft.irfft2(spec2 * filt2, s=(mh, mw)).astype(np.float32)
    field = (field - field.min()) / (field.max() - field.min() + 1e-6)
    field2 = (field2 - field2.min()) / (field2.max() - field2.min() + 1e-6)
    return 0.65 * field + 0.35 * field2


def make_embers(count: int = 120) -> list[dict]:
    """Deterministic embers with realistic depth variation (sharp specks + soft bokeh)."""
    rng = np.random.default_rng(108)
    embers = []
    for _ in range(count):
        depth = float(rng.uniform(0.25, 1.0))
        far = depth < 0.55
        embers.append(
            {
                "x0": float(rng.uniform(0.06, 0.94)),
                "y0": float(rng.uniform(0.08, 1.18)),
                "speed": float(rng.uniform(0.05, 0.15)) * (0.55 + 0.75 * depth),
                "sway_amp": float(rng.uniform(0.008, 0.030)),
                "sway_freq": float(rng.uniform(0.8, 2.3)),
                "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
                "size": float(rng.uniform(0.7, 1.35) if far else rng.uniform(1.1, 2.25)) * depth,
                "warm": float(rng.uniform(0.0, 1.0)),
                "depth": depth,
            }
        )
    return embers


def heartbeat_signal(t: float) -> float:
    """Single regal double-thump heartbeat pulse around t=6.15s..6.55s."""
    b1 = math.exp(-((t - 6.18) / 0.13) ** 2) * 1.0
    b2 = math.exp(-((t - 6.48) / 0.19) ** 2) * 0.58
    return min(1.0, b1 + b2)


def build_frame_cache(out_w: int, out_h: int, mist_tex: np.ndarray, embers: list[dict]) -> dict:
    """Precompute resolution-dependent grids and ember kernels once for fast 4K encoding."""
    mh, mw = mist_tex.shape
    my = np.linspace(0.0, 1.0, mh, dtype=np.float32)[:, None]
    mx = np.linspace(-1.0, 1.0, mw, dtype=np.float32)[None, :]
    radial_bg = np.exp(-((mx / 0.80) ** 2 + ((my - 0.54) / 0.54) ** 2))

    vy = (np.arange(out_h, dtype=np.float32)[:, None] / out_h) * 2.0 - 1.0
    vx = (np.arange(out_w, dtype=np.float32)[None, :] / out_w) * 2.0 - 1.0
    vig = np.clip(1.0 - 0.42 * (vx * vx * 0.72 + vy * vy), 0.32, 1.0)

    yy_f = (np.arange(out_h, dtype=np.float32)[:, None] - out_h * 0.5) / out_h
    xx_f = (np.arange(out_w, dtype=np.float32)[None, :] - out_w * 0.5) / out_h
    dist = np.sqrt(xx_f * xx_f + yy_f * yy_f)

    # Precompute small Gaussian kernels keyed by integer radius
    scale_res = out_h / 540.0
    kernels: dict[int, np.ndarray] = {}
    for e in embers:
        rad = max(1, int(round(e["size"] * scale_res * 1.25)))
        if rad not in kernels:
            pad = rad * 4
            ky, kx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float32)
            d2 = kx * kx + ky * ky
            sig = max(0.65, rad * 0.52)
            kernels[rad] = (
                np.exp(-d2 / (2.0 * sig ** 2))
                + np.exp(-d2 / (2.0 * (sig * 2.9) ** 2)) * 0.30
            )

    return {
        "radial_bg": radial_bg,
        "vig": vig,
        "dist": dist,
        "kernels": kernels,
        "frame_buf": np.empty((out_h, out_w, 3), dtype=np.float32),
        "out_buf": np.empty((out_h, out_w, 3), dtype=np.uint8),
        "mist_shifted": np.roll(mist_tex, mh // 3, axis=0),
    }


def render_frame(
    t: float,
    out_w: int,
    out_h: int,
    assets: dict[str, np.ndarray],
    mist_tex: np.ndarray,
    embers: list[dict],
    cache: dict | None = None,
) -> np.ndarray:
    """Render one RGB uint8 frame at timestamp t in [0, 8.0]."""
    if cache is None:
        cache = build_frame_cache(out_w, out_h, mist_tex, embers)

    pad_h, pad_w = assets["alpha"].shape
    src_h = pad_h - 2 * SRC_PAD

    # Timeline envelopes
    mist_in = smoothstep(0.0, 0.95, t) * (1.0 - 0.16 * smoothstep(6.9, 8.0, t))
    sweep_prog = (t - 2.0) / 2.0
    sweep_active = smoothstep(1.92, 2.12, t) * (1.0 - smoothstep(3.85, 4.35, t))
    emerge = smoothstep(3.45, 5.55, t)
    push_in = 0.91 + 0.09 * ease_out_cubic((t - 3.6) / 2.6)
    hb = heartbeat_signal(t)
    scale_mult = push_in * (1.0 + 0.025 * hb)

    base_vis = 0.03 + 0.25 * smoothstep(2.1, 3.8, t) + 0.72 * emerge
    rim_vis = 0.12 * mist_in + 0.36 * smoothstep(2.0, 3.7, t) + 0.52 * emerge + 0.42 * hb
    ember_vis = smoothstep(3.4, 4.5, t) * (1.0 - 0.10 * smoothstep(7.4, 8.0, t))

    # 1. Near-black obsidian background + seamless swirling blood-red mist
    scale_res = out_h / 540.0
    frame = cache["frame_buf"]
    frame[:, :, 0] = 0.015
    frame[:, :, 1] = 0.010
    frame[:, :, 2] = 0.013

    mh, mw = mist_tex.shape
    s1 = int((t * 0.032 * mw) % mw)
    s2 = int((-t * 0.019 * mw) % mw)
    m_raw = 0.58 * np.roll(mist_tex, s1, axis=1) + 0.42 * np.roll(cache["mist_shifted"], s2, axis=1)
    mist_m = np.clip((m_raw - 0.34) * 1.9, 0.0, 1.0) * cache["radial_bg"]
    mist_up = (
        np.asarray(
            Image.fromarray((mist_m * 255.0).astype(np.uint8), mode="L").resize(
                (out_w, out_h), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        )
        / 255.0
    )

    mist_strength = mist_in * (0.72 + 0.18 * emerge + 0.36 * hb)
    frame[:, :, 0] += mist_up * (0.42 * mist_strength)
    frame[:, :, 1] += mist_up * (0.030 * mist_strength)
    frame[:, :, 2] += mist_up * (0.044 * mist_strength)

    # Subtle wide atmospheric heartbeat bloom (soft pressure wave, no hard ring)
    if t > 6.08 and t < 7.50:
        rp = (t - 6.08) / 1.42
        ring_r = 0.16 + 0.38 * ease_out_cubic(rp)
        ring_fade = ((1.0 - rp) ** 2.4) * 0.17
        wave = np.exp(-((cache["dist"] - ring_r) / 0.055) ** 2) * ring_fade
        frame[:, :, 0] += wave * 0.82
        frame[:, :, 1] += wave * 0.06
        frame[:, :, 2] += wave * 0.09

    # 2. Compose emblem layer on padded 556x556 canvas
    emb = np.zeros((pad_h, pad_w, 3), dtype=np.float32)
    alpha = assets["alpha"]
    graded = assets["graded"]
    yy, xx = assets["yy"], assets["xx"]

    dist_c = np.sqrt(((xx - (230.0 + SRC_PAD)) / 230.0) ** 2 + ((yy - (230.0 + SRC_PAD)) / 230.0) ** 2)
    reveal_r = 0.08 + 1.42 * emerge
    shadow_open = np.clip((reveal_r - dist_c) / 0.48, 0.0, 1.0)
    vis = np.maximum(base_vis * 0.32, base_vis * shadow_open)
    emb += graded * vis[:, :, None]

    # Thin regal blood-red silhouette rim light (preserves bone highlights!)
    rim_in = assets["rim_inner"] * rim_vis
    emb[:, :, 0] += rim_in * 0.62
    emb[:, :, 1] += rim_in * 0.042
    emb[:, :, 2] += rim_in * 0.065

    # Early subtle crest glint in darkness
    if t >= 0.4:
        early_rim = assets["rim_inner"] * (0.14 * smoothstep(0.4, 1.8, t)) * (1.0 - emerge)
        emb[:, :, 0] += early_rim * 0.52
        emb[:, :, 1] += early_rim * 0.03
        emb[:, :, 2] += early_rim * 0.05

    # 2b. Infinity loop light sweep (2–4s): hot aged-bone head + long crimson trail
    if sweep_active > 0.001:
        u_head = min(1.12, max(0.0, sweep_prog)) * 2.0 * math.pi
        trail_len = 2.45
        sweep_glow = np.zeros((pad_h, pad_w), dtype=np.float32)
        head_glow = np.zeros((pad_h, pad_w), dtype=np.float32)
        steps = 110
        for i in range(steps):
            frac = i / max(1, steps - 1)
            u = u_head - frac * trail_len
            if u < 0.0:
                continue
            px, py = infinity_point(u)
            fall = (1.0 - frac) ** 1.75
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            sweep_glow += fall * np.exp(-d2 / (2.0 * 7.8 ** 2)) * 0.095
            if i == 0:
                head_glow = np.exp(-d2 / (2.0 * 9.5 ** 2))
        sweep_glow = np.clip(sweep_glow, 0.0, 1.8) * sweep_active
        band_boost = 0.22 + 1.55 * assets["ribbon_art"]
        sg = sweep_glow * band_boost
        emb[:, :, 0] += sg * 0.98 + head_glow * sweep_active * 1.25
        emb[:, :, 1] += sg * 0.46 + head_glow * sweep_active * 0.96
        emb[:, :, 2] += sg * 0.34 + head_glow * sweep_active * 0.72
        emb += graded * np.clip(sweep_glow * 1.5, 0.0, 0.95)[:, :, None] * assets["ribbon_art"][:, :, None]

    # Subtle lasting sheen along infinity band after sweep completes
    if t > 3.6:
        loop_hold = smoothstep(3.6, 4.4, t) * (0.10 + 0.20 * hb)
        ra = assets["ribbon_art"] * loop_hold
        emb[:, :, 0] += ra * 0.36
        emb[:, :, 1] += ra * 0.08
        emb[:, :, 2] += ra * 0.07

    # 2c. Igniting eyes (0–2s) — dominant center pair first, then outer 6
    eye_flare = np.zeros((pad_h, pad_w, 3), dtype=np.float32)
    for g_idx, (t0, tdur, pts) in enumerate(EYE_GROUPS):
        if t < t0:
            continue
        ign = smoothstep(t0, t0 + tdur, t)
        flicker = 1.0 + 0.24 * math.sin((t - t0) * 34.0) * math.exp(-(t - t0) * 5.0)
        base_pow = 1.32 if g_idx == 0 else 0.76
        settle = 1.0 - 0.16 * smoothstep(2.4, 5.2, t)
        power = base_pow * ign * flicker * (1.0 + 0.40 * hb) * settle
        for ex, ey, rad in pts:
            ex_p, ey_p = ex + SRC_PAD, ey + SRC_PAD
            d2 = (xx - ex_p) ** 2 + (yy - ey_p) ** 2
            core = np.exp(-d2 / (2.0 * (rad * 0.52) ** 2))
            halo = np.exp(-d2 / (2.0 * (rad * 2.7) ** 2))
            streak = np.exp(-((yy - ey_p) ** 2) / (2.0 * (rad * 0.34) ** 2)) * np.exp(
                -((xx - ex_p) ** 2) / (2.0 * (rad * (5.6 if g_idx == 0 else 3.0)) ** 2)
            )
            eye_flare[:, :, 0] += (core * 1.15 + halo * 0.58 + streak * 0.32) * power
            eye_flare[:, :, 1] += (core * 0.88 + halo * 0.07 + streak * 0.11) * power
            eye_flare[:, :, 2] += (core * 0.64 + halo * 0.05 + streak * 0.07) * power

    emb += eye_flare

    # Resize padded emblem cleanly (keeps exact ratio to 460px source art!)
    art_px = out_h * BASE_EMBLEM_FRAC_OF_HEIGHT * scale_mult
    pad_target_px = max(64, int(round(art_px * (pad_h / src_h))))
    emb_pil = Image.fromarray(np.clip(emb * 255.0, 0, 255).astype(np.uint8), mode="RGB").resize(
        (pad_target_px, pad_target_px), Image.Resampling.LANCZOS
    )
    emb_pil = emb_pil.filter(ImageFilter.UnsharpMask(radius=0.9, percent=40, threshold=4))
    emb_scaled = np.asarray(emb_pil, dtype=np.float32) / 255.0

    alpha_scaled = (
        np.asarray(
            Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                (pad_target_px, pad_target_px), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    halo_scaled = (
        np.asarray(
            Image.fromarray(np.clip(assets["rim_outer"] * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                (pad_target_px, pad_target_px), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        / 255.0
    )

    x0 = (out_w - pad_target_px) // 2
    y0 = (out_h - pad_target_px) // 2
    roi = frame[y0 : y0 + pad_target_px, x0 : x0 + pad_target_px]
    halo_pow = rim_vis * (0.44 + 0.44 * hb)
    roi[:, :, 0] += halo_scaled * (0.52 * halo_pow)
    roi[:, :, 1] += halo_scaled * (0.03 * halo_pow)
    roi[:, :, 2] += halo_scaled * (0.05 * halo_pow)

    body_a = np.clip(alpha_scaled * (0.12 + 0.88 * max(base_vis * 0.6, emerge)), 0.0, 1.0)[:, :, None]
    roi *= 1.0 - body_a * 0.90
    roi += emb_scaled

    # 3. Drifting embers (4–8s) using cached Gaussian kernels
    if ember_vis > 0.01:
        kernels = cache["kernels"]
        for e in embers:
            ey = (e["y0"] - e["speed"] * max(0.0, t - 3.0)) % 1.15 - 0.05
            ex = e["x0"] + e["sway_amp"] * math.sin(t * e["sway_freq"] + e["phase"])
            px = int(round(ex * out_w))
            py = int(round(ey * out_h))
            rad = max(1, int(round(e["size"] * scale_res * 1.25)))
            pad = rad * 4
            if px + pad < 0 or px - pad >= out_w or py + pad < 0 or py - pad >= out_h:
                continue
            sx0, sx1 = max(0, px - pad), min(out_w, px + pad + 1)
            sy0, sy1 = max(0, py - pad), min(out_h, py + pad + 1)
            kx0, ky0 = sx0 - (px - pad), sy0 - (py - pad)
            kx1, ky1 = kx0 + (sx1 - sx0), ky0 + (sy1 - sy0)
            kern = kernels[rad][ky0:ky1, kx0:kx1]
            tw = 0.66 + 0.34 * math.sin(t * 4.2 + e["phase"] * 2.0)
            fade_y = smoothstep(-0.04, 0.14, ey) * (1.0 - smoothstep(0.84, 1.04, ey))
            amp = ember_vis * e["depth"] * tw * fade_y
            patch = frame[sy0:sy1, sx0:sx1]
            patch[:, :, 0] += kern * (0.96 * amp)
            patch[:, :, 1] += kern * ((0.16 + 0.58 * e["warm"]) * amp)
            patch[:, :, 2] += kern * ((0.10 + 0.34 * e["warm"]) * amp)

    # 4. Filmic vignette + gentle opening fade from pure black (in-place)
    frame *= cache["vig"][:, :, None]
    fade_in = smoothstep(0.0, 0.25, t)
    if fade_in < 0.9999:
        frame *= fade_in

    np.clip(frame, 0.0, 1.0, out=frame)
    frame *= 255.0
    np.copyto(cache["out_buf"], frame, casting="unsafe")
    return cache["out_buf"]


def render_stills() -> None:
    STILLS_DIR.mkdir(parents=True, exist_ok=True)
    assets = build_graded_assets()
    out_w, out_h = 960, 540
    mist_tex = make_seamless_mist()
    embers = make_embers()
    cache = build_frame_cache(out_w, out_h, mist_tex, embers)

    shots = [
        ("still_1_eyes.png", 1.75),     # Act 1: red mist + eyes ignited
        ("still_2_sweep.png", 3.12),    # Act 2: light sweep tracing infinity loop
        ("still_3_emblem.png", 6.22),   # Act 3-4: emerged hydra, embers, heartbeat pulse
    ]
    for name, t in shots:
        rgb = render_frame(t, out_w, out_h, assets, mist_tex, embers, cache)
        out_path = STILLS_DIR / name
        Image.fromarray(rgb, mode="RGB").save(out_path)
        print(f"Saved {out_path} (t={t:.2f}s, {out_w}x{out_h})")


def render_video() -> None:
    out_w, out_h = 3840, 2160
    total_frames = int(round(DURATION * FPS))
    assets = build_graded_assets()
    mist_tex = make_seamless_mist()
    embers = make_embers()
    cache = build_frame_cache(out_w, out_h, mist_tex, embers)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "15",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(VIDEO_OUT),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f_idx in range(total_frames):
            t = f_idx / FPS
            rgb = render_frame(t, out_w, out_h, assets, mist_tex, embers, cache)
            proc.stdin.write(rgb.data)
            if f_idx % 60 == 0 or f_idx == total_frames - 1:
                print(f"Frame {f_idx + 1}/{total_frames} (t={t:.2f}s)", flush=True)
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            sys.exit(f"ffmpeg exited with status {ret}")
    print(f"Rendered {VIDEO_OUT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true", help="Render 3 preview stills at 960x540")
    parser.add_argument("--video", action="store_true", help="Render 3840x2160 60fps MP4 via ffmpeg")
    args = parser.parse_args()
    if args.video:
        render_video()
    else:
        render_stills()


if __name__ == "__main__":
    main()
