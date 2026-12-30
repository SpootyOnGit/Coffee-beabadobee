# -*- coding: utf-8 -*-
"""
Coffee (beabadoobee) — Melody as a Mathematical Function
========================================================
Generates a mathematical animation of the melody of "Coffee" by beabadoobee on x–y axes,
together with matching fingerpicked acoustic-guitar audio synthesized from scratch
using Fourier harmonic series (no external audio samples needed).

Outputs (written next to this script):
  - coffee_math_landscape.mp4 : 16:9 (1280x720) for YouTube / desktop
  - coffee_math_reels.mp4     : 9:16 (1080x1920) with Instagram Reels safe zones

Usage:
  python make_video.py                          # render both orientations with sound
  python make_video.py --orientation vertical   # only 9:16 Reels version
  python make_video.py --orientation landscape  # only 16:9 version
  python make_video.py --preview                # save preview PNGs + run layout self-check

Requirements:
  pip install -r requirements.txt
"""
import argparse
import math
import os
import subprocess
import tempfile
import time
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import arabic_reshaper
try:
    from bidi.algorithm import get_display
    HAS_BIDI = True
except Exception:
    try:
        from bidi import get_display
        HAS_BIDI = True
    except Exception:
        HAS_BIDI = False

import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------ Musical Constants ------------------------------
SR = 44100
BPM = 118.0
BEAT = 60.0 / BPM  # ~0.50847 seconds per quarter-note beat
FPS = 30
TOTAL_TIME = 26.4  # last note ends at beat 48 (24.41 s) + natural ring-out and reverb tail
N_FRAMES = int(round(TOTAL_TIME * FPS))

NOTE_NAMES = {
    45: "A2", 50: "D3", 52: "E3", 56: "G#3", 57: "A3", 60: "C4", 61: "C#4", 64: "E4",
    66: "F#4", 68: "G#4", 69: "A4", 71: "B4", 73: "C#5", 74: "D5", 76: "E5", 78: "F#5",
}


def midi_to_freq(m):
    """Equal temperament: MIDI note number n -> frequency in Hz."""
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


# Melody events: (start_beat, midi_note, duration_in_beats)
# Intro (beats 0..16) is the fingerpicked guitar motif; Verse (beats 16..48) is the 4 vocal lines.
MELODY = [
    # Intro over A: C#5 E5 E5 C#5 | C#5 F#5 C#5
    (0.0, 73, 1.5), (1.5, 76, 1.0), (2.5, 76, 0.5), (3.0, 73, 1.0),
    (4.0, 73, 1.0), (5.0, 78, 1.0), (6.0, 73, 2.0),
    # Intro over Amaj7: C#5 E5 E5 B4
    (8.0, 73, 1.5), (9.5, 76, 1.0), (10.5, 76, 0.5), (11.0, 71, 3.0),

    # Verse line 1 over A: C#5 E5 E5 C#5 C#5 F#5 C#5
    (16.0, 73, 1.5), (17.5, 76, 1.0), (18.5, 76, 0.5), (19.0, 73, 1.0),
    (20.0, 73, 1.0), (21.0, 78, 1.0), (22.0, 73, 2.0),

    # Verse line 2 over Amaj7: C#5 E5 E5 B4
    (24.0, 73, 1.5), (25.5, 76, 1.0), (26.5, 76, 0.5), (27.0, 71, 3.0),

    # Verse line 3 over Dmaj7: A4 E5 C#5 B4 C#5 B4 A4 A4 B4 C#5
    (32.0, 69, 1.0), (33.0, 76, 0.5), (33.5, 73, 0.5), (34.0, 71, 1.0),
    (35.0, 73, 0.5), (35.5, 71, 0.5), (36.0, 69, 1.0), (37.0, 69, 0.5),
    (37.5, 71, 0.5), (38.0, 73, 2.0),

    # Verse line 4 over D7: A4 E5 C#5 B4 C#5 B4 E5 E5 C#5 B4 A4
    (40.0, 69, 1.0), (41.0, 76, 0.5), (41.5, 73, 0.5), (42.0, 71, 1.0),
    (43.0, 73, 0.5), (43.5, 71, 0.5), (44.0, 76, 0.5), (44.5, 76, 0.5),
    (45.0, 73, 1.0), (46.0, 71, 0.5), (46.5, 69, 1.5),
]

# Chord accompaniment: (start_beat, end_beat, chord_name, bass_midi, arpeggio_tones)
CHORDS = [
    (0.0, 8.0, "A", 45, [52, 57, 61, 64]),
    (8.0, 16.0, "Amaj7", 45, [52, 56, 61, 64]),
    (16.0, 24.0, "A", 45, [52, 57, 61, 64]),
    (24.0, 32.0, "Amaj7", 45, [52, 56, 61, 64]),
    (32.0, 40.0, "Dmaj7", 50, [57, 61, 66, 64]),
    (40.0, 48.0, "D7", 50, [57, 60, 66, 64]),
]

SEGMENTS = []
for (b, m, d) in MELODY:
    ts, te = b * BEAT, (b + d) * BEAT
    SEGMENTS.append((ts, te, m, midi_to_freq(m), NOTE_NAMES.get(m, str(m))))

MELODY_END_S = MELODY[-1][0] * BEAT + MELODY[-1][2] * BEAT

# Palette (warm coffee / espresso theme)
CREAM = (245, 230, 211)
DIM_CREAM = (172, 146, 120)
CARAMEL = (255, 184, 92)
BRIGHT = (255, 230, 180)
GRID = (54, 38, 28)
PANEL_BG = (31, 21, 16)


# ------------------------------ Guitar Audio Synthesis ------------------------------
def synth_pluck(freq, dur, n_harm=14, decay_base=1.15, harmonic_decay=0.62, bright=1.15):
    """Additive Fourier-series plucked-string model with stiffness inharmonicity.
    Returns a peak-normalized float64 waveform at SR Hz."""
    length = int((dur + 1.3) * SR)
    t = np.arange(length, dtype=np.float64) / SR
    sig = np.zeros(length, dtype=np.float64)
    B = 0.00025  # string inharmonicity
    for k in range(1, n_harm + 1):
        fk = k * freq * math.sqrt(1.0 + B * k * k)
        if fk > SR * 0.44:
            break
        amp = 1.0 / (k ** bright)
        decay = decay_base + harmonic_decay * (k - 1)
        env = np.exp(-decay * t)
        phase = 0.18 * k * (k - 1)
        sig += amp * env * np.sin(2.0 * np.pi * fk * t + phase)
    attack = 1.0 - np.exp(-t / 0.0038)
    release = np.ones_like(t)
    mask = t > dur
    release[mask] = np.exp(-(t[mask] - dur) / 0.12)
    tail_fade = np.clip((dur + 1.3 - t) / 0.08, 0.0, 1.0)
    sig = sig * attack * release * tail_fade
    peak = np.max(np.abs(sig))
    if peak > 1e-9:
        sig /= peak
    return sig


def fft_convolve(x, ir):
    n = len(x) + len(ir) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)
    return y[:len(x)]


def make_reverb_ir(seconds=1.5, seed=7):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-t * 3.6)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    lp = 1.0 / (1.0 + (freqs / 2200.0) ** 2)
    ir = np.fft.irfft(np.fft.rfft(ir) * lp, n)
    pre = int(0.014 * SR)
    ir[:pre] *= np.linspace(0, 1, pre)
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    return ir * 0.5


def build_accompaniment():
    notes = []
    arp_pattern = [0, 1, 2, 3, 2, 1, 3, 2]
    for (b0, b1, name, bass_m, tones) in CHORDS:
        b = b0
        while b < b1 - 1e-6:
            half_idx = int(round((b - b0) * 2))
            if half_idx % 4 == 0:
                notes.append((b * BEAT, bass_m, 1.9 * BEAT, 0.24, "bass"))
            elif half_idx % 8 == 6:
                notes.append((b * BEAT, bass_m + 7, 1.2 * BEAT, 0.14, "bass"))
            tone_m = tones[arp_pattern[half_idx % len(arp_pattern)] % len(tones)]
            vel = 0.085 if half_idx % 2 == 0 else 0.062
            vel *= 1.0 + 0.10 * math.sin(half_idx * 1.7 + b0)
            micro = 0.011 + 0.0025 * math.sin(half_idx * 2.3)
            notes.append((b * BEAT + micro, tone_m, 1.7 * BEAT, vel, "chord"))
            b += 0.5
    return notes


def synthesize_audio(wav_path):
    """Synthesize stereo melody + fingerpicked accompaniment + reverb, write WAV, return mono mix."""
    total_samples = int(TOTAL_TIME * SR)
    mix_l = np.zeros(total_samples, dtype=np.float64)
    mix_r = np.zeros(total_samples, dtype=np.float64)
    cache = {}

    def get_pluck(freq, dur, kind):
        key = (round(freq, 2), round(dur, 2), kind)
        if key not in cache:
            if kind == "melody":
                cache[key] = synth_pluck(freq, dur, n_harm=14, decay_base=0.85, harmonic_decay=0.55, bright=1.12)
            elif kind == "bass":
                cache[key] = synth_pluck(freq, dur, n_harm=8, decay_base=1.3, harmonic_decay=0.85, bright=1.45)
            else:
                cache[key] = synth_pluck(freq, dur, n_harm=10, decay_base=1.2, harmonic_decay=0.7, bright=1.3)
        return cache[key]

    def add_note(start_s, pluck_sig, gain, pan):
        i0 = int(start_s * SR)
        if i0 >= total_samples:
            return
        seg = pluck_sig[:total_samples - i0] * gain
        ang = pan * math.pi / 4.0
        mix_l[i0:i0 + len(seg)] += seg * math.cos(ang)
        mix_r[i0:i0 + len(seg)] += seg * math.sin(ang)

    for (ts, te, m, freq, name) in SEGMENTS:
        add_note(ts, get_pluck(freq, max(0.05, te - ts - 0.015), "melody"), 0.42, pan=0.92)

    for (ts, m, dur, gain, kind) in build_accompaniment():
        pan = 1.20 if kind == "bass" else (1.14 if (int(round(ts / BEAT * 2)) % 2 == 0) else 1.24)
        add_note(ts, get_pluck(midi_to_freq(m), dur, kind), gain, pan=pan)

    ir_l = make_reverb_ir(1.6, seed=11)
    ir_r = make_reverb_ir(1.6, seed=29)
    mix_l = mix_l + 0.24 * fft_convolve(mix_l, ir_l)[:total_samples]
    mix_r = mix_r + 0.24 * fft_convolve(mix_r, ir_r)[:total_samples]

    peak = max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r)), 1e-9)
    mix_l *= 0.87 / peak
    mix_r *= 0.87 / peak
    fade_in = int(0.015 * SR)
    mix_l[:fade_in] *= np.linspace(0, 1, fade_in)
    mix_r[:fade_in] *= np.linspace(0, 1, fade_in)
    fade_out = int(1.8 * SR)
    fo = np.linspace(1, 0, fade_out) ** 1.6
    mix_l[-fade_out:] *= fo
    mix_r[-fade_out:] *= fo

    stereo = np.stack([mix_l, mix_r], axis=1)
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    return 0.5 * (mix_l + mix_r)


# ------------------------------ Fonts & Math Rendering ------------------------------
def _find_font(bold=False):
    candidates = []
    if os.name == "nt":
        candidates = [
            os.path.join("C:\\Windows\\Fonts", "tahomabd.ttf" if bold else "tahoma.ttf"),
            os.path.join("C:\\Windows\\Fonts", "tahoma.ttf"),
            os.path.join("C:\\Windows\\Fonts", "segoeui.ttf"),
            os.path.join("C:\\Windows\\Fonts", "arial.ttf"),
        ]
    candidates += [
        "/System/Library/Fonts/Supplemental/Tahoma.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    # Last resort: matplotlib's bundled DejaVuSans
    import matplotlib
    base = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    return os.path.join(base, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")


def load_font(size, bold=False):
    return ImageFont.truetype(_find_font(bold), size)


def fa(text):
    """Shape Persian/Arabic letters and reorder RTL/LTR runs for PIL drawing."""
    reshaped = arabic_reshaper.reshape(text)
    if HAS_BIDI:
        return get_display(reshaped)
    return reshaped[::-1]


def render_mathtext(tex, fontsize=18, color=(245, 230, 211), dpi=120):
    """Render LaTeX-style math via matplotlib mathtext onto a tightly cropped transparent RGBA image."""
    fig = Figure(figsize=(9.0, 1.5), dpi=dpi, facecolor=(0, 0, 0, 0), edgecolor="none")
    fig.patch.set_alpha(0.0)
    canvas = FigureCanvasAgg(fig)
    rgba_col = (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0, 1.0)
    fig.text(0.005, 0.5, tex, fontsize=fontsize, color=rgba_col, va="center", ha="left")
    canvas.draw()
    arr = np.asarray(canvas.buffer_rgba()).copy()
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 8)
    if len(xs) == 0:
        return Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    y0, y1 = max(0, int(ys.min()) - 2), min(arr.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(arr.shape[1], int(xs.max()) + 3)
    return Image.fromarray(arr[y0:y1, x0:x1])


def gradient_image(width, height, top=(31, 21, 16), bottom=(20, 13, 10)):
    yy = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    r = np.broadcast_to(top[0] + (bottom[0] - top[0]) * yy, (height, width)).astype(np.uint8)
    g = np.broadcast_to(top[1] + (bottom[1] - top[1]) * yy, (height, width)).astype(np.uint8)
    b = np.broadcast_to(top[2] + (bottom[2] - top[2]) * yy, (height, width)).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1))


def axis_arrows(dr, x0, y0, x1, y1, color=CREAM, width=2):
    dr.line([(x0 - 4, y1), (x1 + 12, y1)], fill=color, width=width)
    s = width + 3
    dr.polygon([(x1 + 12, y1), (x1 + 12 - s, y1 - s + 1), (x1 + 12 - s, y1 + s - 1)], fill=color)
    dr.line([(x0, y1 + 4), (x0, y0 - 12)], fill=color, width=width)
    dr.polygon([(x0, y0 - 12), (x0 - (s - 1), y0 - 12 + s), (x0 + (s - 1), y0 - 12 + s)], fill=color)


def rects_overlap(a, b, pad=0):
    return (max(a[0], b[0]) < min(a[2], b[2]) - pad) and (max(a[1], b[1]) < min(a[3], b[3]) - pad)


PITCH_LEVELS = [("A4", 440.0), ("B4", 493.88), ("C#5", 554.37), ("E5", 659.25), ("F#5", 739.99)]


def compute_note_labels(segments, t_now, win_start, win_end, box, f_min, f_max, font, dr):
    """Compute non-overlapping (text, x, y, color, is_active) labels for visible steps."""
    x0, y0, x1, y1 = box
    win_len = win_end - win_start

    def tx(t):
        return x0 + (t - win_start) / win_len * (x1 - x0)

    def fy(f):
        return y1 - (f - f_min) / (f_max - f_min) * (y1 - y0)

    vis = []
    for (ts, te, m, f, name) in segments:
        if te < win_start or ts > win_end:
            continue
        sx0, sx1 = max(x0, tx(ts)), min(x1, tx(te))
        active = (ts <= t_now < te)
        vis.append((0 if active else 1, ts, te, sx0, sx1, f, name, active))
    vis.sort(key=lambda z: (z[0], z[1]))

    label_rects, out = [], []
    pill_bottom = y0 + 2 + int(font.size * 1.45)
    y_off = -int(round(font.size * 1.5))
    for (_, ts, te, sx0, sx1, f, name, active) in vis:
        cx = 0.5 * (sx0 + sx1)
        yy = fy(f)
        tw = dr.textlength(name, font=font)
        lx = min(x1 - tw - 2, max(x0 + 2, cx - tw / 2))
        ly = yy + y_off
        bb = dr.textbbox((lx, ly), name, font=font)
        rect = (bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2)
        if bb[1] < pill_bottom + 4 or ly < y0:
            continue
        if any(rects_overlap(rect, r0) for r0 in label_rects):
            continue
        label_rects.append(rect)
        col = BRIGHT if active else ((205, 152, 92) if ts < t_now else (142, 110, 80))
        out.append((name, lx, ly, col))
    return out


def draw_melody_plot(dr, box, t_now, win_len, f_min, f_max, font_small, font_note, font_axis):
    """Draw grid, axes, chords, step-function curve, labels and glowing moving point."""
    x0, y0, x1, y1 = box
    win_start = max(0.0, min(t_now - win_len * 0.28, max(0.0, MELODY_END_S + 0.8 - win_len)))
    win_end = win_start + win_len

    def tx(t):
        return x0 + (t - win_start) / win_len * (x1 - x0)

    def fy(f):
        return y1 - (f - f_min) / (f_max - f_min) * (y1 - y0)

    for pname, pf in PITCH_LEVELS:
        yy = fy(pf)
        for gx in range(int(x0) + 4, int(x1), 12):
            dr.line([(gx, yy), (min(gx + 5, x1), yy)], fill=GRID, width=1)
        lbl = f"{pname} · {pf:.0f}"
        tw = dr.textlength(lbl, font=font_small)
        dr.text((x0 - 12 - tw, yy - font_small.size * 0.6), lbl, font=font_small, fill=(200, 168, 130))
        dr.line([(x0 - 5, yy), (x0, yy)], fill=CREAM, width=2)

    step_sec = 1 if win_len <= 7.5 else 2
    for ts_tick in range(0, 28, step_sec):
        if win_start - 0.01 <= ts_tick <= win_end + 0.01:
            xx = min(x1, max(x0, tx(ts_tick)))
            dr.line([(xx, y1), (xx, y1 + 5)], fill=CREAM, width=2)
            lbl = str(ts_tick)
            dr.text((xx - dr.textlength(lbl, font=font_small) / 2, y1 + 7), lbl, font=font_small, fill=DIM_CREAM)
        if win_start < ts_tick < win_end:
            xx = tx(ts_tick)
            for gy in range(int(y0), int(y1), 10):
                dr.line([(xx, gy), (xx, min(gy + 4, y1))], fill=(42, 29, 22), width=1)

    axis_arrows(dr, x0, y0, x1, y1)
    dr.text((x1 + 16, y1 - font_axis.size * 0.65), "x", font=font_axis, fill=CREAM)

    for (b0, b1, cname, bass, tones) in CHORDS:
        ct0, ct1 = b0 * BEAT, b1 * BEAT
        if ct1 < win_start or ct0 > win_end:
            continue
        if x0 < tx(ct0) < x1:
            dr.line([(tx(ct0), y0 + 32), (tx(ct0), y1)], fill=(64, 44, 30), width=1)
        sx0, sx1 = max(x0, tx(ct0)), min(x1, tx(ct1))
        midx = 0.5 * (sx0 + sx1)
        tw = dr.textlength(cname, font=font_note)
        ph = int(font_note.size * 1.45)
        if sx1 - sx0 > tw + 18:
            dr.rounded_rectangle((midx - tw / 2 - 8, y0 + 2, midx + tw / 2 + 8, y0 + 2 + ph), radius=7, fill=(62, 41, 26))
            dr.text((midx - tw / 2, y0 + 4), cname, font=font_note, fill=(238, 192, 132))

    # Faint preview of full step function
    fpts = []
    for (ts, te, m, f, name) in SEGMENTS:
        a, b = max(ts, win_start), min(te, win_end)
        if b <= a:
            continue
        yy = fy(f)
        if fpts:
            fpts.append((tx(a), fpts[-1][1]))
        fpts.append((tx(a), yy))
        fpts.append((tx(b), yy))
    if len(fpts) > 1:
        dr.line(fpts, fill=(104, 72, 46), width=2)

    # Played bright step curve up to t_now
    pts = []
    for (ts, te, m, f, name) in SEGMENTS:
        if ts > min(t_now, win_end):
            break
        seg_t0, seg_t1 = max(ts, win_start), min(te, t_now, win_end)
        if seg_t1 <= seg_t0:
            continue
        yy = fy(f)
        if pts:
            pts.append((tx(seg_t0), pts[-1][1]))
        pts.append((tx(seg_t0), yy))
        pts.append((tx(seg_t1), yy))
    if len(pts) > 1:
        dr.line(pts, fill=(118, 70, 30), width=10)
        dr.line(pts, fill=(240, 150, 58), width=5)
        dr.line(pts, fill=BRIGHT, width=2)

    # Non-overlapping note labels
    labels = compute_note_labels(SEGMENTS, t_now, win_start, win_end, box, f_min, f_max, font_note, dr)
    for (name, lx, ly, col) in labels:
        dr.text((lx, ly), name, font=font_note, fill=col)

    # Moving point (x, y) = (t, f(t))
    active_i = -1
    for i, (ts, te, m, f, name) in enumerate(SEGMENTS):
        if ts <= t_now:
            active_i = i
    if active_i >= 0:
        _, _, cm, cf, cname = SEGMENTS[active_i]
        px, py = min(x1, max(x0, tx(t_now))), fy(cf)
        for yy in range(int(py), int(y1), 8):
            dr.line([(px, yy), (px, min(yy + 4, y1))], fill=(200, 145, 85), width=1)
        for xx in range(int(x0), int(px), 8):
            dr.line([(xx, py), (min(xx + 4, px), py)], fill=(200, 145, 85), width=1)
        r_out = int(round(font_axis.size * 0.8))
        dr.ellipse((px - r_out, py - r_out, px + r_out, py + r_out), fill=(128, 78, 34))
        r_mid = int(r_out * 0.62)
        dr.ellipse((px - r_mid, py - r_mid, px + r_mid, py + r_mid), fill=(255, 160, 62))
        r_in = max(3, int(r_mid * 0.5))
        dr.ellipse((px - r_in, py - r_in, px + r_in, py + r_in), fill=(255, 248, 226))

    return win_start, win_end


def draw_waveform(dr, mono_audio, t_now, box, font_small, amp_gain=1.45, win_ms=16.0):
    wx0, wy0, wx1, wy1 = box
    cy = 0.5 * (wy0 + wy1)
    dr.line([(wx0, cy), (wx1, cy)], fill=(74, 51, 37), width=1)
    dr.text((wx0 - 48, wy0 - 4), "+A", font=font_small, fill=DIM_CREAM)
    dr.text((wx0 - 36, cy - 9), "0", font=font_small, fill=DIM_CREAM)
    dr.text((wx0 - 48, wy1 - 22), "-A", font=font_small, fill=DIM_CREAM)
    axis_arrows(dr, wx0, wy0, wx1, wy1)
    dr.text((wx1 + 14, wy1 - 16), "x", font=font_small, fill=CREAM)

    half_win = int((win_ms / 1000.0) * 0.5 * SR)
    center = int(t_now * SR)
    i0, i1 = max(0, center - half_win), min(len(mono_audio), center + half_win)
    if i1 - i0 > 16:
        chunk = mono_audio[i0:i1]
        xs = np.linspace(wx0, wx1, len(chunk))
        ys = np.clip(cy - chunk * (wy1 - wy0) * 0.44 * amp_gain, wy0 + 2, wy1 - 2)
        wpts = list(zip(xs.tolist(), ys.tolist()))
        dr.line(wpts, fill=(112, 78, 36), width=6)
        dr.line(wpts, fill=CARAMEL, width=3)


# ------------------------------ Landscape Renderer (16:9) ------------------------------
class LandscapeRenderer:
    WIDTH, HEIGHT = 1280, 720
    BOX_PLOT = (152, 124, 1198, 412)
    BOX_WAVE = (152, 556, 1198, 672)
    WIN_LEN = 7.0

    def __init__(self):
        self.font_title = load_font(25, bold=True)
        self.font_eng = load_font(19, bold=True)
        self.font_sub = load_font(14)
        self.font_small = load_font(14)
        self.font_tiny = load_font(13)
        self.font_axis = load_font(16, bold=True)
        self.font_note = load_font(13, bold=True)

        self.s_title = fa("ملودی قهوه به زبان ریاضی")
        self.s_sub = fa("آکوردها: A - Amaj7 - Dmaj7 - D7")
        self.s_lbl1 = fa("نمودار تابع ملودی: فرکانس بر حسب زمان")
        self.s_lbl2 = fa("شکل موج صدای خروجی در لحظه")

        self._prebuild_equations()
        self.base = self._make_base()

    def _prebuild_equations(self):
        self.eq_header_fourier = render_mathtext(
            r"y(t) = \sum_{k=1}^{N} A_k\, e^{-\alpha_k t}\,\sin(2\pi k f t)", 13, (238, 205, 158), dpi=100)
        self.eq_panel_yfx = render_mathtext(r"y = f(x)", 14, (255, 205, 135), dpi=100)
        self.eq_wave_model = render_mathtext(r"y(x) = A\,e^{-\alpha t}\,\sin(2\pi f x)", 12, (232, 190, 135), dpi=100)
        self.eq_note_formula = render_mathtext(r"f(n) = 440 \cdot 2^{(n-69)/12}", 12, (230, 190, 135), dpi=100)
        self.seg_eq1 = []
        self.seg_eq2 = []
        for (ts, te, m, freq, name) in SEGMENTS:
            self.seg_eq1.append((
                render_mathtext(rf"y = f(x) = {freq:.2f}\ \mathrm{{Hz}}", 17, (255, 210, 140), dpi=100),
                render_mathtext(rf"{ts:.2f} \le x < {te:.2f}", 13, (212, 180, 145), dpi=100),
            ))
            self.seg_eq2.append(render_mathtext(rf"y(x) = A\,\sin(2\pi \cdot {freq:.2f}\, x)", 16, (245, 230, 211), dpi=100))

    def _make_base(self):
        img = gradient_image(self.WIDTH, self.HEIGHT)
        dr = ImageDraw.Draw(img)
        dr.rounded_rectangle((40, 92, 1240, 448), radius=16, fill=PANEL_BG, outline=(68, 47, 34), width=2)
        dr.rounded_rectangle((40, 526, 1240, 688), radius=16, fill=PANEL_BG, outline=(68, 47, 34), width=2)

        dr.text((50, 14), "Coffee — beabadoobee", font=self.font_eng, fill=(236, 190, 128))
        dr.text((50, 42), "A major   |   118 BPM", font=self.font_sub, fill=DIM_CREAM)
        dr.text((50, 65), "Melody as y = f(x)  +  Fourier guitar synth", font=self.font_tiny, fill=(150, 124, 100))

        dr.text((1228 - dr.textlength(self.s_title, font=self.font_title), 15), self.s_title, font=self.font_title, fill=CREAM)
        dr.text((1228 - dr.textlength(self.s_sub, font=self.font_small), 50), self.s_sub, font=self.font_small, fill=DIM_CREAM)

        dr.text((1225 - dr.textlength(self.s_lbl1, font=self.font_small), 98), self.s_lbl1, font=self.font_small, fill=(226, 182, 130))
        dr.text((150, 99), "y-axis: pitch frequency (Hz)", font=self.font_tiny, fill=DIM_CREAM)
        dr.text((446, 99), "pitch formula:", font=self.font_tiny, fill=DIM_CREAM)

        dr.text((1225 - dr.textlength(self.s_lbl2, font=self.font_small), 531), self.s_lbl2, font=self.font_small, fill=(226, 182, 130))

        dr.rounded_rectangle((48, 456, 636, 520), radius=12, fill=(40, 27, 20), outline=(92, 62, 38), width=1)
        dr.rounded_rectangle((650, 456, 1232, 520), radius=12, fill=(40, 27, 20), outline=(92, 62, 38), width=1)
        return img

    def render_frame(self, idx, mono_audio):
        t_now = idx / FPS
        img = self.base.copy()
        dr = ImageDraw.Draw(img)

        img.paste(self.eq_header_fourier, (int(600 - self.eq_header_fourier.width / 2), 24), self.eq_header_fourier)
        img.paste(self.eq_panel_yfx, (56, 95), self.eq_panel_yfx)
        img.paste(self.eq_wave_model, (200, 531), self.eq_wave_model)
        img.paste(self.eq_note_formula, (540, 94), self.eq_note_formula)

        active_i = -1
        for i, (ts, te, m, f, name) in enumerate(SEGMENTS):
            if ts <= t_now < te:
                active_i = i
                break
        disp_i = active_i
        if disp_i < 0:
            for i, (ts, te, m, f, name) in enumerate(SEGMENTS):
                if ts <= t_now:
                    disp_i = i

        win_start, win_end = draw_melody_plot(
            dr, self.BOX_PLOT, t_now, self.WIN_LEN, 400.0, 820.0,
            self.font_tiny, self.font_note, self.font_axis)
        dr.text((self.BOX_PLOT[0] + 6, self.BOX_PLOT[3] - 24), "t (s)", font=self.font_small, fill=DIM_CREAM)

        eq1, eq_int = self.seg_eq1[disp_i] if disp_i >= 0 else (
            render_mathtext(r"y = f(x)", 17, (255, 210, 140), dpi=100),
            render_mathtext(r"x \in [0, T]", 13, (212, 180, 145), dpi=100))
        eq2 = self.seg_eq2[disp_i] if disp_i >= 0 else render_mathtext(r"y(x) = A\,\sin(2\pi f x)", 16, CREAM, dpi=100)
        img.paste(eq1, (66, 462), eq1)
        img.paste(eq_int, (66, 493), eq_int)
        img.paste(eq2, (668, 473), eq2)

        if disp_i >= 0:
            _, _, cm, cf, cname = SEGMENTS[disp_i]
            info_txt = f"note: {cname}  |  n = {cm}"
            badge = f"f = {cf:.2f} Hz"
        else:
            info_txt = "note: --  |  n = --"
            badge = "f = 0 Hz"
        dr.text((620 - dr.textlength(info_txt, font=self.font_small), 480), info_txt, font=self.font_small, fill=(230, 188, 130))
        dr.text((1218 - dr.textlength(badge, font=self.font_small), 479), badge, font=self.font_small, fill=(255, 198, 118))

        draw_waveform(dr, mono_audio, t_now, self.BOX_WAVE, self.font_small)

        prog = min(1.0, t_now / TOTAL_TIME)
        dr.rectangle((0, self.HEIGHT - 7, self.WIDTH, self.HEIGHT), fill=(46, 31, 22))
        dr.rectangle((0, self.HEIGHT - 7, int(self.WIDTH * prog), self.HEIGHT), fill=CARAMEL)
        dr.text((48, 693), f"t = {t_now:.2f} s   |   x-window: [{win_start:.1f}, {win_end:.1f}] s", font=self.font_small, fill=(210, 175, 135))
        return img

    def verify_layout(self):
        dr = ImageDraw.Draw(Image.new("RGB", (self.WIDTH, self.HEIGHT)))
        issues = []

        def rt(x, y, s, f):
            return (x, y, x + dr.textlength(s, font=f), y + f.size * 1.2)

        def ri(x, y, im):
            return (x, y, x + im.width, y + im.height)

        boxes = [
            ("eng_title", rt(50, 14, "Coffee — beabadoobee", self.font_eng)),
            ("eng_sub", rt(50, 42, "A major | 118 BPM", self.font_sub)),
            ("eng_sub2", rt(50, 65, "Melody as y = f(x) + Fourier guitar synth", self.font_tiny)),
            ("fa_title", rt(1228 - dr.textlength(self.s_title, font=self.font_title), 15, self.s_title, self.font_title)),
            ("fa_sub", rt(1228 - dr.textlength(self.s_sub, font=self.font_small), 50, self.s_sub, self.font_small)),
            ("fourier", ri(int(600 - self.eq_header_fourier.width / 2), 24, self.eq_header_fourier)),
            ("yfx", ri(56, 95, self.eq_panel_yfx)),
            ("lbl1", rt(1225 - dr.textlength(self.s_lbl1, font=self.font_small), 98, self.s_lbl1, self.font_small)),
            ("ylbl", rt(150, 99, "y-axis: pitch frequency (Hz)", self.font_tiny)),
            ("pf_lbl", rt(446, 99, "pitch formula:", self.font_tiny)),
            ("pf_eq", ri(540, 94, self.eq_note_formula)),
            ("wave_eq", ri(200, 531, self.eq_wave_model)),
            ("lbl2", rt(1225 - dr.textlength(self.s_lbl2, font=self.font_small), 531, self.s_lbl2, self.font_small)),
        ]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if rects_overlap(boxes[i][1], boxes[j][1]):
                    issues.append(f"static: {boxes[i][0]} overlaps {boxes[j][0]}")

        for i in range(len(SEGMENTS)):
            eq1, eq_int = self.seg_eq1[i]
            eq2 = self.seg_eq2[i]
            _, _, cm, cf, cname = SEGMENTS[i]
            info = rt(620 - dr.textlength(f"note: {cname}  |  n = {cm}", font=self.font_small), 480, f"note: {cname}  |  n = {cm}", self.font_small)
            badge = f"f = {cf:.2f} Hz"
            badg = rt(1218 - dr.textlength(badge, font=self.font_small), 479, badge, self.font_small)
            g1 = [("eq1", ri(66, 462, eq1)), ("int", ri(66, 493, eq_int)), ("info", info)]
            g2 = [("eq2", ri(668, 473, eq2)), ("badge", badg)]
            for g in (g1, g2):
                for a in range(len(g)):
                    for b in range(a + 1, len(g)):
                        if rects_overlap(g[a][1], g[b][1]):
                            issues.append(f"seg {i}: {g[a][0]} overlaps {g[b][0]}")
        return issues


# ------------------------------ Vertical Renderer (9:16 Reels) ------------------------------
class VerticalRenderer:
    """1080x1920 layout respecting Instagram Reels safe zones:
       - Top UI (~0..200 px) left clear
       - Bottom caption/buttons (~1640..1920 px) left clear
       - Important values kept left of x=925 so the right-side Like/Comment rail never covers them.
    """
    WIDTH, HEIGHT = 1080, 1920
    BOX_PLOT = (195, 552, 990, 988)
    BOX_WAVE = (95, 1414, 995, 1546)
    WIN_LEN = 3.6
    SAFE_RIGHT = 925

    def __init__(self):
        self.font_title = load_font(46, bold=True)
        self.font_eng = load_font(34, bold=True)
        self.font_sub = load_font(26)
        self.font_lbl = load_font(24, bold=True)
        self.font_small = load_font(22)
        self.font_tiny = load_font(19)
        self.font_axis = load_font(24, bold=True)
        self.font_note = load_font(22, bold=True)
        self.font_badge = load_font(56, bold=True)
        self.font_hz = load_font(30, bold=True)

        self.s_title = fa("ملودی قهوه به زبان ریاضی")
        self.s_lbl1 = fa("تابع ملودی: فرکانس بر حسب زمان")
        self.s_lbl_wave_eq = fa("معادلهٔ موج سینوسی صدای نت")
        self.s_hz_lbl = fa("فرکانس بر حسب هرتز (Hz)")
        self.s_lbl2 = fa("شکل موج صدای خروجی")

        self._prebuild_equations()
        self.base = self._make_base()

    def _prebuild_equations(self):
        self.eq_fourier = render_mathtext(
            r"y(t) = \sum_{k=1}^{N} A_k\, e^{-\alpha_k t}\,\sin(2\pi k f t)", 18, (238, 205, 158), dpi=120)
        self.eq_yfx = render_mathtext(r"y = f(x)", 20, (255, 205, 135), dpi=120)
        self.eq_note_formula = render_mathtext(r"f(n) = 440 \cdot 2^{(n-69)/12}", 16, (230, 190, 135), dpi=120)
        self.eq_wave_model = render_mathtext(r"y(x) = A\,e^{-\alpha t}\,\sin(2\pi f x)", 15, (232, 190, 135), dpi=120)
        self.eq_default1 = render_mathtext(r"y = f(x)", 24, (255, 210, 140), dpi=120)
        self.eq_default_int = render_mathtext(r"x \in [0, T]", 19, (212, 180, 145), dpi=120)
        self.eq_default2 = render_mathtext(r"y(x) = A\,\sin(2\pi f x)", 22, CREAM, dpi=120)

        self.seg_eq1, self.seg_int, self.seg_eq2 = [], [], []
        for (ts, te, m, freq, name) in SEGMENTS:
            self.seg_eq1.append(render_mathtext(rf"y = f(x) = {freq:.2f}\ \mathrm{{Hz}}", 24, (255, 210, 140), dpi=120))
            self.seg_int.append(render_mathtext(rf"{ts:.2f} \le x < {te:.2f}", 19, (212, 180, 145), dpi=120))
            self.seg_eq2.append(render_mathtext(rf"y(x) = A\,\sin(2\pi \cdot {freq:.2f}\, x)", 22, (245, 230, 211), dpi=120))

    def _make_base(self):
        img = gradient_image(self.WIDTH, self.HEIGHT, top=(32, 22, 16), bottom=(18, 12, 9))
        dr = ImageDraw.Draw(img)

        # Panels
        dr.rounded_rectangle((36, 412, 1044, 1046), radius=24, fill=PANEL_BG, outline=(68, 47, 34), width=2)
        dr.rounded_rectangle((36, 1064, 1044, 1196), radius=22, fill=(40, 27, 20), outline=(92, 62, 38), width=2)
        dr.rounded_rectangle((36, 1212, 1044, 1344), radius=22, fill=(40, 27, 20), outline=(92, 62, 38), width=2)
        dr.rounded_rectangle((36, 1360, 1044, 1572), radius=22, fill=PANEL_BG, outline=(68, 47, 34), width=2)

        # Header texts (centered)
        def center_text(y, s, font, color):
            w = dr.textlength(s, font=font)
            dr.text(((self.WIDTH - w) / 2, y), s, font=font, fill=color)

        center_text(205, self.s_title, self.font_title, CREAM)
        center_text(270, "Coffee — beabadoobee", self.font_eng, (236, 190, 128))
        center_text(320, "Key: A major   |   118 BPM", self.font_sub, DIM_CREAM)

        # Panel 1 labels
        dr.text((62, 428), "", font=self.font_small)
        dr.text((1016 - dr.textlength(self.s_lbl1, font=self.font_lbl), 425), self.s_lbl1, font=self.font_lbl, fill=(226, 182, 130))
        dr.text((62, 482), "pitch formula:", font=self.font_small, fill=DIM_CREAM)
        r_lbl = "x: time (s)  |  range: A4 – F#5"
        dr.text((1016 - dr.textlength(r_lbl, font=self.font_small), 482), r_lbl, font=self.font_small, fill=DIM_CREAM)

        # Wave panel header Persian label
        dr.text((1016 - dr.textlength(self.s_lbl2, font=self.font_small), 1372), self.s_lbl2, font=self.font_small, fill=(226, 182, 130))
        return img

    def render_frame(self, idx, mono_audio):
        t_now = idx / FPS
        img = self.base.copy()
        dr = ImageDraw.Draw(img)

        # Static math blits
        img.paste(self.eq_fourier, (int((self.WIDTH - self.eq_fourier.width) / 2), 360), self.eq_fourier)
        img.paste(self.eq_yfx, (62, 426), self.eq_yfx)
        img.paste(self.eq_note_formula, (215, 478), self.eq_note_formula)
        img.paste(self.eq_wave_model, (64, 1372), self.eq_wave_model)

        active_i = -1
        for i, (ts, te, m, f, name) in enumerate(SEGMENTS):
            if ts <= t_now < te:
                active_i = i
                break
        disp_i = active_i
        if disp_i < 0:
            for i, (ts, te, m, f, name) in enumerate(SEGMENTS):
                if ts <= t_now:
                    disp_i = i

        # Melody function plot
        draw_melody_plot(
            dr, self.BOX_PLOT, t_now, self.WIN_LEN, 400.0, 830.0,
            self.font_tiny, self.font_note, self.font_axis)
        dr.text((self.BOX_PLOT[0] + 10, self.BOX_PLOT[3] - 32), "t (s)", font=self.font_tiny, fill=DIM_CREAM)

        # Card A: piecewise value + interval + big note badge
        if disp_i >= 0:
            eq1, eq_int, eq2 = self.seg_eq1[disp_i], self.seg_int[disp_i], self.seg_eq2[disp_i]
        else:
            eq1, eq_int, eq2 = self.eq_default1, self.eq_default_int, self.eq_default2
        img.paste(eq1, (70, 1080), eq1)
        img.paste(eq_int, (70, 1138), eq_int)

        if disp_i >= 0:
            _, _, cm, cf, cname = SEGMENTS[disp_i]
            tw_b = dr.textlength(cname, font=self.font_badge)
            dr.text((self.SAFE_RIGHT - tw_b, 1074), cname, font=self.font_badge, fill=BRIGHT)
            midi_s = f"MIDI n = {cm}"
            dr.text((self.SAFE_RIGHT - dr.textlength(midi_s, font=self.font_small), 1148), midi_s, font=self.font_small, fill=DIM_CREAM)
            hz_s = f"f = {cf:.2f} Hz"
        else:
            tw_b = dr.textlength("♪", font=self.font_badge)
            dr.text((self.SAFE_RIGHT - tw_b, 1074), "♪", font=self.font_badge, fill=BRIGHT)
            hz_s = "f = -- Hz"

        # Card B: live sine equation + Hz readout + Persian captions
        img.paste(eq2, (70, 1228), eq2)
        dr.text((70, 1286), self.s_lbl_wave_eq, font=self.font_tiny, fill=DIM_CREAM)
        dr.text((self.SAFE_RIGHT - dr.textlength(hz_s, font=self.font_hz), 1236), hz_s, font=self.font_hz, fill=(255, 198, 118))
        dr.text((self.SAFE_RIGHT - dr.textlength(self.s_hz_lbl, font=self.font_tiny), 1288), self.s_hz_lbl, font=self.font_tiny, fill=DIM_CREAM)

        # Live waveform
        draw_waveform(dr, mono_audio, t_now, self.BOX_WAVE, self.font_tiny, amp_gain=1.6, win_ms=22.0)

        # Progress bar & time (safely above Reels caption area)
        px0, py0, px1, py1 = 40, 1592, 1040, 1606
        dr.rounded_rectangle((px0, py0, px1, py1), radius=7, fill=(52, 35, 25))
        prog = min(1.0, max(0.0, t_now / TOTAL_TIME))
        if prog > 0.002:
            dr.rounded_rectangle((px0, py0, px0 + (px1 - px0) * prog, py1), radius=7, fill=CARAMEL)
        dr.text((42, 1614), f"t = {t_now:.2f} s / {TOTAL_TIME:.1f} s", font=self.font_tiny, fill=DIM_CREAM)
        foot = "Fourier guitar synth  •  Python"
        dr.text((1038 - dr.textlength(foot, font=self.font_tiny), 1614), foot, font=self.font_tiny, fill=(135, 110, 88))
        return img

    def verify_layout(self):
        dr = ImageDraw.Draw(Image.new("RGB", (self.WIDTH, self.HEIGHT)))
        issues = []

        def rt(x, y, s, f):
            bb = dr.textbbox((x, y), s, font=f)
            return (bb[0], bb[1], bb[2], bb[3])

        def ri(x, y, im):
            return (x, y, x + im.width, y + im.height)

        def cx(y, s, f):
            return rt((self.WIDTH - dr.textlength(s, font=f)) / 2, y, s, f)

        static = [
            ("title", cx(205, self.s_title, self.font_title)),
            ("eng", cx(270, "Coffee — beabadoobee", self.font_eng)),
            ("sub", cx(320, "Key: A major   |   118 BPM", self.font_sub)),
            ("fourier", ri(int((self.WIDTH - self.eq_fourier.width) / 2), 360, self.eq_fourier)),
            ("yfx", ri(62, 426, self.eq_yfx)),
            ("lbl1", rt(1016 - dr.textlength(self.s_lbl1, font=self.font_lbl), 425, self.s_lbl1, self.font_lbl)),
            ("pf_lbl", rt(62, 482, "pitch formula:", self.font_small)),
            ("pf_eq", ri(215, 478, self.eq_note_formula)),
            ("r_lbl", rt(1016 - dr.textlength("x: time (s) | range: A4 – F#5", font=self.font_small), 482, "x: time (s) | range: A4 – F#5", self.font_small)),
            ("wave_eq", ri(64, 1372, self.eq_wave_model)),
            ("lbl2", rt(1016 - dr.textlength(self.s_lbl2, font=self.font_small), 1372, self.s_lbl2, self.font_small)),
            ("wave_caption", rt(70, 1286, self.s_lbl_wave_eq, self.font_tiny)),
            ("hz_caption", rt(self.SAFE_RIGHT - dr.textlength(self.s_hz_lbl, font=self.font_tiny), 1288, self.s_hz_lbl, self.font_tiny)),
            ("footer_l", rt(42, 1614, f"t = 00.00 s / {TOTAL_TIME:.1f} s", self.font_tiny)),
            ("footer_r", rt(1038 - dr.textlength("Fourier guitar synth  •  Python", font=self.font_tiny), 1614, "Fourier guitar synth  •  Python", self.font_tiny)),
        ]
        for i in range(len(static)):
            for j in range(i + 1, len(static)):
                if rects_overlap(static[i][1], static[j][1]):
                    issues.append(f"static: {static[i][0]} overlaps {static[j][0]}: {static[i][1]} vs {static[j][1]}")
        for name, b in static:
            if b[0] < 30 or b[2] > 1050 or b[1] < 195 or b[3] > 1645:
                issues.append(f"outside safe canvas region: {name} -> {tuple(round(v) for v in b)}")

        # Dynamic cards (incl. right-rail safe bound on badges)
        for i in range(len(SEGMENTS)):
            _, _, cm, cf, cname = SEGMENTS[i]
            eq1, eq_int, eq2 = self.seg_eq1[i], self.seg_int[i], self.seg_eq2[i]
            midi_s, hz_s = f"MIDI n = {cm}", f"f = {cf:.2f} Hz"
            ga = [("eq1", ri(70, 1080, eq1)), ("int", ri(70, 1138, eq_int)),
                  ("note", rt(self.SAFE_RIGHT - dr.textlength(cname, font=self.font_badge), 1074, cname, self.font_badge)),
                  ("midi", rt(self.SAFE_RIGHT - dr.textlength(midi_s, font=self.font_small), 1148, midi_s, self.font_small))]
            gb = [("eq2", ri(70, 1228, eq2)), ("hz", rt(self.SAFE_RIGHT - dr.textlength(hz_s, font=self.font_hz), 1236, hz_s, self.font_hz)),
                  ("wc", rt(70, 1286, self.s_lbl_wave_eq, self.font_tiny)),
                  ("hc", rt(self.SAFE_RIGHT - dr.textlength(self.s_hz_lbl, font=self.font_tiny), 1288, self.s_hz_lbl, self.font_tiny))]
            for g, card in [(ga, (36, 1064, 1044, 1196)), (gb, (36, 1212, 1044, 1344))]:
                for name, b in g:
                    if b[0] < card[0] or b[2] > card[2] or b[1] < card[1] or b[3] > card[3]:
                        issues.append(f"seg {i} {name} outside card: {tuple(round(v) for v in b)}")
                    if name in ("note", "midi", "hz") and b[2] > self.SAFE_RIGHT + 1:
                        issues.append(f"seg {i} {name} exceeds Reels right-rail safe line")
                for a in range(len(g)):
                    for b in range(a + 1, len(g)):
                        if rects_overlap(g[a][1], g[b][1]):
                            issues.append(f"seg {i}: {g[a][0]} overlaps {g[b][0]}")
        return issues


# ------------------------------ Encoding Pipeline ------------------------------
def encode_video(renderer, mono_audio, wav_path, out_mp4):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    enc_out = subprocess.run([ffmpeg_exe, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    vcodec = "libx264" if "libx264" in enc_out else "mpeg4"
    acodec = "aac" if " aac " in (" " + enc_out + " ") else None

    w, h = renderer.WIDTH, renderer.HEIGHT
    cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
        "-i", wav_path,
        "-c:v", vcodec,
    ]
    if vcodec == "libx264":
        cmd += ["-preset", "medium", "-crf", "20"]
    else:
        cmd += ["-q:v", "3"]
    cmd += ["-pix_fmt", "yuv420p"]
    if acodec:
        cmd += ["-c:a", acodec, "-b:a", "192k"]
    cmd += ["-t", f"{N_FRAMES / FPS:.4f}", "-movflags", "+faststart", out_mp4]

    print(f"Encoding {os.path.basename(out_mp4)} ({w}x{h}, {N_FRAMES} frames)...", flush=True)
    tr = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for idx in range(N_FRAMES):
            fr = renderer.render_frame(idx, mono_audio)
            proc.stdin.write(fr.tobytes())
            if idx % 120 == 0 or idx == N_FRAMES - 1:
                print(f"  frame {idx + 1}/{N_FRAMES} ({time.time() - tr:.1f}s)", flush=True)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {rc}:\n{err}")
    print(f"Done -> {out_mp4} ({time.time() - tr:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Render Coffee melody as mathematical curves with synthesized guitar audio.")
    parser.add_argument("--orientation", choices=["landscape", "vertical", "both"], default="both")
    parser.add_argument("--preview", action="store_true", help="Only save preview PNG frames and run layout self-checks.")
    args = parser.parse_args()

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="coffee_math_") as tmp:
        wav_path = os.path.join(tmp, "coffee_audio.wav")
        print("Synthesizing fingerpicked guitar audio (Fourier series + FFT reverb)...", flush=True)
        mono = synthesize_audio(wav_path)
        print(f"Audio ready ({time.time() - t0:.1f}s)", flush=True)

        targets = []
        if args.orientation in ("landscape", "both"):
            targets.append(("landscape", LandscapeRenderer(), "coffee_math_landscape.mp4", "preview_landscape.png", [45, 330, 760]))
        if args.orientation in ("vertical", "both"):
            targets.append(("vertical", VerticalRenderer(), "coffee_math_reels.mp4", "preview_vertical.png", [60, 1030]))

        for kind, renderer, mp4_name, png_name, sample_ids in targets:
            issues = renderer.verify_layout()
            print(f"[{kind}] layout self-check issues: {len(issues)}", flush=True)
            for msg in issues[:10]:
                print("   !", msg, flush=True)

            # Always save preview images so the user / README can inspect frames quickly
            rep_frame = renderer.render_frame(sample_ids[len(sample_ids) // 2], mono)
            rep_frame.save(os.path.join(HERE, png_name))
            print(f"Saved preview -> {png_name}", flush=True)

            if not args.preview:
                encode_video(renderer, mono, wav_path, os.path.join(HERE, mp4_name))

    print(f"All done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
