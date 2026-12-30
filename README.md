# ☕ Melody of *Coffee* (beabadoobee) — As a Mathematical Function

> ملودی آهنگ **Coffee از beabadoobee** به زبان ریاضی روی محورهای `x` و `y` — همراه با صدای گیتار سنتزشده از **سری فوریه**! 🎸📐

A Python-generated music visualization that draws the melody of **"Coffee" by beabadoobee** as a piecewise function `y = f(x)` on x–y axes, plots the instantaneous sound wave `y(x)` live, and synthesizes the entire fingerpicked guitar soundtrack mathematically from scratch (no audio samples used).

---

## 🎬 Videos / ویدئوها

| Format | File | Resolution | Best for |
|---|---|---|---|
| **Landscape (16:9)** | [`coffee_math_landscape.mp4`](coffee_math_landscape.mp4) | 1280×720, 30 fps, H.264 + AAC | YouTube, desktop, slides |
| **Vertical Reels (9:16)** | [`coffee_math_reels.mp4`](coffee_math_reels.mp4) | 1080×1920, 30 fps, H.264 + AAC | **Instagram Reels**, TikTok, Shorts |

The vertical version keeps all important text and equations inside **Instagram Reels safe zones** (clear of top/bottom UI and the right-side Like/Comment rail).

### Previews

| Landscape (16:9) | Vertical (9:16) |
|---|---|
| ![Landscape preview](preview_landscape.png) | ![Vertical preview](preview_vertical.png) |

*(Tip: click either `.mp4` link above on GitHub to watch it with sound directly in the browser.)*

---

## 📐 The Math / ریاضیات پشت پروژه

### 1. Melody as a piecewise function `y = f(x)`
- **x-axis:** time `t` in seconds (`x = t`).
- **y-axis:** pitch frequency in Hz (`y = f(t)`).
- During each note interval, the melody is a constant-frequency step:
  $$f(x) = f_n \quad \text{for } x \in [t_k,\, t_{k+1})$$
  so `f(x)` is a **piecewise-constant step function** whose jumps are the note changes, and the glowing dot traces `(t, f(t))` in sync with the audio.

### 2. Equal temperament (pitch → frequency)
Every MIDI note number `n` maps to frequency via:
$$f(n) = 440 \cdot 2^{(n - 69)/12}\ \text{Hz}$$
For example: `A4` (`n = 69`) → `440 Hz`, `C#5` (`n = 73`) → `554.37 Hz`, `F#5` (`n = 78`) → `739.99 Hz`.

### 3. Guitar string sound as a Fourier series
Instead of loading audio files, each guitar pluck is synthesized as a sum of decaying harmonics with string-stiffness inharmonicity:
$$y(t) = \sum_{k=1}^{N} A_k\, e^{-\alpha_k t}\, \sin\!\bigl(2\pi k f \sqrt{1 + B k^2}\, t + \phi_k\bigr)$$
- Higher harmonics decay faster (`α_k` increases with `k`), producing a warm plucked attack and mellow sustain.
- Stereo fingerpicked bass/arpeggio accompaniment (`A – Amaj7 – Dmaj7 – D7` at **118 BPM** in **A major**) is layered underneath the melody, then processed with **FFT convolution reverb**.

### 4. Live waveform `y(x)`
The bottom plot displays a window of the actual synthesized audio waveform oscillating on its own x–y axes, alongside the sinusoidal model `y(x) = A sin(2π f x)` of the currently sounding note.

---

## 🚀 Run It Yourself / اجرای کد

### Requirements
- Python 3.10+
- Packages in [`requirements.txt`](requirements.txt) — **no system ffmpeg or LaTeX installation needed!**
  (`imageio-ffmpeg` bundles an ffmpeg binary, and math is rendered with matplotlib's built-in `mathtext`.)

```bash
pip install -r requirements.txt
```

### Generate videos
```bash
# Render both landscape and vertical MP4s with sound
python make_video.py

# Render only the 9:16 Instagram Reels version
python make_video.py --orientation vertical

# Render only the 16:9 landscape version
python make_video.py --orientation landscape

# Fast preview mode (saves preview PNGs + runs layout overlap self-checks)
python make_video.py --preview
```

Each run takes roughly **1–2 minutes** on a typical laptop.

---

## 📁 Repository Structure

| File | Description |
|---|---|
| `coffee_math_landscape.mp4` | Finished 16:9 video with sound |
| `coffee_math_reels.mp4` | Finished 9:16 vertical video for Reels, with sound |
| `make_video.py` | Complete self-contained Python source (synthesis + animation + MP4 encoding) |
| `preview_landscape.png` | Preview frame of the landscape version |
| `preview_vertical.png` | Preview frame of the vertical version |
| `requirements.txt` | Python dependencies |
| `README.md` | This documentation |

---

## 📝 Notes
- Unofficial fan-made educational/math visualization. Melody and chord progression belong to their respective rights holders (**beabadoobee — "Coffee"**).
- Persian text is shaped with `arabic-reshaper` and `python-bidi` and rendered with Tahoma (automatic fallbacks included for other platforms).
