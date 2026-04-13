#!/usr/bin/env python3
"""
Generate the mujina badger head logo SVG set (full/mark/icon)
from the extracted head source image.
See README.txt for variant descriptions and usage guidance.
"""

import numpy as np
from PIL import Image, ImageFilter
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
SRC = SCRIPT_DIR / "source" / "mujina-head-source.png"
OUT = SCRIPT_DIR / "output"
OUT.mkdir(exist_ok=True)


def load_and_analyze(src):
    """Load image, compute luminance, detect eye slit."""
    img = Image.open(src)
    px = np.array(img)
    r, g, b, a = (px[:, :, i].astype(float) for i in range(4))

    rf, gf, bf = r / 255, g / 255, b / 255
    cmax = np.maximum(rf, np.maximum(gf, bf))
    delta = cmax - np.minimum(rf, np.minimum(gf, bf))
    sat = np.where(cmax > 0, delta / cmax, 0)
    hue = np.zeros_like(rf)
    mr = (cmax == rf) & (delta > 0)
    hue[mr] = 60 * (((gf[mr] - bf[mr]) / delta[mr]) % 6)

    # Eye slit detection
    is_eye_raw = ((hue < 15) | (hue > 345)) & (sat > 0.5) & (cmax > 0.35) & (a > 50)
    eye_ys, eye_xs = np.where(is_eye_raw)
    eye_cy = int(np.median(eye_ys))
    is_eye = is_eye_raw & (np.abs(np.arange(px.shape[0])[:, None] - eye_cy) < 10)

    # Luminance
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    visible = a > 50
    lum_min, lum_max = lum[visible].min(), lum[visible].max()
    lum_norm = np.clip((lum - lum_min) / (lum_max - lum_min), 0, 1)

    # Eye slit bounding box and pixels
    ey, ex = np.where(is_eye)
    eye_bbox = (ex.min(), ey.min(), ex.max() + 1, ey.max() + 1)
    eye_center = (int(np.mean(ex)), int(np.mean(ey)))

    return img, px, a, lum_norm, is_eye, eye_bbox, eye_center, visible


def apply_neck_darken(gray, h_pixels, strength=0.7, start_frac=0.55):
    neck_start = int(h_pixels * start_frac)
    for y in range(neck_start, h_pixels):
        t = (y - neck_start) / (h_pixels - neck_start)
        gray[y] *= (1.0 - strength * t)
    return gray


def hard_alpha(a):
    a_out = a.copy().astype(np.uint8)
    a_out[a_out < 50] = 0
    a_out[a_out >= 50] = 255
    return a_out


def trim_and_save(result, path):
    bbox_a = np.array(result.split()[3])
    rows = np.any(bbox_a > 0, axis=1)
    cols = np.any(bbox_a > 0, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    result = result.crop((int(cmin), int(rmin), int(cmax) + 1, int(rmax) + 1))
    result.save(path)
    return result


def upscale_sharp(img, factor=3):
    big = img.resize((img.width * factor, img.height * factor), Image.LANCZOS)
    px = np.array(big)
    a = px[:, :, 3]
    a[a < 180] = 0
    a[a > 0] = 255
    px[a == 0] = [0, 0, 0, 0]
    return Image.fromarray(px)


def trace_svg(png_path, svg_path, mode="spline", speckle=16, gradient=10,
              precision=6, corner=60, splice=45):
    import subprocess
    args = [
        "vtracer", "-i", str(png_path), "-o", str(svg_path),
        "--colormode", "color", "--hierarchical", "stacked",
        "-m", mode, "-f", str(speckle), "-g", str(gradient),
        "-p", str(precision), "--path_precision", "1",
        "-c", str(corner),
    ]
    if mode == "spline":
        args += ["-s", str(splice), "-l", "3.5"]
    subprocess.run(args, check=True)


def make_full(img, px, a, lum_norm, is_eye, visible):
    """Detailed grayscale with natural red eye."""
    h = px.shape[0]
    gray = np.power(lum_norm, 0.7) * 220 + 35
    gray = apply_neck_darken(gray, h)
    gray = np.clip(gray, 0, 255).astype(np.uint8)

    out = np.zeros_like(px)
    out[:, :, 0] = gray
    out[:, :, 1] = gray
    out[:, :, 2] = gray

    # Restore original eye pixels with contrast boost
    eye_r = px[is_eye, 0].astype(float)
    eye_g = px[is_eye, 1].astype(float)
    eye_b = px[is_eye, 2].astype(float)
    eye_lum = 0.299 * eye_r + 0.587 * eye_g + 0.114 * eye_b
    el_min, el_max = eye_lum.min(), eye_lum.max()
    if el_max > el_min:
        ec = (eye_lum - el_min) / (el_max - el_min)
        scale = 0.4 + 0.6 * ec
        out[is_eye, 0] = np.clip(eye_r * scale, 0, 255).astype(np.uint8)
        out[is_eye, 1] = np.clip(eye_g * scale, 0, 255).astype(np.uint8)
        out[is_eye, 2] = np.clip(eye_b * scale, 0, 255).astype(np.uint8)
    else:
        out[is_eye, 0] = px[is_eye, 0]
        out[is_eye, 1] = px[is_eye, 1]
        out[is_eye, 2] = px[is_eye, 2]

    out[:, :, 3] = hard_alpha(a)
    return Image.fromarray(out)


def make_mark(img, px, a, lum_norm, is_eye, visible):
    """5-tone posterized with natural red eye."""
    h = px.shape[0]
    gray = np.power(lum_norm, 0.7) * 220 + 35
    gray = apply_neck_darken(gray, h)

    levels = [40, 90, 140, 190, 235]
    thresholds = [0, 70, 110, 155, 205, 256]
    posterized = np.zeros_like(gray)
    for i in range(len(levels)):
        mask = (gray >= thresholds[i]) & (gray < thresholds[i + 1]) & (a > 50)
        posterized[mask] = levels[i]

    out = np.zeros_like(px)
    out[:, :, 0] = posterized.astype(np.uint8)
    out[:, :, 1] = posterized.astype(np.uint8)
    out[:, :, 2] = posterized.astype(np.uint8)

    # Eye: 2 red tones preserving slit shape
    eye_lum = 0.299 * px[is_eye, 0].astype(float) + \
              0.587 * px[is_eye, 1].astype(float) + \
              0.114 * px[is_eye, 2].astype(float)
    eye_med = np.median(eye_lum)
    ey, ex = np.where(is_eye)
    for i in range(len(ey)):
        lv = 0.299 * px[ey[i], ex[i], 0] + 0.587 * px[ey[i], ex[i], 1] + \
             0.114 * px[ey[i], ex[i], 2]
        if lv < eye_med:
            out[ey[i], ex[i]] = [130, 18, 12, 255]
        else:
            out[ey[i], ex[i]] = [200, 40, 25, 255]

    out[:, :, 3] = hard_alpha(a)
    return Image.fromarray(out)


def make_icon(img, px, a, lum_norm, is_eye, eye_bbox, eye_center, visible):
    """3-tone with enlarged eye slit for small sizes."""
    h, w = px.shape[:2]
    gray = np.power(lum_norm, 0.7) * 220 + 35
    gray = apply_neck_darken(gray, h, strength=0.8)

    levels = [45, 130, 220]
    thresholds = [0, 0.33, 0.63, 1.01]
    posterized = np.zeros_like(lum_norm)
    for i in range(len(levels)):
        mask = (lum_norm >= thresholds[i]) & (lum_norm < thresholds[i + 1]) & (a > 50)
        posterized[mask] = levels[i]
    # Re-apply neck darken to posterized
    posterized = apply_neck_darken(posterized.astype(float), h, strength=0.8)
    posterized = np.clip(posterized, 0, 255).astype(np.uint8)

    out = np.zeros_like(px)
    out[:, :, 0] = posterized
    out[:, :, 1] = posterized
    out[:, :, 2] = posterized

    # Extract the eye slit region from the ORIGINAL image, scale it up,
    # and composite it back — preserving the slit shape and shading.
    ex1, ey1, ex2, ey2 = eye_bbox
    ecx, ecy = eye_center
    pad = 2
    eye_crop = Image.fromarray(px[ey1 - pad:ey2 + pad, ex1 - pad:ex2 + pad])
    ew, eh = eye_crop.size

    # Scale up 2.5x
    scale = 2.5
    new_w, new_h = int(ew * scale), int(eh * scale)
    eye_big = eye_crop.resize((new_w, new_h), Image.LANCZOS)

    # Paste centered on original eye position
    paste_x = ecx - new_w // 2
    paste_y = ecy - new_h // 2

    result = Image.fromarray(out)
    # Composite using the eye's own alpha
    eye_big_arr = np.array(eye_big)
    for dy in range(new_h):
        for dx in range(new_w):
            y, x = paste_y + dy, paste_x + dx
            if 0 <= y < h and 0 <= x < w and eye_big_arr[dy, dx, 3] > 50:
                # Only paste the red pixels, not the surrounding dark
                er, eg, eb = eye_big_arr[dy, dx, :3]
                # Is this pixel reddish?
                mx = max(er, eg, eb)
                if mx > 0:
                    s = (mx - min(er, eg, eb)) / mx
                else:
                    s = 0
                if s > 0.3 and er > eg and er > eb:
                    result.putpixel((x, y), (int(er), int(eg), int(eb), 255))

    out = np.array(result)
    out[:, :, 3] = hard_alpha(a)
    return Image.fromarray(out)


def main():
    img, px, a, lum_norm, is_eye, eye_bbox, eye_center, visible = \
        load_and_analyze(SRC)

    variants = {
        "full": make_full(img, px, a, lum_norm, is_eye, visible),
        "mark": make_mark(img, px, a, lum_norm, is_eye, visible),
        "icon": make_icon(img, px, a, lum_norm, is_eye, eye_bbox,
                          eye_center, visible),
    }

    trace_settings = {
        "full": dict(mode="spline", speckle=16, gradient=8, precision=8),
        "mark": dict(mode="spline", speckle=16, gradient=10, precision=6),
        "icon": dict(mode="polygon", speckle=16, gradient=10, precision=6,
                     corner=30),
    }

    for name, result in variants.items():
        # Save trimmed PNG
        png_path = OUT / f"mujina-head-{name}.png"
        trimmed = trim_and_save(result, png_path)

        # Upscale for tracing
        up_path = Path(f"/tmp/mujina-{name}-3x.png")
        up = upscale_sharp(trimmed, factor=3)
        up.save(up_path)

        # Trace to SVG
        svg_path = OUT / f"mujina-head-{name}.svg"
        trace_svg(up_path, svg_path, **trace_settings[name])

        size = svg_path.stat().st_size
        print(f"  {name}: {trimmed.size} -> {svg_path.name} ({size // 1024} KB)")

    # Generate preview renders at multiple sizes on black background
    import subprocess
    preview_dir = OUT / "previews"
    preview_dir.mkdir(exist_ok=True)
    preview_sizes = [400, 200, 100, 50, 32]
    for name in ["full", "mark", "icon"]:
        svg_path = OUT / f"mujina-head-{name}.svg"
        for sz in preview_sizes:
            out_path = preview_dir / f"{name}-{sz}.png"
            subprocess.run([
                "magick", "-background", "black", "-density", "288",
                str(svg_path), "-resize", f"{sz}x{sz}", str(out_path),
            ], check=True)
    print(f"  previews: {len(preview_sizes)} sizes x 3 variants")

    print(f"\nLogo set saved to {OUT}/")


if __name__ == "__main__":
    main()
