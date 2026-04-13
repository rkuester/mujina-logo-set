#!/usr/bin/env python3
"""
Extract the badger's head from mujina-badger.png.

Uses HSV color segmentation to separate gray fur from red armor,
with a diagonal crop line and neck fade-out.
See README.txt for the full pipeline description.
"""

import numpy as np
from PIL import Image, ImageFilter

SCRIPT_DIR = __import__("pathlib").Path(__file__).parent
SRC = str(SCRIPT_DIR / "source" / "mujina-badger.png")
OUT = str(SCRIPT_DIR / "source" / "mujina-head-source.png")

img = Image.open(SRC).convert("RGBA")

# Work with the region we know contains the head + upper armor
# Generous crop so we have room to mask
crop_box = (300, 10, 980, 580)
region = img.crop(crop_box)
pixels = np.array(region)

r, g, b, a = pixels[:,:,0], pixels[:,:,1], pixels[:,:,2], pixels[:,:,3]

# Convert to float HSV manually for the mask logic
# We want to identify "red armor" pixels to exclude
rf, gf, bf = r.astype(float)/255, g.astype(float)/255, b.astype(float)/255
cmax = np.maximum(rf, np.maximum(gf, bf))
cmin = np.minimum(rf, np.minimum(gf, bf))
delta = cmax - cmin

# Hue calculation
hue = np.zeros_like(rf)
mask_r = (cmax == rf) & (delta > 0)
mask_g = (cmax == gf) & (delta > 0)
mask_b = (cmax == bf) & (delta > 0)
hue[mask_r] = 60 * (((gf[mask_r] - bf[mask_r]) / delta[mask_r]) % 6)
hue[mask_g] = 60 * (((bf[mask_g] - rf[mask_g]) / delta[mask_g]) + 2)
hue[mask_b] = 60 * (((rf[mask_b] - gf[mask_b]) / delta[mask_b]) + 4)

sat = np.where(cmax > 0, delta / cmax, 0)
val = cmax

# Red armor: hue near 0 or near 360 (wraps), with decent saturation
# Red hue: 0-25 or 340-360, saturation > 0.25, value > 0.15
is_red = ((hue < 30) | (hue > 330)) & (sat > 0.20) & (val > 0.15)

# Orange/amber (the glowing eye on the armor): hue 15-45
is_orange = (hue > 15) & (hue < 50) & (sat > 0.4) & (val > 0.3)

# The armor is red; combine red + orange regions
is_armor = is_red | is_orange

# Gray fur (the head): low saturation, or very dark
is_fur = (sat < 0.20) | (val < 0.12)

# Protect the badger's red eye — small bright red area on the face,
# surrounded by dark fur.
from scipy.ndimage import uniform_filter
fur_density = uniform_filter(is_fur.astype(float), size=25)
# If a red pixel has >40% fur neighbors, it's the eye, not armor
is_eye = is_red & (fur_density > 0.35)
is_armor = is_armor & ~is_eye

# Build a "keep" mask: 1.0 = fully visible, 0.0 = fully transparent
h_pixels, w_pixels = pixels.shape[:2]
keep = np.ones((h_pixels, w_pixels), dtype=float)

# --- Step 1: Remove ALL armor-colored pixels ---
armor_remove = is_armor & ~is_eye & (a > 0)
keep[armor_remove] = 0.0

# --- Step 2: Remove non-fur below the chin line ---
# The chin/jawline is at roughly 70% down the crop. Below that,
# remove EVERYTHING except very dark pixels (which form the neck shadow).
chin_line = int(h_pixels * 0.62)
neck_end = int(h_pixels * 0.78)
for y in range(chin_line, h_pixels):
    fade = 1.0 - (y - chin_line) / (neck_end - chin_line)
    fade = max(fade, 0.0)
    for x in range(w_pixels):
        if y >= neck_end:
            keep[y, x] = 0.0
        elif not is_fur[y, x]:
            # Non-fur below chin: remove
            keep[y, x] = 0.0
        else:
            # Fur below chin: fade out gradually
            keep[y, x] = min(keep[y, x], fade)

# --- Step 3: Remove armor on the left (shoulder/backpack) ---
# The helmet brim extends to the left, so only cut the far-left area
# which is clearly shoulder armor. Use a diagonal: cut more aggressively
# at the bottom-left (armor) than top-left (helmet brim).
for y in range(h_pixels):
    # How far left to cut depends on vertical position:
    # At the top (ears/brim): cut at 24%
    # At the bottom (armor): cut at 52%
    t = y / h_pixels
    cut_start = int(w_pixels * (0.20 + 0.32 * t))  # hard cutoff
    cut_end = int(w_pixels * (0.29 + 0.27 * t))     # fade-in
    for x in range(min(cut_end, w_pixels)):
        if x < cut_start:
            keep[y, x] = 0.0
        else:
            fade = (x - cut_start) / max(cut_end - cut_start, 1)
            keep[y, x] = min(keep[y, x], fade)

# --- Step 4: Remove remaining obvious red/orange armor debris ---
# Only target clearly red pixels, not slightly saturated fur
remaining_red = is_red & ~is_eye & (sat > 0.30) & (a > 0)
keep[remaining_red] = 0.0

# Smooth the mask boundary for natural edges
keep_img = Image.fromarray((keep * 255).astype(np.uint8), mode="L")
keep_img = keep_img.filter(ImageFilter.GaussianBlur(radius=4))

# Multiply with original alpha
orig_alpha = Image.fromarray(a, mode="L")
final_alpha = np.minimum(np.array(keep_img), np.array(orig_alpha))
final_alpha = Image.fromarray(final_alpha.astype(np.uint8), mode="L")

# Compose the result
result = region.copy()
result.putalpha(final_alpha)

# Trim transparent edges
bbox = final_alpha.getbbox()
if bbox:
    result = result.crop(bbox)

result.save(OUT)
print(f"Saved to {OUT} — size {result.size}")
