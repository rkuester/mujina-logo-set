# Mujina Badger Head — Logo Set

Three SVG variants of the mujina badger head, each optimized
for a different display size. All are grayscale with a red
eye on a transparent background.

## Which file to use

| Display size | File                   |
|--------------|------------------------|
| Above 200px  | `mujina-head-full.svg` |
| 80–200px     | `mujina-head-mark.svg` |
| Below 80px   | `mujina-head-icon.svg` |

These are in the `output/` directory.

## Variant details

- **full** — Detailed grayscale with smooth tonal gradation
  and a natural red eye slit with internal shading. Best for
  hero images, splash screens, about pages, and print
  materials. (~450 KB)

- **mark** — Posterized to 5 gray tones with a 2-tone red
  eye. Bolder and more graphic. Best for app icons, nav
  bars, sidebar logos, and social media avatars. (~320 KB)

- **icon** — Simplified to 3 gray tones with an enlarged eye
  slit that stays visible at very small sizes. Best for
  favicons, tab bar icons, status bar, and notification
  badges. (~50 KB)

## Size comparison

| Size  | full                   | mark             | icon                          |
|-------|------------------------|------------------|-------------------------------|
| 400px | Rich detail, beautiful | Bold, graphic    | Eye dominates (too large here)|
| 200px | Still great            | Sweet spot       | Readable                      |
| 100px | Getting soft           | Still clear      | Good                          |
|  50px | Muddy, eye gone        | Eye barely there | Eye visible                   |
|  32px | Blob                   | Blob             | Red dot + shape               |

Pre-rendered previews at each size are in `output/previews/`.

## How these were generated

All variants are derived from the original full-body badger
artwork (`source/mujina-badger.png`) through a two-step
pipeline:

1. `extract-head.py` uses color segmentation to separate
   the gray fur head from the red armor, producing
   `source/mujina-head-source.png`.

2. `make-logo-set.py` converts the extracted head to
   grayscale, detects and preserves the red eye, and
   traces each variant to SVG using vtracer.

To regenerate, install Python 3 with Pillow/NumPy/SciPy
and vtracer (`cargo install vtracer`), then from this
directory:

```
python3 extract-head.py
python3 make-logo-set.py
```

## Files

```
mujina-logo-set/
├── README.md                     This file
├── extract-head.py               Step 1: head extraction
├── make-logo-set.py              Step 2: logo generation
├── source/
│   ├── mujina-badger.png         Original artwork
│   └── mujina-head-source.png    Extracted head
└── output/
    ├── mujina-head-full.svg      Detailed variant
    ├── mujina-head-full.png      (intermediate raster)
    ├── mujina-head-mark.svg      Posterized variant
    ├── mujina-head-mark.png      (intermediate raster)
    ├── mujina-head-icon.svg      Simplified variant
    ├── mujina-head-icon.png      (intermediate raster)
    └── previews/
        └── {full,mark,icon}-{400,200,100,50,32}.png
```
