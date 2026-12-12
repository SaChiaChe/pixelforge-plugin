# PixelForge Palettes & Lospec Guide

Inspect all built-in palettes and presets from the CLI anytime:

```bash
python "<SKILL_DIR>/scripts/run.py" palettes
```

## Built-in Palettes (`--palette <name>`)

| Name | Colors | Character & Best Use |
| :--- | :---: | :--- |
| `auto` *(default)* | `2–256` (`--colors`) | Adaptive accent-preserving CIELAB palette learned from the image itself (protects small bright highlights like eyes, gold glints, flowers!) |
| `gameboy` | `4` | Iconic DMG Game Boy green with automatic luminance ramp mapping (`--dither bayer4` recommended!) |
| `pico8` | `16` | Official PICO-8 fantasy console palette — punchy, playful, iconic |
| `cyberpunk` | `16` | Deep indigo/violet shadows with electric cyan, hot pink, and amber neon glows |
| `pastel` | `20` | Soft kawaii pastel tones for cozy UI icons, plushies, and stickers |
| `nes` | `24` | Authentic curated 8-bit NES / Famicom hardware palette |
| `endesga32` | `32` | Versatile indie pixel-art standard (Endesga 32) that handles almost any subject cleanly |
| `stardew` | `48` | Warm 16-bit village / farming RPG palette (terracotta, timber, stone, grass, sakura, water) |

## Using Custom Lospec (`.hex`) or Aseprite / GIMP (`.gpl`) Palettes

Download any palette from [Lospec](https://lospec.com/palette-list) as `.hex` or `.gpl` and pass it via CLI or `pixelforge.json`:

```bash
python "<SKILL_DIR>/scripts/run.py" convert input.png \
  -o output.png \
  --palette-file ./my_lospec_palette.hex \
  --dither bayer2
```

Supported file formats:
- **`.hex`**: One 6-digit hex color per line (`#` optional, `//` comments ignored).
- **`.gpl`**: Standard GIMP / Aseprite palette file (`R G B [Label]`).
