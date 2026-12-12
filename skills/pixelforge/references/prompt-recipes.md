# PixelForge Golden Formula — Prompt Recipes by Asset Type

Use these battle-tested prompts with your image generator (Antigravity's `image-generator` subagent or `generate_image`) BEFORE running `pixelforge convert` or `pixelforge slice`.

> **Golden Rule**: **NEVER** ask the image model to draw visible graph-paper or Aseprite gridlines. Visible gridlines push generative models into crude bead/cross-stitch patterns and destroy authentic pixel-art shading. Always ask for **authentic chunky retro pixel art with NO drawn gridlines** on a **100% flat chroma-key background**.

---

## 1. Outlined Game Sprite (`--preset sprite`)
Best for: RPG characters, pets, buildings, furniture, props, monsters.

> A single isolated retro 16-bit pixel art game sprite of **[SUBJECT]**, viewed in **[3/4 top-down Stardew Valley / side-scrolling GBA]** perspective (straight-on, well-balanced, centered). Chunky low-resolution 16-bit pixel art designed on a crisp ~**[32x32 / 48x48 / 64x64]** pixel grid with clearly visible square pixel blocks, charming flat retro pixel shading, limited clean palette (~16–24 colors), razor-sharp hard edges, ZERO anti-aliasing, ZERO blur, and STRICTLY NO drawn gridlines. A bold, unbroken, continuous 1-pixel dark outline (`#2b1d17`) wraps completely around the entire silhouette including the base. Centered with generous empty breathing room on a **100% flat solid neon magenta (`#FF00FF`)** background. Strictly NO ground tiles, NO grass, NO cast shadow, NO gradients, NO text.

- **Chroma Tip**: If your subject itself contains vivid neon pink/magenta, swap the background to **100% flat solid neon green (`#00FF00`)**!

---

## 2. Lineless Modern Indie / Neon / Pastel (`--preset lineless`)
Best for: Celeste / Hyper Light Drifter sci-fi sprites, glowing spells, clouds, cute pastel icons.

> A single isolated modern **lineless** indie pixel art sprite of **[SUBJECT]** (NO dark outer contour outline!). Clean chunky ~**[32x32 / 48x48]** pixel grid, crisp square pixel blocks, vibrant flat pixel shading, zero anti-aliasing, zero blur, NO drawn gridlines. Centered with generous breathing room on a **100% flat solid neon green (`#00FF00`)** (or `#FF00FF` if the sprite contains bright green) background. Strictly NO cast shadow, NO gradient, NO text.

---

## 3. Tiny Inventory / UI Icon (`--preset icon --fit 16x16` or `24x24`)
Best for: Potions, swords, gems, badges, HUD hearts, toolbar buttons.

> A single isolated ultra-chunky retro RPG inventory icon of **[ITEM]**, designed on an ultra-low-resolution ~**[16x16 / 24x24]** pixel art grid with very large clearly visible square pixel blocks, bold continuous 1-pixel dark outline (`#1c1412`), 8–12 crisp colors, iconic readable silhouette, zero blur, NO drawn gridlines. Centered with wide empty margin on a **100% flat solid neon magenta (`#FF00FF`)** background. NO drop shadow, NO text.

---

## 4. Seamless Ground / Wall Tile (`--preset tile --fit 32x32 --tile-preview out_3x3.png`)
Best for: Grass, stone paths, water, dungeon bricks, wood floors.

> A **full-bleed edge-to-edge seamless repeating** top-down 16-bit RPG **[TEXTURE, e.g. sunlit meadow grass with tiny flowers]** tile filling 100% of the 1:1 square image with NO border, NO margin, and NO frame. Crisp chunky ~**[16x16 / 32x32]** pixel grid, clearly visible square pixel blocks, balanced repeating pattern across all four edges so it tiles seamlessly, 10–16 clean colors, zero blur, NO drawn gridlines, NO text.

---

## 5. Full-Bleed Scene / Landscape / Retro Game Boy (`--preset scene --fit 96x64`)
Best for: Title screens, parallax skies, coastal landscapes, retro Game Boy / PICO-8 art.

> A full-bleed retro 16-bit pixel art scene of **[LANDSCAPE / SCENE]** filling 100% of the **[3:2 / 16:9]** canvas edge-to-edge (NO border, NO frame, NO text, NO gridlines). Crisp chunky ~**[96x64 / 128x72]** pixel art aesthetic, strong readable light-to-dark tonal contrast, clearly visible square pixel blocks.

- Pair with `--palette gameboy --dither bayer4` for instant authentic 4-color DMG Game Boy art, or `--palette pico8 --dither bayer4` for fantasy-console vibes!

---

## 6. Multi-Frame Animated Sprite Sheet (`pixelforge slice --cols 4 --rows 1 --frame-size 32x32 --anchor bottom-center`)
Best for: Walk cycles, idle breathing, attack animations, tileset strips.

> A clean **4-frame horizontal RPG sprite sheet** (16:9 wide aspect ratio): EXACTLY **4 evenly spaced, identical-scale** pixel art sprites of **[CHARACTER]** facing **[RIGHT/DOWN]** arranged in ONE clean horizontal row with wide empty magenta space between each frame. From left to right: Frame 1 left foot forward, Frame 2 passing pose, Frame 3 right foot forward, Frame 4 passing pose. Keep character height, colors, and foot baseline consistent across all 4 frames. Bold 1-pixel dark outline, chunky ~32x32 per sprite, zero blur, NO gridlines, NO divider boxes, NO numbers, NO ground line, NO shadow — **100% flat solid neon magenta (`#FF00FF`)** everywhere around the 4 sprites.
