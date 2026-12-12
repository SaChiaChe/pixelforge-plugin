# Customizing PixelForge Default Settings

PixelForge ships with sensible, general defaults (`preset: "sprite"`, `palette: "auto"`, `max_colors: 24`, `despill: true`, `dither: "none"`), while letting any user or game project override defaults cleanly without repeating CLI flags.

## Generate a Starter Config File

```bash
# Workspace-level config (affects this project only)
python "<SKILL_DIR>/scripts/run.py" init-config -o pixelforge.json

# Or pre-configure for a PICO-8 game project
python "<SKILL_DIR>/scripts/run.py" init-config -o pixelforge.json --preset sprite --palette pico8
```

## Config Precedence (Lowest -> Highest)

1. Built-in general defaults
2. User global config: `~/.config/pixelforge/config.json` or `~/.pixelforge.json`
3. Environment variable: `PIXELFORGE_CONFIG=/path/to/config.json`
4. Workspace project config: `./.pixelforge.json` or `./pixelforge.json`
5. Explicit `--config <file>` CLI argument
6. Explicit CLI flags (`--preset`, `--palette`, `--fit`, `--colors`, `--dither`, etc.)

Verify which config files are active anytime with:

```bash
python "<SKILL_DIR>/scripts/run.py" doctor
```

## Example Project `pixelforge.json` (32x32 Cozy RPG)

```json
{
  "preset": "sprite",
  "palette": "endesga32",
  "max_colors": null,
  "fit": "32x32",
  "anchor": "bottom-center",
  "dither": null,
  "despill": null,
  "scale_preview": 8,
  "export_critic_sheet": false
}
```
