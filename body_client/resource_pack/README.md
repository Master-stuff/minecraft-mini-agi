# Bot-Only Visual Parity Configuration (MC 1.21.11)

To eliminate the 1.16.5 -> 1.21.11 visual domain shift for `STEVE-1` / `ROCKET-1` **without** downgrading your multiplayer server:

1. Copy `mc_agi_parity/` into the headless Colab client's `resourcepacks/` folder.
2. Enable both built-in `programmer_art` and `file/mc_agi_parity` inside `options_headless_1_21_11.txt`:
   `resourcePacks:["vanilla","programmer_art","file/mc_agi_parity"]`
3. Copy `options_headless_1_21_11.txt` to the headless client's `options.txt` to lock:
   - `fov:70.0` (matches VPT/MineStudio training prior)
   - `guiScale:2`
   - `bobView:false`, `fovEffectScale:0.0`, `screenEffectScale:0.0`
   - `maxFps:30`, `renderDistance:5`, `simulationDistance:5`, `graphicsMode:0`
   - `soundCategory_master:0.0` (mutes game SFX CPU mixing while SVC still captures player voice PCM via API!)
