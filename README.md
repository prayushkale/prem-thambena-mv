# प्रेम थांबेना (Prem Thambena) — 3D Code-Rendered Music Video

Complete source code for the 1080p Blender Cycles 3D music video for the original Marathi 80s idol-pop song **प्रेम थांबेना (_Prem Thambena_ — "Love Won't Stop")**.

Every shot, camera move, choreography pose, rangoli grain, cymatic loudspeaker ring, firework burst, cloth/braid chain, face expression, and lip-sync cue in the 3:30 film (5,048 frames at 1920×1080, 24 fps) is defined in code and verified by an automated test suite.

> **Watch the 1080p music video on YouTube**: [youtu.be/WLnKMhfwOBI](https://youtu.be/WLnKMhfwOBI)
>
> **Earlier prototype**: An earlier Three.js browser-rendered draft of the same song is on YouTube at [youtu.be/mD-BAN8OtVs](https://youtu.be/mD-BAN8OtVs). This repository contains the full 1080p Blender Cycles rebuild (**"Tiny dolls, big house"**).

---

## The Story — "Tiny dolls, big house"

Two 15 cm glass-cabinet dolls — **Aboli** (shy, salmon-orange saree, bun) and **Mogra** (cheeky, ivory saree, long plait) — live inside a Pune showcase during Diwali. Whenever the man of the house looks away, they slip out through the glass door to dance across his spinning vinyl record, a window mirror, an open vintage radio loudspeaker, an *akash kandil* star lantern over the lit lane, and the half-finished rangoli on his doorstep.

- **Frames `0`–`3715` (0:00–2:34.8)**: The dolls move on a crisp **12 poses/sec** stop-motion cadence with painted, still faces and freeze whenever the man looks their way.
- **Frames `3716`–`5047` (2:34.8–3:30.3)**: When Aboli's painted smile turns real, the animation switches to smooth **24 poses/sec** with full viseme lip-sync, swinging off the star lantern and whirling in a *fugdi* around a spinning *chakri* firework — until morning reveals the finished **"प्रेम थांबेना"** rangoli, tiny coloured footprints leading back to the showcase, and a final wink.

---

## Architecture Overview

| Component | Where | What it does |
|---|---|---|
| **Film plan & clock** | `film/film.json`, `film/song.py`, `film/words.json`, `film/shots.py` | 123 shots across 7 stages (`cabinet`, `deck`, `record`, `label`, `mirror`, `speaker`, `doorstep`, `lantern`) synced to a 24 fps beat/bar clock (`BAR = 2.0219 s`, `5,048` frames) and 68 English timing cues (`words.json`, no lyrics). |
| **12 Choreographies** | `film/dance/*.py` | Hand-authored key poses, paths, gaze targets, blinks, and moods (`cabinet`, `push`, `chorus1_b`, `needle`, `mirror`, `palm`, `speaker`, `doorstep`, `flower`, `lantern`, `fugdi`, `morning`, plus `chorus1` base signs). Analytical IK (`pose.py`), doll-scale hop physics & puppet holds (`clean.py`), optional NVIDIA Kimodo in-betweening (`fill.py`), and retargeting (`wear.py`, `grip.py`, `swing.py`, `hang.py`). |
| **43 Parametric 3D Props & Sets** | `film/sculta/*.sculta`, `film/build.sh` | Every physical prop and room piece (showcase, turntable, vintage radio, doorstep, rangoli bowls, *diya*, *samai*, *akash kandil*, fireworks, *chakri*, street lane, jewellery, hair, saree *pallu*) is generated from parametric Sculta source files. Blender builds zero meshes (`test_stage.WithoutBlender` enforces this). |
| **Procedural Rangoli & Cymatics** | `film/rangoli.py`, `film/cymatics.py`, `film/drum.py`, `film/grains.c`, `film/grains.py`, `film/powder.py`, `film/clouds.py`, `film/sparks.py` | Pure-NumPy 2048×2048 doorstep rangoli (including Devanagari **"प्रेम थांबेना"** written without fonts or images), Bessel-function Chladni/cymatic powder rings on the beating speaker cloth, compiled C (`grains.c`) grain physics kicked by the dolls' feet, and seeded dust clouds & firework bursts. |
| **Face Likeness & Lip-Sync** | `film/face/*.py`, `film/lips.py`, `film/look.py` | Pulls rigged character meshes back to their reference drawings via landmark-guided deformation (`marks_aboli.json`, `marks_mogra.json`), builds 15 blend-shape expressions, drives eye gaze/blinks, and maps 80 timed viseme cues (`A`–`H`, `X`) after frame `3716`. |
| **Camera, Staging & Lighting** | `film/stage.py`, `film/room.py`, `film/woman.py`, `film/him.py`, `film/camera.py`, `film/aim.py` | Deterministic Cycles staging (`same frame number = same image`), aim-based framing (`aim.py`), record-riding & pair-riding cameras, and the giant homeowner across 15 shots (`him.py`). |
| **Thermal Guard & Resumable 1080p Pipeline** | `film/cool.py`, `film/gpu.sh`, `film/finish.py`, `film/join.py`, `film/reel.sh` | Single-GPU `flock` lock (`gpu.sh`) + thermal watchdog (`cool.py`) that `SIGSTOP`/`SIGCONT`s renders at 87 °C CPU / 76 °C GPU. `finish.py` renders resumable CRF 14 batches in RAM, validates every PNG & segment, enforces a 40 GB disk reserve, and muxes the original audio without re-encoding. |
| **Unit & Integration Tests** | `film/tests/test_*.py` | 43 test modules (436 tests) covering clock math, choreography invariants, IK, retargeting, hair/cloth swing, rangoli, cymatics, grain C extension, lip-sync, camera rides, thermal guard, and Blender staging. |

---

## Repository Layout

```text
prem-thambena-mv/
├── README.md
├── LICENSE                 # MIT
├── requirements.txt        # Pure-Python dependencies for tests & tools
└── film/
    ├── film.json           # 123-shot film specification
    ├── song.py             # Bar/beat-to-frame clock (24 fps, 5,048 frames)
    ├── words.json          # 68 English timing cues [seconds, beat] (no lyrics)
    ├── stage.py            # Headless Blender Cycles shot renderer
    ├── room.py             # Scene assembly, materials, and lighting
    ├── woman.py / him.py   # Character animation, jewellery, cloth, giant cameo
    ├── camera.py / aim.py  # Aim-based framing & riding cameras
    ├── rangoli.py          # Procedural 2048x2048 doorstep rangoli (NumPy)
    ├── cymatics.py         # Bessel-wave speaker powder simulation (NumPy)
    ├── grains.c / grains.py# Fast C grain-kicking solver + ctypes wrapper
    ├── clouds.py / sparks.py / powder.py / drum.py / tails.py
    ├── lips.py / look.py / wear.py / swing.py / hang.py / grip.py / body.py
    ├── cool.py / gpu.sh    # Thermal watchdog and GPU job lock
    ├── finish.py / join.py / reel.sh / build.sh / textures.py
    ├── label.html          # SVG vinyl record label generator
    ├── dance/              # 12 dance modules + pose IK, clean, fill, make, keysheet
    ├── face/               # Face likeness, expressions, tuck, marks_{aboli,mogra}.json
    ├── sculta/             # 43 parametric .sculta prop & environment files
    └── tests/              # 43 unittest modules + made_up.py + all.sh
```

---

## Running the Pure-Python Unit Tests

This repository is **code-only** — binary assets (character `.glb` meshes, generated motion `.npz`, textures, rendered frames, and the copyrighted song audio) are intentionally excluded.

All pure-Python and synthetic-geometry unit tests run directly with Python 3.11+ and `numpy`, `scipy`, and `Pillow` (plus a C compiler like `gcc` for `test_grains.py`, and `ffmpeg` for `test_join.py` / `test_finish.py`). Tests that require Blender, built Sculta `.glb` props, Tripo character rigs, or the song audio skip themselves automatically via `@unittest.skipUnless`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cd film/tests
../../.venv/bin/python -m unittest discover -s . -p 'test_*.py'
```

To run the parallel thermally-guarded test runner (useful when Blender and local assets are present):

```bash
PYTHON="$(pwd)/.venv/bin/python" sh film/tests/all.sh
```

---

## External Tools & Assets Needed to Re-Render

To reproduce the full 1080p render from scratch, supply the following external tools and local assets (ignored by `.gitignore` under `media/` and `mv/`):

1. **Blender 4.x+** (Cycles with GPU support, invoked headless as `blender -b --factory-startup`).
2. **FFmpeg & FFprobe** (video/audio assembly and validation).
3. **C compiler (`gcc`/`cc`)** (auto-compiles `film/grains.c` on first use in `film/grains.py`).
4. **Sculta** (parametric 3D CAD tool) — builds all 43 `.sculta` props into `media/models/*.glb`:
   ```bash
   SCULTA_BIN=/path/to/sculta sh film/build.sh
   ```
5. **Poly Haven 2K PBR textures (CC0)** — downloaded automatically into `${TEXTURES_DIR:-~/.cache/prem-thambena/textures}`:
   ```bash
   python3 film/textures.py
   ```
6. **Character rigs (`media/models/{aboli,mogra,him}.glb`)** — rigged Mixamo-compatible humanoid `.glb` meshes (generated via Tripo 3D in the original production, refined with `film/face/build.sh`).
7. **NVIDIA Kimodo (`Kimodo-SOMA-RP-v1.2`)** *(optional, for regenerating dense motion `.npz` in-betweens)* — point `KIMODO_DIR` at a local Kimodo checkout before running `python3 film/dance/make.py <dance>`.
8. **Audio track (`mv/song.mp3`)** — original song audio (3:30.36, 44.1 kHz stereo), omitted from this repository.

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `PYTHON` | `python3` | Python interpreter used by `film/face/build.sh` and `film/tests/all.sh` |
| `SCULTA_BIN` | `sculta` | Path to the `sculta` binary used by `film/build.sh` |
| `KIMODO_DIR` | `~/.cache/prem-thambena/tools/kimodo` | Local NVIDIA Kimodo checkout (for `dance/fill.py`, `dance/figure.py`, `dance/pose.py`) |
| `TEXTURES_DIR` | `~/.cache/prem-thambena/textures` | Poly Haven 2K PBR texture cache |
| `GPU_LOCK_DIR` | `~/.cache/prem-thambena` | Directory for `gpu.lock` used by `film/gpu.sh` |
| `TRIPO_TEST_GLB` | *(unset)* | Optional path to a rigged Tripo `.glb` to enable real-rig integration tests |

---

## Credits & Third-Party Notices

- **Code in this repository**: MIT License (see [LICENSE](LICENSE)).
- **SOMASkeleton30 neutral rest coordinates** (fallback array in `film/dance/pose.py`): derived from [NVIDIA Kimodo](https://github.com/nv-tlabs/kimodo), licensed under the Apache License 2.0.
- **PBR textures** fetched by `film/textures.py`: [Poly Haven](https://polyhaven.com/) (CC0).
- **Song & vocals**: original Marathi lyrics, music/vocals generated with Mureka AI (v9.5) — audio not included.
