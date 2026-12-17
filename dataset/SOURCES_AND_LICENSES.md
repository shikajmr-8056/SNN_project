# Dataset Sources, Licenses, and Attribution

Every dataset used in this project is listed below with its verified source URL, license, provenance structure, and scope limitations.

---

## 1. Original Project Recordings (`dataset/raw/`)

| File | Category | Duration | License / Provenance | Source Group |
|---|---|---|---|---|
| `alarms/alarm_clip.wav` | `alarms` | 10.00 s | Local project recording (excerpt cut from `sample.mp3`) | `alarm_sample_group` |
| `alarms/sample.mp3` | `alarms` | 551.40 s | Local project recording | `alarm_sample_group` |
| `sirens/audiopapkin-medical-ambulance-siren-290716.mp3` | `sirens` | 15.25 s | Freesound (`audiopapkin`, sound ID `290716`) | `unknown` (hashed individually) |
| `machinery/freesound_community-industrial-machine-cycle-73890.mp3` | `machinery` | 57.91 s | Freesound (`freesound_community`, sound ID `73890`) | `unknown` (hashed individually) |
| `impacts/floraphonic-metal-hit-10-193281.mp3` *(archived/excluded from active training)* | `impacts` | 1.18 s | Freesound (`floraphonic`, sound ID `193281`) | `unknown` (hashed individually) |

**Note:** These 5 files represent **1 independent source per category** (`319` prepared clips in `dataset/manifests/manifest.csv`). They remain preserved untouched.

---

## 2. ESC-50: Dataset for Environmental Sound Classification

- **Official source:** <https://github.com/karolpiczak/ESC-50> (`https://dx.doi.org/10.7910/DVN/YDEPUT`)
- **Download URL:** `https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip`
- **License:** Creative Commons Attribution-NonCommercial 3.0 (**CC BY-NC 3.0**); ESC-10 subset under **CC BY 3.0**. Individual Freesound clip attributions and creator licenses (CC0 / CC-BY) are preserved in `dataset/external/esc50/ESC-50-master/LICENSE`.
- **Registration / credentials required:** None.
- **Provenance & splitting:** `meta/esc50.csv` provides `src_file` (the original Freesound recording ID) and `take` (`A`, `B`, ...). Clips are grouped by `esc50_{src_file}` so multiple takes from the same recording never leak across train/validation/test splits.
- **Class mapping used:**
  - `clock_alarm` -> `alarm` *(limitation: domestic clock/warning alarms rather than certified fire/smoke alarms)*
  - `siren` -> `siren`
  - `engine`, `chainsaw`, `washing_machine`, `vacuum_cleaner` -> `machinery` *(generic environmental machinery; condition is `unknown` and is NOT relabelled as normal/faulty)*
  - `rain`, `wind`, `chirping_birds`, `keyboard_typing`, `footsteps`, `clock_tick`, `pouring_water`, `water_drops`, `coughing`, `breathing`, `snoring` -> `background`
  - *(Previously used `glass_breaking` & `door_wood_knock` -> `impact` were retired from active training and archived in `dataset/archive/excluded_impact_and_5class_archive/`.)*

---

## 3. DCASE 2020 Challenge Task 2 Development Dataset (MIMII Subset)

- **Official source:** <https://zenodo.org/records/3678171> (DOI: `10.5281/zenodo.3678171`)
- **Download files used (CPU/storage-friendly machine subset):**
  - `dev_data_fan.zip` (`1,354.8 MB`, MD5: `649bdfc06263ae7a838963f43b6641e6`)
  - `dev_data_pump.zip` (`1,031.3 MB`, MD5: `90e7091ef722b7238a7f1009365779cd`)
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**), created jointly by NTT Corporation and Hitachi, Ltd.
- **Registration / credentials required:** None.
- **Provenance & splitting:** Organized by machine type (`fan`, `pump`) and machine ID (`id_00`, `id_02`, `id_04`, `id_06`) with explicit `normal` and `anomaly` recordings:
  - `train`: `train/` normal clips across machine IDs (no anomaly labels seen during training)
  - `val`: `test/` normal + anomaly clips from `id_00` and `id_02` (threshold selection)
  - `test`: `test/` normal + anomaly clips from unseen `id_04` and `id_06` (final evaluation)
- **Subset limitation:** Uses up to `40` files per `(machine_id, condition)` bucket (`5 x 2s` windows = `10s` per recording -> `3,600` clips total across `fan` and `pump`) to stay practical on 8 GB RAM CPU hardware. Valid only for `fan` and `pump` acoustics.

---

## 4. FSD50K Curated Subset (`Alarm`, `Siren`, Everyday `Background`)

- **Official source:** <https://zenodo.org/records/4060432> (DOI: `10.5281/zenodo.4060432`), mirrored at `https://huggingface.co/datasets/Fhrozen/FSD50k`
- **Paper:** Fonseca et al. (2020), *FSD50K: an Open Dataset of Human-Labeled Sound Events*
- **License:** **CC-BY 4.0** for the dataset curation; individual clips carry Freesound **CC0 1.0**, **CC-BY 3.0/4.0**, or **CC-BY-NC** licenses (filtered via `dev_clips_info_FSD50K.json` and `eval_clips_info_FSD50K.json`, excluding `Sampling+`).
- **Registration / credentials required:** None.
- **Provenance & quality filtering:** Only clips with verified `PP` (*Present & Predominant*, rating `1.0` in `pp_pnp_ratings_FSD50K.json`) for `Alarm` (excluding `Siren` and `Music`) or `Siren` are included in Mode 1 `alarm`/`siren`, and clips are grouped strictly by Freesound `uploader` (`fsd50k_up_<uploader>`) so multiple uploads from the same creator never cross splits.

---

## 5. UrbanSound8K Curated Subset (`siren`, Everyday Urban `Background`)

- **Official source:** <https://zenodo.org/records/1203745> (DOI: `10.5281/zenodo.1203745`), mirrored at `https://huggingface.co/datasets/MahiA/UrbanSound8K` / `danavery/urbansound8K`
- **Citation:** Salamon, J., Jacoby, C., & Bello, J. P. (2014). *UrbanSound8K*, Zenodo.
- **License:** **CC-BY-NC 4.0** (non-commercial research/educational use).
- **Registration / credentials required:** None.
- **Provenance & splitting:** Preserves `fsID` (Freesound recording ID) and `fold1..fold10`; clips sharing `us8k_fs_<fsID>` are strictly kept within the same split.

---

## 6. SESA: Sound Events for Surveillance Applications (`casual` Background Only)

- **Official source:** <https://zenodo.org/records/3519845> (`SESA.zip`, `26.25 MB`, Tito Spadini)
- **License:** **CC-BY 4.0**
- **Registration / credentials required:** None.
- **Provenance & scoping:** Only `casual` (`not a threat`) recordings (`140` train + `29` test) are mapped to Mode 1 `background`. `SESA`'s `siren` class is intentionally excluded because `SESA.txt` notes it mixes alarms and sirens under one label.
