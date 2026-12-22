# DDL (Drone Detection and Localisation), University of Surrey

- **Record:** https://zenodo.org/record/6459183 (CC BY 4.0). Archive `MLSP_2022_Real_Data.zip` (12.6 GB) is extracted to `real_data/`.
- **Format:** 36 folders (one per recording session, e.g. `290321-T004`) of very short clips. Each clip is 0.1 s (9600 samples), **8 channels, 96 kHz, 32-bit PCM**. Clips in a session can be joined by their sequence ID into longer segments.
- **Labels are in the file name** (checked on the first session), e.g. `20210329141240MINI0030240312886R290321-T004-005236.wav`:

| Field | Example | Meaning |
|---|---|---|
| 14 digits | 20210329141240 | time stamp YYYYMMDDhhmmss (Zenodo says 13, the files have 14) |
| 4 letters | MINI | drone: MINI (DJI Mini 2), PRO4 (Phantom 4 Pro), XXXX (no drone) |
| 3 digits | 003 | bearing to the drone, deg |
| 3 digits | 024 | range, m |
| 3 digits | 031 | altitude above ground, m |
| 4 digits | 2886 | ambient temperature, 0.1 K (288.6 K) |
| 1 letter | R | R real / S synthetic |
| 6 + T### + 6 | 290321-T004-005236 | flight session, recording session, sequence |

- **Range is horizontal** (a clip with range 6 m and altitude 30 m exists), so elevation = atan(altitude / range).
- **All sessions** (indexed by `python/util_ddl_index.py` → `derived/`; 62,092 clips, 11 names unparsed): 

| Sessions | Drone | Range (m) | Altitude | Pattern |
|---|---|---|---|---|
| 290321-T004…T008 | Mini 2 | 1–149 | 0–32 m | circles at 22–149 m, take-off in T005 |
| 310321-T003…T015 | Phantom 4 Pro | 6–249 | 29–31 m | circles at 23–102 m; radial runs out to 212 and 249 m (T012–T014) |
| 310321-T016…T035 | Mini 2 | 0–150 | 0–34 m | circles at 22–88 m; radial runs to 148–150 m (T025, T026); take-off / landing (T033–T035) |

  Temperature 285.6–288.6 K. Sessions are continuous (one run each, 28–485 s), except T004/T005 (two runs).
- **Derived data** (`derived/`, only `ddl_sessions.json` is in git): `ddl_index.csv` (one row per clip), `ddl_blocks.npz` (1 s spectra averaged over the 8 mics, 16 kHz), optional `joined/` (16 kHz, 8 channels).
- **Used for:** the generator check at long range and low elevation (`python/ana_gen_vs_ddl.py`, `python/generator.md` §3d).
- **From the paper** (Safavi et al., "DDL: A Dataset for Drone Detection and Localization from Multi-Channel Audio...", IEEE MLSP 2025; local copy `publication/pdf/ozkan_MLSP_2025.pdf`, not in git):
  - Sites: **Mini 2 in Guildford** (suburban: cars, people talking), **Phantom 4 Pro in Port Talbot** (quiet rural). This is why the Mini 2 sinks into the background beyond ~15 m.
  - Flights by autopilot: circles around the array at 30 m altitude; at the longer distances the drone **hovers** at one bearing (orbits were not safe), e.g. the Phantom 4 at 225 and 275 m.
  - Range and bearing from the GPS log (Haversine distance, i.e. horizontal), synchronised with an audio beep.
  - Recorder: Zoom F8n, 96 kHz, 8 channels; mic heads on the four corners of a weatherproof box, in pairs, with windjammers; the box sits on a tripod (from the photo: ~0.3 m box, top at ~1.4 m). No calibration is given.
  - Two sessions of environment noise only (10 min) are described, but the Zenodo `real_data` archive contains no `XXXX` clips.
- **Missing for the locator:** exact mic coordinates and channel order (not in the paper either). Options: ask the authors, or estimate the 8 positions from the data itself (time differences between channels against the known bearing of every clip).
- **Git:** audio and zip ignored.
