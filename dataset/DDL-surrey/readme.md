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

- **First session** (`290321-T004`, 1964 clips seen): all Mini 2, bearings 0–359°, range 22–47 m, altitude 30–31 m. The other 35 folders are not reviewed yet (the folder listing is too long to read in one go).
- **Missing for the locator:** the geometry of the 8-channel cube-shaped array (mic positions, channel order). It is not on Zenodo; it has to come from the paper (Safavi et al., MLSP).
- **Git:** audio and zip ignored.
