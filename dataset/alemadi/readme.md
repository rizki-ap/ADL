# Al-Emadi Drone Audio Dataset

Short (1 s) indoor recordings of two small Parrot drones (Bebop and Mambo) plus "unknown" non-drone sounds, made at Qatar University for drone detection and drone-type identification with deep learning.

> ## ⚠ Licence: read before use
>
> This dataset is **not** open source. Its own `LICENSE.md` (in `DroneAudioDataset-master\`) allows use **only for education and non-commercial academic research**, and it **prohibits any military, defence, intelligence, security, weapons, surveillance or targeting use**, including **military or defence drone detection, identification, tracking or threat-detection systems**, whatever the funding source or commercial status. Commercial use needs written permission, and that permission still excludes defence use.
>
> What this means for ADL:
> - Using it in academic research and publications (with citation) is allowed.
> - Do **not** use it to train, test or tune a detector that goes into a security, defence or surveillance product or deployment. If ADL is or may become such a system, keep this dataset out of it and tag any model or result that used it.
> - **DADS** (`dataset\DADS`) includes this dataset as one of its sources. DADS is published under MIT, but that does not cancel the original terms: the Al-Emadi clips inside DADS carry the same restriction.
> - Redistribution is not allowed beyond what the research itself needs: do not commit these audio files to a public Git repository; point others to the official repository instead.
> - The "unknown" clips come from third-party datasets with their own licences (ESC-50, Speech Commands).
>
> This is a summary, not legal advice; the full text in `LICENSE.md` is what applies. For uses outside these terms, contact the copyright holder.

## Origin and links

| What | Link |
|---|---|
| Official repository (download, licence) | https://github.com/saraalemadi/DroneAudioDataset |
| Conference paper (2019) | https://doi.org/10.1109/IWCMC.2019.8766732 |
| Journal paper (2021, open access, describes the data in detail) | https://doi.org/10.3390/s21154953 (full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC8348319) |
| Master's thesis (Qatar University, 2020) | https://core.ac.uk/download/395052372.pdf |
| ESC-50 (source of most "unknown" clips) | https://github.com/karolpiczak/ESC-50 |
| Speech Commands (source of the white-noise clips) | https://arxiv.org/abs/1804.03209 |

- **Author / copyright holder:** Sara Al-Emadi (Qatar University), copyright 2019–2026
- **Co-authors of the papers:** Abdulla Al-Ali, Abdulaziz Al-Ali, Amr Mohamed

### How to cite (required by the licence)

> S. Al-Emadi, A. Al-Ali, A. Al-Ali and A. Mohamed, "Audio Based Drone Detection and Identification using Deep Learning," *2019 15th International Wireless Communications and Mobile Computing Conference (IWCMC)*, Tangier, Morocco, 2019, pp. 459–464. doi:10.1109/IWCMC.2019.8766732

Also acknowledge ESC-50 (K. J. Piczak) and Speech Commands (P. Warden) if you use the "unknown" clips. For the extended work with GAN-generated drone audio, cite:

> S. Al-Emadi, A. Al-Ali and A. Al-Ali, "Audio-Based Drone Detection and Identification Using Deep Learning Techniques with Dataset Enhancement through Generative Adversarial Networks," *Sensors*, 21(15), 4953, 2021.

## How it was recorded

From the 2021 Sensors paper:

- **Drones:** Parrot **Bebop** and Parrot **Mambo** (the folder is spelled `membo_1`).
- **Where:** a quiet indoor room, drones flying and hovering at 1–20 m from the recorder and 1–4 m height.
- **Microphone:** the built-in microphone of a smartphone. The original files were m4a (compressed, 44.1 kHz, 64 kbps), about 11 minutes per drone.
- **Processing:** converted to WAV, resampled to 16 kHz mono, then cut into **1-second clips**.
- **Augmentation:** about half of the drone clips (`mixed_…`) have real background noise added at a signal-to-noise ratio between −32 and −3 dB.
- **"Unknown":** other sounds (from ESC-50), white noise (from Speech Commands) and a silence clip made by the authors, to balance the classes.

The papers also describe extra drones taken from YouTube videos (3DR Solo, DJI Phantom 4, AR Drone), pitch-shifted copies and GAN-generated clips. **Those are not in this repository**; it holds only the two-drone set.

## Files in this folder

```
dataset\alemadi\
    readme.md                          this file
    DroneAudioDataset-master.zip       download of the GitHub repository, 580 MB   (not in git)
    DroneAudioDataset-master\          extracted                                    (not in git)
        README.md, LICENSE.md          the authors' own description and licence
        Binary_Drone_Audio\            detection: drone vs. not drone
            yes_drone\                 1,332 clips (= bebop_1 + membo_1 below)
            unknown\                   non-drone clips
        Multiclass_Drone_Audio\        identification: which drone
            bebop_1\                   666 clips
            membo_1\                   666 clips
            unknown\                   the same non-drone clips as in Binary_Drone_Audio\unknown
```

The two top folders hold **the same audio arranged two ways**: `yes_drone` is exactly `bebop_1` + `membo_1`, and both `unknown` folders contain the same files. Use one of them, not both, or every clip counts twice.

The number of `unknown` clips could not be counted here (the folder listing stops at 2,000 files); from the zip size it is several thousand. The paper sets the classes to 50 % drone / 50 % not drone for detection.

### Audio format (checked on our copies)

| Property | Value |
|---|---|
| Format | WAV, PCM 16-bit, mono |
| Sample rate | 16,000 Hz (same as DADS) |
| Length | about 1.0 s per clip (a few shorter end-of-recording pieces) |
| Levels | not calibrated; relative to full scale (in the clips we checked: Bebop about −17 to −25 dBFS RMS, Mambo about −32 to −42 dBFS) |

Some `unknown` clips are pure digital silence (all zeros) by design.

### Clip names

| Folder | Pattern | Meaning (inferred from the names and the paper) |
|---|---|---|
| bebop_1 | `B_S2_D1_067-bebop_000_.wav` | original Bebop recording, segment number `067`, 1-s piece `000` … `004` |
| bebop_1 | `mixed_9-bebop_003_.wav` | Bebop clip with background noise added |
| membo_1 | `Membo_0_000-membo_000_.wav` | original Mambo recording piece |
| membo_1 | `mixed_membo_9-membo_003_.wav` | Mambo clip with background noise added |
| membo_1 | `extra_membo_D2_2000.wav` | 56 extra Mambo clips |
| unknown | `1-100032-A-00.wav` | piece of an ESC-50 clip (ESC-50 naming: fold-clipID-take), plus noise and silence clips |

Counts in our copy: bebop_1 = 331 original + 335 mixed; membo_1 = 275 original + 56 extra + 335 mixed.

## Using it in ADL

Look at a clip:

```powershell
python python\plot_wav.py "dataset\alemadi\DroneAudioDataset-master\Multiclass_Drone_Audio\bebop_1\B_S2_D1_067-bebop_000_.wav" --fmax 6000 --play
```

Where it helps (within the licence):

- quick sanity checks of a detector or classifier on very clean drone sound;
- drone-type identification experiments (two classes);
- comparing results with the many papers that use this dataset as a benchmark.

Where it does not help:

- **no localization:** one channel only, no geometry;
- **no realistic range or level:** indoor, close (1–20 m), uncalibrated phone microphone, compressed source files;
- **small and narrow:** two toy-class drones, one room; models trained only on it rarely work outdoors;
- **overlap with DADS:** the same clips are inside DADS, so never train on DADS and test on Al-Emadi (or the reverse): the test would be contaminated.

For outdoor, calibrated, multi-microphone drone data use `dataset\salford`; for volume use `dataset\DADS`.
