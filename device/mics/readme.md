# Microphones

## Default target sensor: miniDSP UMA-8 (`uma8.json`)

ADL's detector and locator are built for the **miniDSP UMA-8** USB microphone array in its **8-channel raw mode**. `uma8.json` describes it; every script reads that file:

| Who | Uses |
|---|---|
| `python/da_det_array.py` | geometry, channel map, sensitivity; GCC-PHAT / SRP-PHAT direction finding |
| `python/da_det_audio.py`, `da_det_detect.py` | a file in the UMA-8 layout (8 raw channels, or its 7 mic channels) → the detector listens to the **centre mic** |
| `python/da_gen_clean_signal.py` (`--mics uma8`, default) | simulates one channel per UMA-8 microphone |
| `python/da_gen_add_noise.py` (`--mic uma8`, default) | adds the capsule self-noise as the noise floor |

The generator reads the device file directly (it never imports detector code), so the separation rule still holds.

### Geometry (array frame: origin at the centre mic, z up out of the microphone side, x towards R0)

| File channel | Mic | x (mm) | y (mm) | z (mm) |
|---|---|---|---|---|
| 1 | C | +0.0 | +0.0 | 0 |
| 2 | R0 | +43.0 | +0.0 | 0 |
| 3 | R1 | +21.5 | +37.2 | 0 |
| 4 | R2 | -21.5 | +37.2 | 0 |
| 5 | R3 | -43.0 | +0.0 | 0 |
| 6 | R4 | -21.5 | -37.2 | 0 |
| 7 | R5 | +21.5 | -37.2 | 0 |
| 8 | — | spare PDM port, not used | | |

**Assumed, to verify on your board:** the 43 mm radius and the channel order. Do both before trusting directions:

1. **Radius:** measure centre-to-outer-mic with calipers; edit `xyz_m` if it differs.
2. **Channel order (tap test):** record 8 channels at 48 kHz and tap gently next to each mic port in turn (C, then R0…R5 counter-clockwise seen from the top). Each tap is loudest, and earliest, on its own channel. Fix `ch` in the file if the order differs.
3. **Sign check:** play a sound from a known bearing 2–3 m away and run `python python\da_det_array.py rec.wav --doa`.

### What the geometry means

| Quantity | Value | Consequence |
|---|---|---|
| Aperture | 86 mm | the largest time difference is 251 µs: 12 samples at 48 kHz, 4 at 16 kHz → estimate delays by interpolation (GCC-PHAT does) |
| Smallest spacing | 43 mm | above ~4.0 kHz the closest pairs alias → direction band 500–3900 Hz by default |
| Blade-pass tones (100–700 Hz) | λ = 0.5–3.4 m ≫ aperture | the low tones give almost no direction; the 1–4 kHz harmonics and broadband carry it |
| Flat (planar) | all mics at z = 0 | azimuth is good everywhere; elevation is good above ~20°, weak near the horizon (5° error in the noise-free test), and up/down cannot be told apart → mount it flat, mics up |
| One array | — | direction only, no range. Range or a position needs ≥ 2 arrays several metres apart, synchronised (separate USB clocks: an impulse at the start and end of each recording) |

`python/test_array.py`: GCC-PHAT within 0.4 µs; SRP-PHAT within 1° in azimuth and in elevation above 20°; a generated drone hovering 40 m away at 30 m height found within 0.2°, and its flyover tracked within 3° (generated, noise-free).

### Capsule (Knowles SPH1668LM4H-1, datasheet)

| Property | Value |
|---|---|
| Type | MEMS, PDM output, bottom port, omnidirectional |
| Sensitivity | −29 dBFS at 94 dB SPL, 1 kHz (±1 dB) → full scale ≈ 123 dB SPL |
| SNR / self-noise | 65.5 dB(A) → 28.5 dB(A) SPL (the generator uses 29 dB SPL flat, 50–8000 Hz) |
| Acoustic overload | 122 dB SPL (10 % THD) |
| Response | nominally flat 100 Hz–10 kHz; low-frequency roll-off not stated |

The sensitivity is the capsule's; the UMA-8 raw path may scale it. `MicArray.to_pascal()` uses the datasheet value: **calibrate with a 94 dB / 1 kHz calibrator** before quoting absolute levels.

### Recording

- **Mode and rate:** 8-channel raw mode (not the 2-channel DSP mode: it beamforms and applies gain control and noise suppression), 48 kHz, 24 bit. The detector resamples to 16 kHz.
- **Wind:** use a foam windscreen. Bare MEMS ports pick up strong wind infrasound (see `python/generator.md`, infrasound layer).
- **Ground truth:** log the drone's flight (DJI log / AirData: GPS, altitude, heading), the array's GPS position and the bearing of its x axis (R0).
- **No-drone background:** a few minutes at each site, for false-alarm rates.

### FPGA

The DE10-Nano front end takes PDM microphones directly. The UMA-8 itself connects over USB, so it is the recording and test-vector sensor. To match it on the FPGA, place 7 PDM capsules (SPH1668LM4H-1, or the IM72D128 below) in the same layout and feed them to `adl_pdm_rx`.

---

## Components for a custom PDM array (FPGA)

for components of hardware implementation

All three microphones are listed at both distributors and cost about US$2–3 each in small quantities. The stock numbers below come from search snapshots that may be days or weeks old, so check the live pages before ordering.

**IM72D128V01XTMA1** (my top pick)

- **DigiKey:** the US listing shows it shipping the same day with 131,098 units in stock, at about US$2.87 for one. DigiKey limits how many one customer can buy every 30 days, but a 16–32 mic array is well under that.
- **Mouser (726-IM72D128V01XTMA1):** one snapshot showed only 111 in stock at US$2.64 each, or US$2.08 at quantity 10, while SnapEDA's distributor table listed 28,709 at Mouser. Stock looks volatile there.
- **Watch the part number:** the XTSA1 variant is out of stock and discontinued at DigiKey. Order **XTMA1**.

**IM69D130V01XTSA1** (cheapest proven option)

- **DigiKey:** 61,815 in stock, US$2.77 for one and about US$2.11 each at quantity 10.
- **Mouser (726-IM69D130V01XTSA1):** 9,687 in stock, from US$2.25 each.
- **Watch the part number:** DigiKey lists IM69D130V11XTSA2 as obsolete and recommends IM69D130**V01XTSA1** as the substitute.

**IM73D122V01XTMA1** (lowest noise)

- **DigiKey:** about US$2.73. It also has a per-customer purchase limit and a 30-week factory lead time.
- **Mouser:** availability is mixed. One older snapshot showed 0 in stock but backorderable, with 13,240 due on 9/17/2026 and a 30-week factory lead time. A Findchips listing later showed 2,022 in stock, at US$2.87 for one.

**Evaluation boards (easier for a first test)**

These "Flex" boards put the microphone on a small breakout, which saves you hand-soldering the tiny LGA package to start with.

- **KITIM72D128V01FLEXTOBO1:** the IM72D128 board, with 52 in stock at DigiKey.
- **KITIM73D122V01FLEXTOBO1:** the IM73D122 board, about €66 at DigiKey Ireland, which is expensive per channel.
- **EVALIM69D130FLEXKITTOBO1:** the IM69D130 board, which DigiKey shows out of stock with no restock date.

For the DE10 array, I'd order about 20 bare IM72D128V01XTMA1 from DigiKey (16 plus spares) and design a small PCB for them. If you want to test PDM capture first, buy one IM72D128 Flex kit. Both distributors ship internationally, but check shipping costs and import duties to Indonesia when you check out.
