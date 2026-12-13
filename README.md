# ADL
Accoustic Drone Locator

**Target sensor:** miniDSP UMA-8 microphone array (7 MEMS mics, 8-channel raw mode). The detector, the locator baseline and the generator all read its description from [`device/mics/uma8.json`](device/mics/uma8.json); see [`device/mics/readme.md`](device/mics/readme.md).

Yes, there are several public datasets. The first few fit drone detection from the ground; the last two are mostly recordings made from microphones on the drone itself (its own "ego-noise").

**For detection and classification**

- **DADS (Drone Audio Detection Samples):** its authors describe it as the biggest drone audio database you can download, built for training deep-learning detectors. Clips are labeled either no-drone (16,729 files, about 34 h) or drone (163,591 files, about 27 h), all at 16 kHz. It's on Hugging Face (gr1047/drone-audio-detection-samples) and is the best place to start.
- **Drone Audio Dataset (Al-Emadi, 2019):** a GitHub repo at github.com/saraalemadi/DroneAudioDataset. The same group also made synthetic drone audio with GANs, and their mixed real-and-synthetic set handles both drone-vs-noise and drone-type classification.
- **DroneNoise Database (University of Salford):** published in 2024 on Salford's figshare. It's useful for noise characteristics of specific drones.
- **Multiclass drone signature dataset (College of Charleston, 2025):** recordings from 32 drone categories split by brand and model, with raw audio plus spectrogram and MFCC plots for each. Use it if you want to identify the model, not just detect a drone.
- **RWDA (IEEE DataPort):** built for robust detection under domain shift, it pairs drone signals with natural background noise recorded in open fields.

**From microphones on the drone**

- **DroneAudioSet (NUS, NeurIPS 2025):** 23.5 hours of annotated recordings under the MIT license, at huggingface.co/datasets/ahlab-drone-project/DroneAudioSet.
- **DREGON and the SPCup19 Egonoise Dataset (Inria):** both at dregon.inria.fr.

For a ground-based detector, I'd train on DADS, then add background noise from ESC-50 or your own recordings of the place where you'll deploy it. Real-world background noise is usually where these models fail.

Here are some key papers, grouped by focus. I picked them from a quick search, so this isn't a full literature review.

**Acoustic signature and aeroacoustics (why drones sound the way they do)**

- **Intaratep et al. (2016), AIAA:** an experimental aeroacoustic study comparing a drone with different rotor blades, and one of the foundational measurement papers.
- **Alkmim et al. (2022), "Drone noise directivity and psychoacoustic evaluation using a hemispherical microphone array," JASA 152, 2735:** found that the drone's directivity pattern varied a lot with propeller speed.
- **Yupa Villanueva et al. (2024), "Psychoacoustic Characterization of Multirotor Drones in Realistic Flyover Maneuvers," AIAA 2024-3015 (TU Delft):** recorded five quadcopters during realistic flyovers using a 64-microphone array outdoors. It also notes that because drones fly close to the ground, less of their high-frequency noise is absorbed by the atmosphere than with conventional aircraft.
- **Ko et al., "Prediction-based psychoacoustic analysis of multirotor noise under gusty wind conditions":** shows that changes in each rotor's speed control under gusty wind create frequency and amplitude modulation in multirotor noise. This is the "wiggling harmonics" effect mentioned earlier.
- **Ragni/TU Delft (2021), AIAA 2021-0713:** a method to quantify how the blade-passing frequency modulates higher-frequency noise from a small rotor.
- **Reduced-Order Modeling of UAV Acoustic Signatures (Preprints.org, Apr 2026):** models the signature as tonal BPF harmonics on top of broadband turbulence noise, and notes this makes drones more intrusive-sounding than conventional aircraft.

**Detection and classification**

- **Jeon et al. (2017), EUSIPCO, "Empirical study of drone sound detection in real-life environment with deep neural networks":** studied UAV detection within 150 m using GMMs, CNNs and RNNs.
- **Al-Emadi et al. (2021), Sensors 21(15):4953:** audio-based drone detection and identification with deep learning, using a hybrid dataset that adds GAN-generated audio to real recordings.
- **Stevens Institute of Technology, Drone Acoustic Detection framework:** compared CNN, RNN and CRNN models for identifying multirotor drones and tested late-fusion voting schemes.
- **Acoustic drone delivery detection (arXiv 2602.09991, 2026):** a CRNN that estimates blade-passing frequency from mel spectrograms, with a mean error of 16 Hz for drones closer than 150 m.
- **EchoHawk (arXiv 2606.29589, 2026):** models drone audio as a harmonic stack with decaying amplitudes, RPM-jitter modulation and broadband turbulence, and treats generators and ground vehicles as hard negatives with a lower fundamental and fewer harmonics. It also has a useful warning about session-level data leakage.
- **Acoustic UAV Detection in Battlefield Scenarios (arXiv 2608.14287, 2026):** uses over 300,000 nine-second clips at 32 kHz, recorded partly by microphones mounted on communication towers 10–40 m high.

**Datasets (from my previous answer)**

- **Wang et al. (2025), arXiv 2509.04715:** the 32-class multiclass signature dataset.
- **Gupta et al. (2025), "DroneAudioset," NeurIPS Datasets & Benchmarks:** arXiv 2510.15383.

**Reviews to start with**

- **Seidaliyeva et al. (2023), "Advances and Challenges in Drone Detection and Classification Techniques," Sensors 24:125:** compares radar, RF, acoustic and vision-based detection, with the strengths and limits of each.
- **"A Comprehensive Survey of UAV Detection and Classification Using Machine Learning" (2024), Remote Sensing 16(5):879.**
- **Samaras et al. (2019), "Deep Learning on Multi Sensor Data for Counter UAV Applications," Sensors 19(22):4837.**

The 2026 arXiv entries are preprints and may not be peer-reviewed yet. The two TU Delft papers and Alkmim's JASA paper are the best physics-focused references on drone acoustic characteristics.

The field has grown a lot, driven mainly by the war in Ukraine. Here are the main products and hardware approaches, grouped by type.

**Deployed national-scale networks (Ukraine)**

- **Sky Fortress:** about 14,000 sensors spread across Ukraine, each costing roughly $400–1,000. The first version used mobile phones as the processors. It feeds detections into Ukraine's national air-defence command network, "Virazh". Lithuania has also deployed it.
- **Zvook:** its fixed stations use half-metre curved "acoustic mirrors" to focus sound onto the microphone, and most cover about 200°. Its newer NW0 is a tactical sensor for FPV drones, including fiber-optic ones that RF detectors can't pick up. In NATO's BATT26 exercise in Latvia, Zvook tested its sensors on a moving vehicle for the first time.
- **FENEK:** uses masts with seven microphones each plus its own sound-filtering algorithm, and triangulates incoming drones to estimate their distance and altitude.

**Western commercial and military products**

- **Squarehead Technology, Discovair G2/G2+ (Norway):** the G2+ is a passive array of 128 microphones with a built-in optical camera. Each sensor covers a 105° field of view, and four together give full 360° coverage. It also comes in a man-portable "Sentry Post" kit that works with ATAK.
- **Microflown AVISA, SkySentry (Netherlands):** its acoustic vector sensors measure particle velocity along three axes plus sound pressure, so it is aimed at urban areas without clear line of sight and can also be extended to detect gunshots and blasts.
- **General Atomics, Fencepost:** an acoustic surveillance system for passive, real-time detection of low-flying aerial threats.
- **Neuron Soundware, Sound Shield (Czech Republic):** AI-based detection using €100–150 sensors that draw 1 W each, initially aimed at power grids and other infrastructure.
- **Other European startups:** Airspeed Electronics in the UK, with reported unit costs of £6.5k–12k; Arcani Systems (UK, part of NATO's DIANA accelerator); BeephoniX (Netherlands, a Radboud University spin-out); and Monava (Sweden, which claims TRL6 and runs a paid pilot).

**Research and DIY hardware builds**

- **Raspberry Pi + ReSpeaker:** a prototype built from a ReSpeaker 4-mic array board, a Raspberry Pi and the ODAS open-source audition software. This is the cheapest starting point.
- **ReSpeaker beamforming (TU Delft thesis):** tracked a drone with a ReSpeaker Mic Array v2.0 only about 5 cm across, while arrays in the literature are usually at least a metre wide.
- **72-MEMS acoustic camera (NATO STO paper):** a prototype using 72 MEMS microphones arranged in a hemisphere.
- **Fiber-optic microphone array (Wu et al.):** detected drones up to 300 m away, with an azimuth error under 10°.
- **Distributed MEMS + TDOA (Acta Acustica, 2026):** real-time localization from a distributed MEMS microphone array using time-difference-of-arrival and a Random Forest classifier.
- **8-channel outdoor array (Sensors, 2025):** proposes a two-tier eight-channel array of NTG-2 and WS6 microphones as a practical hardware baseline for outdoor detection.

For a list of companies, see the Osinto report on acoustic drone detection. The US Army's 2026 paper "Listening to the Sky" covers how Sky Fortress, Zvook and FENEK perform in operation. To prototype one yourself, a Raspberry Pi with a ReSpeaker or MiniDSP UMA-16 array running ODAS is the usual low-cost route.
