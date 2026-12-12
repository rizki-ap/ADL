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