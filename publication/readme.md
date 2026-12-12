Here are some key papers, grouped by focus. I picked them from a quick search, so this isn't a full literature review.

Each entry has its DOI and, where a free copy exists, a link to the PDF. Run `download_pdfs.ps1` in this folder to save the free PDFs into `pdf\` (see the end of this file).

**Acoustic signature and aeroacoustics (why drones sound the way they do)**

- **Intaratep, Alexander & Devenport (2016), "Experimental Study of Quadcopter Acoustics and Performance at Static Thrust Conditions," AIAA 2016-2873:** an experimental aeroacoustic study comparing a drone with different rotor blades, and one of the foundational measurement papers.
  DOI: [10.2514/6.2016-2873](https://doi.org/10.2514/6.2016-2873) · PDF: [bu.edu](https://www.bu.edu/ufmal/files/2016/07/aiaa-2016-2873.pdf)
- **Alkmim et al. (2022), "Drone noise directivity and psychoacoustic evaluation using a hemispherical microphone array," JASA 152, 2735:** found that the drone's directivity pattern varied a lot with propeller speed.
  DOI: [10.1121/10.0014957](https://doi.org/10.1121/10.0014957) · PDF: [KU Leuven repository](https://lirias.kuleuven.be/retrieve/684819)
- **Yupa Villanueva et al. (2024), "Psychoacoustic Characterization of Multirotor Drones in Realistic Flyover Maneuvers," AIAA 2024-3015 (TU Delft):** recorded five quadcopters during realistic flyovers using a 64-microphone array outdoors. It also notes that because drones fly close to the ground, less of their high-frequency noise is absorbed by the atmosphere than with conventional aircraft.
  DOI: [10.2514/6.2024-3015](https://doi.org/10.2514/6.2024-3015) · PDF: [TU Delft repository](https://repository.tudelft.nl/file/File_fd8ff51b-a695-4ee7-9b49-11ee87791313)
- **Ko, Kim, Jeong & Lee (2023), "Prediction-based psychoacoustic analysis of multirotor noise under gusty wind conditions," JASA 154(5), 3004–3018:** shows that changes in each rotor's speed control under gusty wind create frequency and amplitude modulation in multirotor noise. This is the "wiggling harmonics" effect mentioned earlier.
  DOI: [10.1121/10.0022352](https://doi.org/10.1121/10.0022352) · PDF: no free copy found (publisher site, subscription)
- **Baars, Bullard & Mohamed (2021), "Quantifying modulation in the acoustic field of a small-scale rotor using bispectral analysis," AIAA 2021-0713 (TU Delft):** a method to quantify how the blade-passing frequency modulates higher-frequency noise from a small rotor.
  DOI: [10.2514/6.2021-0713](https://doi.org/10.2514/6.2021-0713) · PDF: [TU Delft repository](https://pure.tudelft.nl/ws/portalfiles/portal/86910795/6.2021_0713.pdf)
- **"Reduced-Order Computational Modeling of UAV Acoustic Signatures and Detection Distance Using Harmonic Aeroacoustic Scaling and Beamforming-Informed Detection Metrics" (Preprints.org, Apr 2026):** models the signature as tonal BPF harmonics on top of broadband turbulence noise, and notes this makes drones more intrusive-sounding than conventional aircraft. Not peer-reviewed.
  DOI: [10.20944/preprints202604.2113.v1](https://doi.org/10.20944/preprints202604.2113.v1) · PDF: [preprints.org](https://www.preprints.org/manuscript/202604.2113)

**Detection and classification**

- **Jeon et al. (2017), EUSIPCO, "Empirical study of drone sound detection in real-life environment with deep neural networks":** studied UAV detection within 150 m using GMMs, CNNs and RNNs.
  DOI: [10.23919/EUSIPCO.2017.8081531](https://doi.org/10.23919/EUSIPCO.2017.8081531) · PDF: [EURASIP](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2017/papers/1570337347.pdf), [arXiv 1701.05779](https://arxiv.org/pdf/1701.05779)
- **Al-Emadi et al. (2021), Sensors 21(15):4953:** audio-based drone detection and identification with deep learning, using a hybrid dataset that adds GAN-generated audio to real recordings.
  DOI: [10.3390/s21154953](https://doi.org/10.3390/s21154953) · PDF: [MDPI](https://www.mdpi.com/1424-8220/21/15/4953/pdf), [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8348319)
- **Sedunov et al. (2019), "Stevens Drone Detection Acoustic System and Experiments in Acoustics UAV Tracking," IEEE HST 2019:** the Stevens Institute of Technology system of three or more microphone nodes that detects, tracks and classifies drones from propeller noise.
  DOI: [10.1109/HST47167.2019.9032916](https://doi.org/10.1109/HST47167.2019.9032916) · PDF: no free copy found (IEEE Xplore, subscription)
- **Casabianca & Zhang (2021), "Acoustic-Based UAV Detection Using Late Fusion of Deep Neural Networks," Drones 5(3):54:** compared CNN, RNN and CRNN models for identifying multirotor drones and tested late-fusion voting schemes. (Earlier versions of this list wrongly credited this work to the Stevens group.)
  DOI: [10.3390/drones5030054](https://doi.org/10.3390/drones5030054) · PDF: [MDPI](https://www.mdpi.com/2504-446X/5/3/54/pdf), [Loughborough repository](https://repository.lboro.ac.uk/articles/journal_contribution/Acoustic-based_UAV_detection_using_late_fusion_of_deep_neural_networks/15073590)
- **Marcoux & Grondin (2026), "Acoustic Drone Package Delivery Detection" (arXiv 2602.09991):** a CRNN that estimates blade-passing frequency from mel spectrograms, with a mean error of 16 Hz for drones closer than 150 m.
  DOI: [10.48550/arXiv.2602.09991](https://doi.org/10.48550/arXiv.2602.09991) · PDF: [arXiv](https://arxiv.org/pdf/2602.09991)
- **Shulman (2026), "EchoHawk: A Reproducible Acoustic Pipeline for Drone Detection, Classification, and Direction-Finding, with a Cautionary Study of Session-Level Data Leakage" (arXiv 2606.29589):** models drone audio as a harmonic stack with decaying amplitudes, RPM-jitter modulation and broadband turbulence, and treats generators and ground vehicles as hard negatives with a lower fundamental and fewer harmonics. It also has a useful warning about session-level data leakage.
  DOI: [10.48550/arXiv.2606.29589](https://doi.org/10.48550/arXiv.2606.29589) · PDF: [arXiv](https://arxiv.org/pdf/2606.29589)
- **Vilhurin, Sydorskyi & Shevtsov (2026), "Acoustic UAV Detection in Battlefield Scenarios: Handling Noise, Domain Shift, and Weak Labels" (arXiv 2608.14287):** uses over 300,000 nine-second clips at 32 kHz, recorded partly by microphones mounted on communication towers 10–40 m high.
  DOI: [10.48550/arXiv.2608.14287](https://doi.org/10.48550/arXiv.2608.14287) · PDF: [arXiv](https://arxiv.org/pdf/2608.14287)

**Datasets (from my previous answer)**

- **Wang, Linn, Berg & Zhang (2025), "A Multiclass Acoustic Dataset and Interactive Tool for Analyzing Drone Signatures in Real-World Environments," arXiv 2509.04715:** the 32-class multiclass signature dataset.
  DOI: [10.48550/arXiv.2509.04715](https://doi.org/10.48550/arXiv.2509.04715) · PDF: [arXiv](https://arxiv.org/pdf/2509.04715)
- **Gupta et al. (2025), "DroneAudioset: An Audio Dataset for Drone-based Search and Rescue," NeurIPS Datasets & Benchmarks:** arXiv 2510.15383.
  DOI: [10.52202/085713-4007](https://doi.org/10.52202/085713-4007) (NeurIPS proceedings), [10.48550/arXiv.2510.15383](https://doi.org/10.48550/arXiv.2510.15383) (arXiv) · PDF: [arXiv](https://arxiv.org/pdf/2510.15383)

**Reviews to start with**

- **Seidaliyeva et al. (2023), "Advances and Challenges in Drone Detection and Classification Techniques: A State-of-the-Art Review," Sensors 24(1):125:** compares radar, RF, acoustic and vision-based detection, with the strengths and limits of each.
  DOI: [10.3390/s24010125](https://doi.org/10.3390/s24010125) · PDF: [MDPI](https://www.mdpi.com/1424-8220/24/1/125/pdf), [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10780901)
- **Rahman et al. (2024), "A Comprehensive Survey of Unmanned Aerial Vehicles Detection and Classification Using Machine Learning Approach: Challenges, Solutions, and Future Directions," Remote Sensing 16(5):879.**
  DOI: [10.3390/rs16050879](https://doi.org/10.3390/rs16050879) · PDF: [MDPI](https://www.mdpi.com/2072-4292/16/5/879/pdf)
- **Samaras et al. (2019), "Deep Learning on Multi Sensor Data for Counter UAV Applications—A Systematic Review," Sensors 19(22):4837.**
  DOI: [10.3390/s19224837](https://doi.org/10.3390/s19224837) · PDF: [MDPI](https://www.mdpi.com/1424-8220/19/22/4837/pdf), [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6891421)

The 2026 arXiv entries are preprints and may not be peer-reviewed yet. The two TU Delft papers and Alkmim's JASA paper are the best physics-focused references on drone acoustic characteristics.

**Downloading the PDFs**

```powershell
cd D:\GitHub\ADL\publication
powershell -ExecutionPolicy Bypass -File .\download_pdfs.ps1
```

The script saves 16 free PDFs into `pdf\` and skips files that are already there. Ko et al. (2023) and Sedunov et al. (2019) have no free copy; get them through a university library. Some publishers (MDPI in particular) occasionally block scripted downloads; if a file fails, open its link above in a browser and save it into `pdf\` with the name the script prints. The PDFs are other people's copyrighted work: keep `pdf\` out of a public Git repository.
