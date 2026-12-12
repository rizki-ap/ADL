For detection and classification

DADS (Drone Audio Detection Samples): its authors describe it as the biggest drone audio database you can download, built for training deep-learning detectors. Clips are labeled either no-drone (16,729 files, about 34 h) or drone (163,591 files, about 27 h), all at 16 kHz. It's on Hugging Face (gr1047/drone-audio-detection-samples) and is the best place to start. 
huggingface
Drone Audio Dataset (Al-Emadi, 2019): a GitHub repo at github.com/saraalemadi/DroneAudioDataset. The same group also made synthetic drone audio with GANs, and their mixed real-and-synthetic set handles both drone-vs-noise and drone-type classification. 
huggingface
arxiv
DroneNoise Database (University of Salford): published in 2024 on Salford's figshare. It's useful for noise characteristics of specific drones. https://salford-repository.worktribe.com/output/3626643/dronenoise-database
huggingface
Multiclass drone signature dataset (College of Charleston, 2025): recordings from 32 drone categories split by brand and model, with raw audio plus spectrogram and MFCC plots for each. Use it if you want to identify the model, not just detect a drone. 
arxiv
RWDA (IEEE DataPort): built for robust detection under domain shift, it pairs drone signals with natural background noise recorded in open fields. 
ieee-dataport

From microphones on the drone

DroneAudioSet (NUS, NeurIPS 2025): 23.5 hours of annotated recordings under the MIT license, at huggingface.co/datasets/ahlab-drone-project/DroneAudioSet. 
nips
DREGON and the SPCup19 Egonoise Dataset (Inria): both at dregon.inria.fr. 
huggingface

For a ground-based detector, I'd train on DADS, then add background noise from ESC-50 or your own recordings of the place where you'll deploy it. Real-world background noise is usually where these models fail.
