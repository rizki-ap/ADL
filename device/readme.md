# Device

**Target sensor for ADL: miniDSP UMA-8** (7 MEMS mics, 90 mm board, 8-channel raw USB mode). Geometry, channel map and capsule data: [`mics/uma8.json`](mics/uma8.json); notes, verification steps and what the geometry allows: [`mics/readme.md`](mics/readme.md).

**Long-range design (300 m goal): microphone and array geometry options, recommended 16-mic two-tier array:** [`array_design.md`](array_design.md).

## Market and research survey

The field has grown a lot, driven mainly by the war in Ukraine. Here are the main products and hardware approaches, grouped by type.

Deployed national-scale networks (Ukraine)

Sky Fortress: about 14,000 sensors spread across Ukraine, each costing roughly $400–1,000. The first version used mobile phones as the processors. It feeds detections into Ukraine's national air-defence command network, "Virazh". Lithuania has also deployed it.
united24media
militarnyi
Zvook: its fixed stations use half-metre curved "acoustic mirrors" to focus sound onto the microphone, and most cover about 200°. Its newer NW0 is a tactical sensor for FPV drones, including fiber-optic ones that RF detectors can't pick up. In NATO's BATT26 exercise in Latvia, Zvook tested its sensors on a moving vehicle for the first time.
militarnyi
defence-blog
FENEK: uses masts with seven microphones each plus its own sound-filtering algorithm, and triangulates incoming drones to estimate their distance and altitude.
bigsoundbank
militarnyi

Western commercial and military products

Squarehead Technology, Discovair G2/G2+ (Norway): the G2+ is a passive array of 128 microphones with a built-in optical camera. Each sensor covers a 105° field of view, and four together give full 360° coverage. It also comes in a man-portable "Sentry Post" kit that works with ATAK.
lanternfish-helicon-y9kx.squarespace.com
cuashub
Microflown AVISA, SkySentry (Netherlands): its acoustic vector sensors measure particle velocity along three axes plus sound pressure, so it is aimed at urban areas without clear line of sight and can also be extended to detect gunshots and blasts.
opticalengineering.spiedigitallibrary.org
unmannedairspace
General Atomics, Fencepost: an acoustic surveillance system for passive, real-time detection of low-flying aerial threats.
ga
Neuron Soundware, Sound Shield (Czech Republic): AI-based detection using €100–150 sensors that draw 1 W each, initially aimed at power grids and other infrastructure.
thenextweb
Other European startups: Airspeed Electronics in the UK, with reported unit costs of £6.5k–12k; Arcani Systems (UK, part of NATO's DIANA accelerator); BeephoniX (Netherlands, a Radboud University spin-out); and Monava (Sweden, which claims TRL6 and runs a paid pilot).
osinto
osinto

Research and DIY hardware builds

Raspberry Pi + ReSpeaker: a prototype built from a ReSpeaker 4-mic array board, a Raspberry Pi and the ODAS open-source audition software. This is the cheapest starting point.
arxiv
ReSpeaker beamforming (TU Delft thesis): tracked a drone with a ReSpeaker Mic Array v2.0 only about 5 cm across, while arrays in the literature are usually at least a metre wide.
repository.tudelft.nl
72-MEMS acoustic camera (NATO STO paper): a prototype using 72 MEMS microphones arranged in a hemisphere.
sto.nato.int
Fiber-optic microphone array (Wu et al.): detected drones up to 300 m away, with an azimuth error under 10°.
aip
Distributed MEMS + TDOA (Acta Acustica, 2026): real-time localization from a distributed MEMS microphone array using time-difference-of-arrival and a Random Forest classifier.
acta-acustica.edpsciences.org
8-channel outdoor array (Sensors, 2025): proposes a two-tier eight-channel array of NTG-2 and WS6 microphones as a practical hardware baseline for outdoor detection.
nlm.nih.gov

For a list of companies, see the Osinto report on acoustic drone detection. The US Army's 2026 paper "Listening to the Sky" covers how Sky Fortress, Zvook and FENEK perform in operation. To prototype one yourself, a Raspberry Pi with a ReSpeaker or MiniDSP UMA-16 array running ODAS is the usual low-cost route.