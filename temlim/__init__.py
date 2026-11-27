"""Motion Tokens: online discovery of motion tokens (letters) from wearable sensor streams, and a harmonic response
policy that turns them into MIDI in real time.

Package layout
  signal/   causal front end (resampling, filtering, physical quantities), stroke segmentation, stroke descriptors
  model/    robust scaling + PCA embedding, online DP-GMM letter vocabulary (Normal-Inverse-Wishart prior)
  music/    chord set, letter -> chord placement, chord engine with inversions, neo-Riemannian modulation, MIDI
  live/     LIVE3 glove protocol and BLE client, replay source, real-time engine, latency instrumentation
  data/     recordings and ground-truth structure files
  eval/     recording protocol, take checks, replays, letter and music metrics
  ui/       PyQt6 performer application
Units: s, Hz, rad/s, m/s^2; flex / FSR normalized to [0, 1].
"""
__version__ = "1.0.0"
