# snn package
# Contains the full SNN data pipeline and model:
#   config.py         — all settings in one place
#   prepare_clips.py  — Stage 1: resample raw recordings to 2-second WAVs
#   extract_features.py — Stage 2: compute MFCC arrays
#   encode_spikes.py  — Stage 3: convert MFCCs to binary spike trains
#   lif_model.py      — LIF classifier architecture
#   spike_encoding.py — rate and latency encoding functions
#   train.py          — training loop
#   evaluate.py       — accuracy and confusion matrix
#   test_pipeline.py  — Stage 4: smoke test (LIF layer on real spikes)
