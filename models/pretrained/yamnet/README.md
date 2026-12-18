# Pretrained YAMNet (Official Google AudioSet Weights)

- **Model:** YAMNet (`Yet Another Mobile Network`, MobileNetV1 depthwise-separable CNN trained on AudioSet-YouTube corpus, 521 audio event classes).
- **Official Weight Source:** `https://storage.googleapis.com/audioset/yamnet.h5`
- **Official Class Map:** `https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv`
- **License:** Apache License 2.0 (Google Research / TensorFlow Models `research/audioset/yamnet`).
- **Runtime Loader:** `snn/src/acoustic_snn/networks/yamnet_torch.py` loads `yamnet.h5` directly into PyTorch (`h5py`) using exact TensorFlow `'SAME'` padding, periodic Hann STFT, and TF linear-to-mel weight matrix.
