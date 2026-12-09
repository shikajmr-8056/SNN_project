
import torch
import snntorch as snn

print("PyTorch version:", torch.__version__)
print("snnTorch version:", snn.__version__)

print("CUDA available:", torch.cuda.is_available())

# Create a simple LIF neuron
lif = snn.Leaky(beta=0.9)

print("LIF neuron created successfully!")
print("SNN environment is ready.")
