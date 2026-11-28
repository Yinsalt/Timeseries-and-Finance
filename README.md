# Sequence Modeling, Forecasting & Signal Processing

A growing collection of PyTorch architectures built from scratch, pre-trained forecasting pipelines, training loops, and signal processing tools for sequence and time-series prediction.

## Current Models

* **RNNs:** `VanillaRNN.py` (residual connection & LayerNorm), `AdvancedRNN.py` (multi-block residual architecture)[cite: 1, 8]
* **GRUs:** `VanillaGRU.py` (standard GRU), `DeepTransitionGRU.py` (deep residual transition gates)[cite: 2, 6]
* **LSTMs:** `VanillaLSTM.py` (standard LSTM), `DeepTransitionLSTM.py` (deep residual transition gates)[cite: 3, 7]
* **TCN:** `VanillaTCN.py` (Temporal Convolutional Network with causal dilated 1D convolutions)[cite: 9]
* **Transformer:** `Vanilla_TST.py` (Time Series Transformer with patching and Multi-Head Attention)[cite: 5]

## Roadmap / Upcoming

* Additional custom neural architectures built from scratch
* Forecasting use cases and pipelines (e.g., Prophet, Chronos)
* Training loops and evaluation utilities
* Signal processing modules

## Requirements

* Python 3.x
* PyTorch (`torch`)
* NumPy (`numpy`)

## Usage

Most sequence models expect inputs of shape `(batch_size, seq_len, features)` (note: `Vanilla_TST.py` expects `(batch_size, channels, seq_len)`):[cite: 1, 2, 3, 5, 6, 7, 8, 9]

```python
import torch
from VanillaGRU import VanillaGRU

model = VanillaGRU(input_size=10, hidden_size=64, output_size=1, device="cpu")
x = torch.randn(32, 50, 10)  # (batch_size, seq_len, features)
output, hidden = model(x)
