# Sequence Modeling, Forecasting & Signal Processing

A growing collection of deep learning architectures for sequence and time-series forecasting, built from scratch in PyTorch. The repository accompanies a tutorial series. Classical methods (ARIMA/SARIMA/SARIMAX, Holt-Winters, trend and seasonality decomposition) are covered in the first episodes; this repo focuses on the deep learning part.

## Current Models

### Recurrent
* **RNN:** `VanillaRNN.py` (residual connection & LayerNorm), `AdvancedRNN.py` (multi-block residual architecture)
* **GRU:** `VanillaGRU.py` (standard GRU), `DeepTransitionGRU.py` (deep residual transition gates)
* **LSTM:** `VanillaLSTM.py` (standard LSTM), `DeepTransitionLSTM.py` (deep residual transition gates)

### Convolutional
* **TCN:** `VanillaTCN.py` (Temporal Convolutional Network with causal dilated 1D convolutions)

### Attention
* **TST:** `Vanilla_TST.py` (Time Series Transformer with patching, channel independence, instance normalization and Multi-Head Attention)

### MLP / Basis Expansion
* **N-BEATS:** `vanilla_NBEATS.py` (stacked residual blocks with backcast/forecast, doubly residual architecture)
* **N-HiTS:** `vanilla_NHITS.py` (hierarchical interpolation with multi-rate pooling per stack)

## Roadmap

### Baselines & Building Blocks
* [ ] Linear baselines: DLinear / NLinear (the reference point every deep model has to beat)
* [ ] RevIN (reversible instance normalization) as a reusable module
* [ ] Embedding utilities: time features, positional encodings, static covariates

### Recurrent & Sequence-to-Sequence
* [ ] Seq2Seq encoder-decoder (teacher forcing, scheduled sampling)
* [ ] Seq2Seq with attention (Bahdanau / Luong)
* [ ] xLSTM (sLSTM / mLSTM)

### Convolutional
* [ ] WaveNet (gated activations, skip connections)
* [ ] TimesNet (FFT-based period detection, 1D → 2D convolution)

### Transformer Variants
* [ ] Informer (ProbSparse attention)
* [ ] Autoformer (series decomposition, auto-correlation)
* [ ] FEDformer (frequency-enhanced attention)
* [ ] iTransformer (attention across variates instead of time)
* [ ] Temporal Fusion Transformer (variable selection, known future covariates, interpretability)

### MLP Family
* [ ] TiDE (MLP encoder-decoder with covariates)
* [ ] TSMixer (time- and feature-mixing MLPs)

### State Space Models
* [ ] S4 (structured state spaces)
* [ ] Mamba (selective state spaces)

### Probabilistic Forecasting
* [ ] DeepAR (autoregressive RNN with parametric likelihood)
* [ ] Quantile regression heads (pinball loss) for existing models
* [ ] Conformal prediction intervals
* [ ] Diffusion-based forecasting (e.g. TimeGrad / CSDI)

### Continuous-Time & Neuromorphic
* [ ] Neural ODE / ODE-RNN
* [ ] Liquid Time-Constant Networks
* [ ] Spiking Neural Networks for time series (LIF-based recurrent SNN)

### Graph-Based / Multivariate Dependencies
* [ ] Graph WaveNet / MTGNN (learned dependency graph between series)

### Representation Learning
* [ ] Self-supervised pre-training (masked patch reconstruction, contrastive learning such as TS2Vec)

### Foundation Models (Zero-Shot)
* [ ] Chronos
* [ ] TimesFM
* [ ] Moirai
* [ ] Lag-Llama

### Infrastructure
* [ ] Unified training loop and data pipeline
* [ ] Walk-forward validation (no look-ahead leakage)
* [ ] Evaluation utilities: MAE, RMSE, MASE, sMAPE, CRPS, directional accuracy
* [ ] Benchmark comparing all models on the same datasets
* [ ] Signal processing modules

## Requirements

* Python 3.x
* PyTorch (`torch`)
* NumPy (`numpy`)

## Input Shapes

| Model | Expected input |
|---|---|
| RNN, GRU, LSTM variants, TCN | `(batch_size, seq_len, features)` |
| TST | `(batch_size, channels, seq_len)` |
| N-BEATS, N-HiTS | `(batch_size, lookback)` (univariate) |

## Usage

```python
import torch
from VanillaGRU import VanillaGRU

model = VanillaGRU(input_size=10, hidden_size=64, output_size=1, device="cpu")
x = torch.randn(32, 50, 10)  # (batch_size, seq_len, features)
output, hidden = model(x)
```
