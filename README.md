# Timeseries and Finance - PART 3 of the tutorial series

Deep learning architectures for time-series forecasting, built from scratch in PyTorch. The repository accompanies a tutorial series on deep learning with time series. At the end of the series, the models are compared against classical methods and a pre-trained foundation model.

## Models

### Recurrent
* **RNN:** `VanillaRNN.py` (residual connection & LayerNorm), `AdvancedRNN.py` (stacked residual blocks)
* **GRU:** `VanillaGRU.py` (GRU cell written from scratch), `DeepTransitionGRU.py` (gates with deep residual transitions)
* **LSTM:** `VanillaLSTM.py` (LSTM cell written from scratch), `DeepTransitionLSTM.py` (gates with deep residual transitions)

### Convolutional
* **TCN:** `VanillaTCN.py` (causal dilated 1D convolutions)

### Attention
* **TST:** `Vanilla_TST.py` (patching, channel independence, instance normalization)
* **Informer:** `Vanilla_Informer.py` (ProbSparse attention, distilling encoder, encoder-decoder with time features)

### MLP
* **N-BEATS:** `vanilla_NBEATS.py` (doubly residual stacks with backcast/forecast)
* **N-HiTS:** `vanilla_NHITS.py` (multi-rate pooling and hierarchical interpolation)

## Roadmap

* [ ] SARIMAX
* [ ] Prophet
* [ ] Chronos-2 (zero-shot)
* [ ] Final comparison of all models on the same data

## Requirements

* Python 3.x
* PyTorch
* NumPy
* pandas (Informer data pipeline)


x = torch.randn(32, 50, 10)  # (batch_size, seq_len, features)
output, hidden = model(x)
```
