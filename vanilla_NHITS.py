import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def initialize_layer(layer, gain=1.0, bias=0.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias)
    return layer


class BasicBlock(nn.Module):
    def __init__(self, input_size, hidden_size, output_size,
                 pool_kernel_size=1, freq_downsample=1, interpolation_mode="linear"):
        super().__init__()
        self.output_size = output_size
        self.interpolation_mode = interpolation_mode
        self.pool = nn.MaxPool1d(kernel_size=pool_kernel_size,
                                 stride=pool_kernel_size, ceil_mode=True)
        pooled_size = math.ceil(input_size / pool_kernel_size)
        self.n_knots = max(output_size // freq_downsample, 1)
        relu_gain = nn.init.calculate_gain("relu")
        self.fc_stack = nn.Sequential(
            initialize_layer(nn.Linear(pooled_size, hidden_size), gain=relu_gain),
            nn.ReLU(),
            initialize_layer(nn.Linear(hidden_size, hidden_size), gain=relu_gain),
            nn.ReLU(),
            initialize_layer(nn.Linear(hidden_size, hidden_size), gain=relu_gain),
            nn.ReLU(),
            initialize_layer(nn.Linear(hidden_size, hidden_size), gain=relu_gain),
            nn.ReLU(),
        )
        self.backcast = initialize_layer(nn.Linear(hidden_size, input_size))
        self.forecast = initialize_layer(nn.Linear(hidden_size, self.n_knots))

    def forward(self, x):
        pooled = self.pool(x.unsqueeze(1)).squeeze(1)
        intermediate = self.fc_stack(pooled)
        backcast = self.backcast(intermediate)
        knots = self.forecast(intermediate)
        forecast = F.interpolate(knots.unsqueeze(1), size=self.output_size,
                                 mode=self.interpolation_mode).squeeze(1)
        return backcast, forecast


class ResBlock(nn.Module):
    def __init__(self, input_size, hidden_size, output_size,
                 pool_kernel_size=1, freq_downsample=1, interpolation_mode="linear"):
        super().__init__()
        self.block = BasicBlock(input_size, hidden_size, output_size,
                                pool_kernel_size, freq_downsample, interpolation_mode)

    def forward(self, x):
        backcast, forecast = self.block(x)
        return x - backcast, forecast


class StackBlock(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_blocks,
                 pool_kernel_size=1, freq_downsample=1, interpolation_mode="linear"):
        super().__init__()
        self.output_size = output_size
        self.blocks = nn.ModuleList([
            ResBlock(input_size, hidden_size, output_size,
                     pool_kernel_size, freq_downsample, interpolation_mode)
            for _ in range(n_blocks)
        ])

    def forward(self, x):
        stack_forecast = x.new_zeros((x.shape[0], self.output_size))
        for block in self.blocks:
            x, forecast = block(x)
            stack_forecast = stack_forecast + forecast
        return x, stack_forecast


class NHITS(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_blocks,
                 pool_kernel_sizes=(2, 2, 1), freq_downsamples=(4, 2, 1),
                 interpolation_mode="linear"):
        super().__init__()
        assert len(pool_kernel_sizes) == len(freq_downsamples)
        self.output_size = output_size
        self.stacks = nn.ModuleList([
            StackBlock(input_size, hidden_size, output_size, n_blocks, k, d, interpolation_mode)
            for k, d in zip(pool_kernel_sizes, freq_downsamples)
        ])

    def forward(self, x, return_stack_forecasts=False):
        nhits_out = x.new_zeros((x.shape[0], self.output_size))
        stack_forecasts = []
        for stack in self.stacks:
            x, forecast = stack(x)
            nhits_out = nhits_out + forecast
            stack_forecasts.append(forecast)

        if return_stack_forecasts:
            return nhits_out, torch.stack(stack_forecasts, dim=1)
        return nhits_out
