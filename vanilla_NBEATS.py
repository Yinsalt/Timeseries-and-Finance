import torch
import torch.nn as nn


horizon = 12
lookback = 3 * horizon


def initialize_layer(layer, gain=1.0, bias=0.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias)
    return layer


class BasicBlock(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, theta_size=None):
        super().__init__()
        if theta_size is None:
            theta_size = hidden_size

        relu_gain = nn.init.calculate_gain("relu")

        self.fc_stack = nn.Sequential(
            initialize_layer(nn.Linear(input_size, hidden_size), gain=relu_gain),
            nn.ReLU(),
            initialize_layer(nn.Linear(hidden_size, hidden_size), gain=relu_gain),
            nn.ReLU(),
            initialize_layer(nn.Linear(hidden_size, hidden_size), gain=relu_gain),
            nn.ReLU(),
            initialize_layer(nn.Linear(hidden_size, hidden_size), gain=relu_gain),
            nn.ReLU(),
        )
        self.backcast = nn.Sequential(
            initialize_layer(nn.Linear(hidden_size, theta_size, bias=False)),
            initialize_layer(nn.Linear(theta_size, input_size)),
        )
        self.forecast = nn.Sequential(
            initialize_layer(nn.Linear(hidden_size, theta_size, bias=False)),
            initialize_layer(nn.Linear(theta_size, output_size)),
        )

    def forward(self, x):
        intermediate = self.fc_stack(x)
        backcast = self.backcast(intermediate)
        forecast = self.forecast(intermediate)
        return backcast, forecast


class ResBlock(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, theta_size=None):
        super().__init__()
        self.block = BasicBlock(input_size, hidden_size, output_size, theta_size)

    def forward(self, x):
        backcast, forecast = self.block(x)
        return x - backcast, forecast


class StackBlock(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_blocks, theta_size=None):
        super().__init__()
        self.output_size = output_size
        self.blocks = nn.ModuleList(
            [ResBlock(input_size, hidden_size, output_size, theta_size) for _ in range(n_blocks)]
        )

    def forward(self, x):
        stack_forecast = x.new_zeros((x.shape[0], self.output_size))
        for block in self.blocks:
            x, forecast = block(x)
            stack_forecast = stack_forecast + forecast
        return x, stack_forecast


class NBEATS(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_blocks, n_stacks, theta_size=None):
        super().__init__()
        self.output_size = output_size
        self.stacks = nn.ModuleList(
            [StackBlock(input_size, hidden_size, output_size, n_blocks, theta_size) for _ in range(n_stacks)]
        )

    def forward(self, x, return_stack_forecasts=False):
        nbeats_out = x.new_zeros((x.shape[0], self.output_size))
        stack_forecasts = []
        for stack in self.stacks:
            x, forecast = stack(x)
            nbeats_out = nbeats_out + forecast
            stack_forecasts.append(forecast)
            
        if return_stack_forecasts:
            return nbeats_out, torch.stack(stack_forecasts, dim=1)
        return nbeats_out

