import torch
import torch.nn as nn

class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=self.padding,
            dilation=dilation
        )

    def forward(self, x):
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out

class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation),
            nn.ReLU(),
            CausalConv1d(out_channels, out_channels, kernel_size, dilation),
            nn.ReLU()
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        return self.net(x) + self.downsample(x)

class VanillaTCN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, device, kernel_size=3):
        super().__init__()
        self.tcn = nn.Sequential(
            TCNBlock(input_size, hidden_size, kernel_size, dilation=1),
            TCNBlock(hidden_size, hidden_size, kernel_size, dilation=2),
            TCNBlock(hidden_size, hidden_size, kernel_size, dilation=4),
            TCNBlock(hidden_size, hidden_size, kernel_size, dilation=8),
        )
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.to(device)

    def forward(self, x_seq):
        x = x_seq.transpose(1, 2)
        out = self.tcn(x)
        out = out.transpose(1, 2)
        return self.output_layer(out)
