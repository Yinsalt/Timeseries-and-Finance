import numpy as np
import torch
import torch.nn as nn

def initialize_layer(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, bias)
    return layer

class ResBlock(nn.Module):
    def __init__(self, layer_size, factor=4, std_first_layer=np.sqrt(2), std_last_layer=0.1):
        super().__init__()
        self.layer_size = layer_size
        self.LN = nn.LayerNorm(self.layer_size)
        self.hidden = max(1, int(layer_size * factor))
        self.net = nn.Sequential(
            initialize_layer(nn.Linear(layer_size, self.hidden), std=std_first_layer),
            nn.ReLU(),
            initialize_layer(nn.Linear(self.hidden, layer_size), std=std_last_layer)
        )
        
    def forward(self, x):
        return x + self.net(self.LN(x))

class DeepTransitionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, device):
        super().__init__()
        self.hidden_size = hidden_size
        self.device = device
        combined_size = hidden_size + input_size
        self.forget_gate = nn.Sequential(
            ResBlock(combined_size, std_first_layer=np.sqrt(2), std_last_layer=0.1),
            nn.LayerNorm(combined_size),
            initialize_layer(nn.Linear(combined_size, hidden_size), std=1.0, bias=1.0)
        )
        self.input_gate = nn.Sequential(
            ResBlock(combined_size, std_first_layer=np.sqrt(2), std_last_layer=0.1),
            nn.LayerNorm(combined_size),
            initialize_layer(nn.Linear(combined_size, hidden_size), std=1.0)
        )
        self.candidate_memory = nn.Sequential(
            ResBlock(combined_size, std_first_layer=np.sqrt(2), std_last_layer=0.1),
            nn.LayerNorm(combined_size),
            initialize_layer(nn.Linear(combined_size, hidden_size), std=1.0)
        )
        self.output_gate = nn.Sequential(
            ResBlock(combined_size, std_first_layer=np.sqrt(2), std_last_layer=0.1),
            nn.LayerNorm(combined_size),
            initialize_layer(nn.Linear(combined_size, hidden_size), std=1.0)
        )
        self.output_layer = nn.Sequential(
            ResBlock(hidden_size, std_first_layer=np.sqrt(2), std_last_layer=0.1),
            nn.LayerNorm(hidden_size),
            initialize_layer(nn.Linear(hidden_size, output_size), std=1.0)
        )
        self.to(device)

    def init_states(self, batch_size):
        memory = torch.zeros((batch_size, self.hidden_size), device=self.device)
        hidden_state = torch.zeros((batch_size, self.hidden_size), device=self.device)
        return hidden_state, memory

    def single_forward(self, x, hidden_state, memory):
        combined = torch.cat([hidden_state, x], dim=-1)
        F = torch.sigmoid(self.forget_gate(combined))
        I = torch.sigmoid(self.input_gate(combined))
        C_tilde = torch.tanh(self.candidate_memory(combined))
        O = torch.sigmoid(self.output_gate(combined))
        memory = memory * F + I * C_tilde
        hidden_state = torch.tanh(memory) * O
        output = self.output_layer(hidden_state)
        return output, hidden_state, memory

    def forward(self, x_seq, states=None):
        batch_size, seq_len, _ = x_seq.shape
        if states is None:
            hidden_state, memory = self.init_states(batch_size)
        else:
            hidden_state, memory = states
        outputs = []
        for t in range(seq_len):
            out, hidden_state, memory = self.single_forward(
                x_seq[:, t, :], hidden_state, memory
            )
            outputs.append(out)

        return torch.stack(outputs, dim=1), (hidden_state, memory)
