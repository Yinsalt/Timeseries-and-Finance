import numpy as np
import torch
import torch.nn as nn

def initialize_layer(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, bias)
    return layer

class ResBlock(nn.Module):
    def __init__(self, layer_size, factor=4, std_first_layer=np.sqrt(2.0), std_last_layer=0.1):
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

class DeepTransitionGRU(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, device):
        super().__init__()
        self.hidden_size = hidden_size
        self.device = device
        combined_size = 2 * hidden_size
        self.input_encoder = nn.Sequential(
            initialize_layer(nn.Linear(input_size, hidden_size), std=1.0),
            ResBlock(hidden_size, std_first_layer=np.sqrt(2), std_last_layer=0.1),
            nn.LayerNorm(hidden_size)
        )
        self.reset_gate = nn.Sequential(
            ResBlock(combined_size, std_first_layer=np.sqrt(2), std_last_layer=0.1),
            nn.LayerNorm(combined_size),
            initialize_layer(nn.Linear(combined_size, hidden_size), std=1.0)
        )
        self.update_gate = nn.Sequential(
            ResBlock(combined_size, std_first_layer=np.sqrt(2), std_last_layer=0.1),
            nn.LayerNorm(combined_size),
            initialize_layer(nn.Linear(combined_size, hidden_size), std=1.0, bias=1.0)
        )
        self.candidate_selector = nn.Sequential(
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

    def init_hidden(self, batch_size):
        return torch.zeros((batch_size, self.hidden_size), device=self.device)

    def single_forward(self, x, hidden_state):
        emb = self.input_encoder(x)
        embh = torch.cat([hidden_state, emb], dim=-1)
        R = torch.sigmoid(self.reset_gate(embh))
        U = torch.sigmoid(self.update_gate(embh))
        tmp_h = hidden_state * R
        candidate = torch.cat([tmp_h, emb], dim=-1)
        candidate_h = torch.tanh(self.candidate_selector(candidate))
        hidden_state = U * hidden_state + (1.0 - U) * candidate_h
        output = self.output_layer(hidden_state)
        return output, hidden_state

    def forward(self, x_seq, hidden_state=None):
        batch_size, seq_len, _ = x_seq.shape
        if hidden_state is None:
            hidden_state = self.init_hidden(batch_size)
        outputs = []
        for t in range(seq_len):
            out, hidden_state = self.single_forward(x_seq[:, t, :], hidden_state)
            outputs.append(out)
        return torch.stack(outputs, dim=1), hidden_state
