import torch
import torch.nn as nn
import numpy as np


def initialize_layer(layer, std=np.sqrt(2),bias=0):
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias,bias)
    return layer
    


class VanillaRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, lr, device):
        super().__init__()
        self.hidden_size = hidden_size
        self.device = device

        self.input_encoder = initialize_layer(nn.Linear(input_size, hidden_size))
        self.output_decoder = initialize_layer(nn.Linear(hidden_size, output_size), std=1.0)
        
        self.pre_input_norm = nn.LayerNorm(hidden_size)
        self.post_input_norm = nn.LayerNorm(hidden_size)

        self.rnn_body = nn.Sequential(
            initialize_layer(nn.Linear(hidden_size, hidden_size), std=np.sqrt(2)),
            nn.ReLU(),
            initialize_layer(nn.Linear(hidden_size, hidden_size), std=np.sqrt(2)),
            nn.ReLU(),
            initialize_layer(nn.Linear(hidden_size, hidden_size), std=1.0),
        )

        self.to(device)

    def init_hidden(self, batch_size):
        return torch.zeros((batch_size, self.hidden_size), device=self.device)

    def single_forward(self, x, hidden_state):
        emb = self.input_encoder(x)
        h = self.pre_input_norm(hidden_state + emb)
        h = h + self.rnn_body(h) 
        hidden_state = self.post_input_norm(h)
        output = self.output_decoder(hidden_state)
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
