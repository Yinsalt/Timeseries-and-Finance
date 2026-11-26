import torch
import torch.nn as nn

class VanillaGRU(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, device):
        super().__init__()
        self.hidden_size = hidden_size
        self.device = device
        self.input_encoder = nn.Linear(input_size, hidden_size)
        self.reset_gate = nn.Linear(2 * hidden_size, hidden_size)
        self.update_gate = nn.Linear(2 * hidden_size, hidden_size)
        self.candidate_selector = nn.Linear(2 * hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)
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
