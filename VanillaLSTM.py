import torch
import torch.nn as nn

class VanillaLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, device):
        super().__init__()
        self.hidden_size = hidden_size
        self.device = device
        combined_size = hidden_size + input_size
        self.forget_gate = nn.Linear(combined_size, hidden_size)
        self.input_gate = nn.Linear(combined_size, hidden_size)
        self.candidate_memory = nn.Linear(combined_size, hidden_size)
        self.output_gate = nn.Linear(combined_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)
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
