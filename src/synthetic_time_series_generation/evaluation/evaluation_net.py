from torch import nn, optim
import torch

class Evaluation_Net(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, sequence_output = False):
        super().__init__()

        self.sequence_output = sequence_output

        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first = True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, h = self.gru(x)

        if self.sequence_output:
            return self.fc(out)
        
        return self.fc(h[-1])