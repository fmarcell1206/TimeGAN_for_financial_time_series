from torch import nn
import torch

def init_weights(model):
    for m in model.modules():
        if type(m) in [nn.GRU, nn.LSTM, nn.RNN]:
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    torch.nn.init.xavier_uniform_(param.data)
                elif 'weight_hh' in name:
                    torch.nn.init.orthogonal_(param.data)
                elif 'bias' in name:
                    param.data.fill_(0)

class GRUNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, num_layers: int):
        super().__init__()
        self.rnn = nn.GRU(input_size = input_dim, hidden_size = hidden_dim, num_layers = num_layers, batch_first = True)
        self.fc = nn.Linear(in_features=hidden_dim, out_features=latent_dim)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out)
        return out

class Embedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, num_layers: int):
        super().__init__()
        self.model = GRUNet(input_dim, hidden_dim, latent_dim, num_layers)

    def forward(self, x):
        return self.model(x)

class Recovery(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, num_layers: int):
        super().__init__()
        self.model = GRUNet(input_dim, hidden_dim, latent_dim, num_layers)

    def forward(self, x):
        return self.model(x)

class Generator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, num_layers: int):
        super().__init__()
        self.model = GRUNet(input_dim, hidden_dim, latent_dim, num_layers)

    def forward(self, x):
        return self.model(x)

class Supervisor(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, num_layers: int):
        super().__init__()
        self.model = GRUNet(latent_dim, hidden_dim, latent_dim, num_layers)

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, num_layers: int):
        super().__init__()
        self.rnn = nn.GRU(input_size = latent_dim, hidden_size = hidden_dim, num_layers = num_layers, batch_first = True)
        self.fc = nn.Linear(in_features = hidden_dim, out_features = 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out)
        return out