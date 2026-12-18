from src.synthetic_time_series_generation.timegan.nets import Embedder, Recovery, Generator, Supervisor, Discriminator
from torch import nn, optim
import torch
from torch.distributions import StudentT
import numpy as np

class TimeGAN(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, num_layers, seq_len, batch_size, gamma, lr, device, seq_len_to_generate, original, distribution, n_sequences):
        super().__init__()
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.gamma = gamma
        self.device = device
        self.input_dim = input_dim
        self.seq_len_to_generate = seq_len_to_generate
        self.original = original
        self.distribution = distribution
        self.n_sequences = n_sequences

        self.embedder = Embedder(input_dim, hidden_dim, latent_dim, num_layers).to(device)
        self.recovery = Recovery(latent_dim, hidden_dim, input_dim, num_layers).to(device)
        self.generator = Generator(input_dim, hidden_dim, latent_dim, num_layers).to(device)
        self.supervisor = Supervisor(hidden_dim, latent_dim, num_layers).to(device)
        self.discriminator = Discriminator(hidden_dim, latent_dim, num_layers).to(device)

        self.autoencoder = nn.Sequential(self.embedder, self.recovery).to(device)

        self.opt_embedder = optim.Adam(self.embedder.parameters(), lr = lr)
        self.opt_recovery = optim.Adam(self.recovery.parameters(), lr = lr)
        self.opt_generator = optim.Adam(self.generator.parameters(), lr = lr)
        self.opt_supervisor = optim.Adam(self.supervisor.parameters(), lr = lr)
        self.opt_discriminator = optim.Adam(self.discriminator.parameters(), lr = lr)

        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()

    def train_autoencoder(self, x):
        self.opt_embedder.zero_grad()
        self.opt_recovery.zero_grad()

        h = self.embedder(x)
        x_tilde = self.recovery(h)
        e_loss_t0 = self.mse(x, x_tilde)
        e_loss0 = 10 * torch.sqrt(e_loss_t0)

        e_loss0.backward()
        self.opt_embedder.step()
        self.opt_recovery.step()

        return torch.sqrt(e_loss_t0)

    def train_embedder(self, x):
        self.opt_embedder.zero_grad()
        self.opt_recovery.zero_grad()

        h = self.embedder(x)
        h_hat_supervise = self.supervisor(h)
        g_loss_s = self.mse(h[:, 1:,:], h_hat_supervise[:, :-1, :])

        x_tilde = self.autoencoder(x)
        e_loss_t0 = self.mse(x, x_tilde)
        e_loss = 10 * torch.sqrt(e_loss_t0) + 0.1 * g_loss_s

        e_loss.backward()
        self.opt_embedder.step()
        self.opt_recovery.step()

        return torch.sqrt(e_loss_t0)

    def train_supervisor(self, x):
        self.opt_supervisor.zero_grad()

        h = self.embedder(x)
        h_hat_supervise = self.supervisor(h)
        g_loss_s = self.mse(h[:, 1:,:], h_hat_supervise[: ,:-1, :])

        if not self.original:
            g_loss_windows = self.mse(h[:-1, 1:,:], h_hat_supervise[1:, :-1, :])            #csak windows loss eseten
            g_loss = g_loss_s + 0.1 * g_loss_windows           #0.1 * g_loss_windows
        else:
            g_loss = g_loss_s

        g_loss.backward()
        self.opt_supervisor.step()

        return g_loss_s

    def get_discriminator_loss(self, x, z):
        h = self.embedder(x)

        y_real = self.discriminator(h)
        d_loss_real = self.bce(y_real, torch.ones_like(y_real))

        e_hat = self.generator(z)

        h_hat = self.supervisor(e_hat)
        y_fake = self.discriminator(h_hat)
        d_loss_fake = self.bce(y_fake, torch.zeros_like(y_fake))

        y_fake_e = self.discriminator(e_hat)
        d_loss_fake_e = self.bce(y_fake_e, torch.zeros_like(y_fake_e))

        d_loss = d_loss_real + d_loss_fake + self.gamma * d_loss_fake_e

        return d_loss

    def train_discriminator(self, x, z):
        self.opt_discriminator.zero_grad()

        d_loss = self.get_discriminator_loss(x, z)
        
        d_loss.backward()
        self.opt_discriminator.step()

        return d_loss

    @staticmethod
    def get_generator_moments_loss(x, x_hat):
        x_var, x_mean = torch.var_mean(x, dim=0, correction=0)
        x_hat_var, x_hat_mean = torch.var_mean(x_hat, dim=0, correction=0)
        g_loss_var = torch.mean(torch.abs(torch.sqrt(x_hat_var + 1e-6) - torch.sqrt(x_var + 1e-6)))
        g_loss_mean = torch.mean(torch.abs(x_hat_mean - x_mean))

        g_loss_moments = g_loss_var + g_loss_mean

        return g_loss_moments

    def train_generator(self, x, z):
        self.opt_supervisor.zero_grad()
        self.opt_generator.zero_grad()

        h = self.embedder(x)
        h_hat_supervise = self.supervisor(h)
        g_loss_s = self.mse(h[:, 1:,:], h_hat_supervise[:, :-1, :])
        
        if not self.original:
            g_loss_windows = self.mse(h[:-1, 1:,:], h_hat_supervise[1:, :-1, :])        #csak windows loss eseten

        e_hat = self.generator(z)
        h_hat = self.supervisor(e_hat)

        y_fake = self.discriminator(h_hat)
        g_loss_u = self.bce(y_fake, torch.ones_like(y_fake))
 
        y_fake_e = self.discriminator(e_hat)
        g_loss_u_e = self.bce(y_fake_e, torch.ones_like(y_fake_e))

        x_hat = self.recovery(h_hat)
        g_loss_moments = TimeGAN.get_generator_moments_loss(x, x_hat)

        if not self.original:
            g_loss = g_loss_u + self.gamma * g_loss_u_e + 100 * torch.sqrt(g_loss_s) + 100 * g_loss_moments + 0.1 * g_loss_windows         #0.1 * g_loss_windows
        else:
            g_loss = g_loss_u + self.gamma * g_loss_u_e + 100 * torch.sqrt(g_loss_s) + 100 * g_loss_moments

        g_loss.backward()
        self.opt_supervisor.step()
        self.opt_generator.step()

        return g_loss_u, g_loss_s, g_loss_moments

    @torch.no_grad()
    def sample(self, n_sample):
        if self.original:
            if self.distribution == 'uniform':
                z = torch.rand(n_sample, self.seq_len_to_generate, self.input_dim, device = self.device)
            elif self.distribution == 'normal':
                z = torch.randn(n_sample, self.seq_len_to_generate, self.input_dim, device = self.device)
            else:
                student_t = StudentT(df = 5.0)
                z = student_t.sample((n_sample, self.seq_len_to_generate, self.input_dim)).to(self.device)

            e_hat = self.generator(z)
            h_hat = self.supervisor(e_hat)
            x_hat = self.recovery(h_hat).cpu().numpy()

            return x_hat
        else:
            samples = np.empty((n_sample, self.n_sequences, self.seq_len_to_generate, self.input_dim), dtype = np.float32)

            for i in range(n_sample):
                if self.distribution == 'uniform':
                    z = torch.rand(self.n_sequences, self.seq_len_to_generate, self.input_dim, device = self.device)
                elif self.distribution == 'normal':
                    z = torch.randn(self.n_sequences, self.seq_len_to_generate, self.input_dim, device = self.device)
                else:
                    student_t = StudentT(df = 5.0)
                    z = student_t.sample((self.n_sequences, self.seq_len_to_generate, self.input_dim)).to(self.device)
            
                e_hat = self.generator(z)
                h_hat = self.supervisor(e_hat)
                x_hat = self.recovery(h_hat).cpu().numpy()
                samples[i] = x_hat

            return samples

        '''
        #z = torch.rand(n_sample, self.len_log_diff_data, self.input_dim, device = self.device)          #uniform distribution
        #z = torch.randn(n_sample, self.len_log_diff_data, self.input_dim, device = self.device)       #normal distribution

        student_t = StudentT(df = 5.0)            #student t distribution
        z = student_t.sample((n_sample, self.len_log_diff_data, self.input_dim)).to(self.device)      #student t distribution

        e_hat = self.generator(z)
        h_hat = self.supervisor(e_hat)
        x_hat = self.recovery(h_hat)
        
        return x_hat.cpu().numpy()
        '''