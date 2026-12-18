from src.synthetic_time_series_generation.timegan.model import TimeGAN
from utils.config import load_config
from utils.paths import MODEL_CONFIG, TRAINING_CONFIG, PROCESSED_DATA_DIR, SAVED_MODELS_DIR, RAW_DATA_DIR
from utils.device import get_device
from torch.utils.data import DataLoader
import numpy as np
from src.synthetic_time_series_generation.timegan.stock_dataset import StockDataset
from tqdm import tqdm, trange
import torch
from torch.distributions import StudentT
from typing import Literal

def train_timegan(original: bool, seq_len: int, processed_data: np.ndarray, distribution: Literal['uniform', 'normal', 'student_t'], seq_len_to_generate: int, n_sequences: int = 0):
    model_config = load_config(MODEL_CONFIG)
    training_config = load_config(TRAINING_CONFIG)

    device = get_device()

    train_loader = DataLoader(StockDataset(processed_data), batch_size = training_config['batch_size'], shuffle = original)        #eredeti: shuffle = True

    timegan = TimeGAN(model_config['input_dim'], model_config['hidden_dim'], model_config['latent_dim'], model_config['num_layers'], seq_len, training_config['batch_size'], training_config['gamma'], training_config['learning_rate'], device, seq_len_to_generate, original, distribution, n_sequences)

    print('Training the embedding network...')
    final_e_loss = 0
    for epoch in range(training_config['epoch']):
        epoch_loss = 0.0
        for x in train_loader:
            x = x.to(device)
            epoch_loss += timegan.train_autoencoder(x).item()

        final_e_loss = epoch_loss    
        print(f"Epoch {epoch+1}: e_loss_t0={epoch_loss / len(train_loader):.4f}")

    print('Training the supervisor network...')
    final_g_loss = 0
    for epoch in range(training_config['epoch']):
        epoch_loss = 0.0
        for x in train_loader:
            x = x.to(device)
            epoch_loss += timegan.train_supervisor(x).item()

        final_g_loss = epoch_loss
        print(f"Epoch {epoch+1}: g_loss_s={epoch_loss / len(train_loader):.4f}")

    print('Joint training...')
    for epoch in range(training_config['epoch']):
        g_u_epoch_loss = 0.0
        g_s_epoch_loss = 0.0
        g_v_epoch_loss = 0.0
        e_epoch_loss = 0.0
        d_epoch_loss = 0.0

        student_t = StudentT(df = 5.0)
        for kk in range(2):
            for x in train_loader:
                x = x.to(device)
                if distribution == 'uniform':
                    z = torch.rand(x.size(0), timegan.seq_len, timegan.input_dim, device = device)
                elif distribution == 'normal':
                    z = torch.randn(x.size(0), timegan.seq_len, timegan.input_dim, device = device)
                else: 
                    z = student_t.sample((x.size(0), timegan.seq_len, timegan.input_dim)).to(device)

                step_g_loss_u, step_g_loss_s, step_g_loss_v = timegan.train_generator(x, z)
                g_u_epoch_loss += step_g_loss_u.item()
                g_s_epoch_loss += step_g_loss_s.item()
                g_v_epoch_loss += step_g_loss_v.item()
                e_epoch_loss += timegan.train_embedder(x).item()

        for x in train_loader:
            x = x.to(device)
            if distribution == 'uniform':
                z = torch.rand(x.size(0), timegan.seq_len, timegan.input_dim, device = device)
            elif distribution == 'normal':
                z = torch.randn(x.size(0), timegan.seq_len, timegan.input_dim, device = device)
            else:
                z = student_t.sample((x.size(0), timegan.seq_len, timegan.input_dim)).to(device)

            step_d_loss = timegan.get_discriminator_loss(x, z).item()
            d_epoch_loss += step_d_loss
            if step_d_loss > 0.15:
                timegan.train_discriminator(x, z)

        gen_steps = 2 * len(train_loader)

        print(
            f"Epoch {epoch+1} | "
            f"G_u: {g_u_epoch_loss / gen_steps:.4f} | "
            f"G_s: {g_s_epoch_loss / gen_steps:.4f} | "
            f"G_v: {g_v_epoch_loss / gen_steps:.4f} | "
            f"E: {e_epoch_loss / gen_steps:.4f} | "
            f"D: {d_epoch_loss / len(train_loader):.4f}"
        )

    print(f'embedding loss = {final_e_loss}')
    print(f'supervisor loss = {final_g_loss}')

    if original:
        output_dir = SAVED_MODELS_DIR / 'original' / distribution
    else:
        output_dir = SAVED_MODELS_DIR / 'timegan_plus' / distribution

    output_dir.mkdir(parents = True, exist_ok = True)
    
    torch.save(timegan.state_dict(), output_dir / f'seq_len_{seq_len}.pth')

def main():
    train_timegan()

if __name__ == '__main__':
    main()