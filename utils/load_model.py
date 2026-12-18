from src.synthetic_time_series_generation.timegan.model import TimeGAN
import torch
from utils.paths import SAVED_MODELS_DIR

def load_timegan(model_config, training_config, device, seq_len, seq_len_to_generate, original, distribution, n_sequences):
    model = TimeGAN(
        model_config["input_dim"],
        model_config["hidden_dim"],
        model_config["latent_dim"],
        model_config["num_layers"],
        seq_len,
        training_config["batch_size"],
        training_config["gamma"],
        training_config["learning_rate"],
        device,
        seq_len_to_generate,
        original,
        distribution,
        n_sequences
    )

    if original:
        state_dict = torch.load(SAVED_MODELS_DIR / 'original' / distribution / f'seq_len_{seq_len}.pth', map_location = device, weights_only = True)
    else:
        state_dict = torch.load(SAVED_MODELS_DIR / 'timegan_plus' / distribution / f'seq_len_{seq_len}.pth', map_location = device, weights_only = True)

    model.load_state_dict(state_dict)
    model.eval()

    return model