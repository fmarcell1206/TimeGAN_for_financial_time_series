from utils.paths import PROCESSED_DATA_DIR, TRAINING_CONFIG, MODEL_CONFIG, GENERATED_DATA_DIR, RAW_DATA_DIR
from utils.config import load_config
import numpy as np
from utils.device import get_device
from utils.load_model import load_timegan
from tqdm import tqdm

def sampling(seq_len: int, seq_len_to_generate: int, original: bool, distribution: str, n_sequences: int, n_sample: int):
    model_config = load_config(MODEL_CONFIG)
    training_config = load_config(TRAINING_CONFIG)

    device = get_device()

    timegan = load_timegan(model_config, training_config, device, seq_len, seq_len_to_generate, original, distribution, n_sequences)

    generated_data = timegan.sample(n_sample)

    return generated_data