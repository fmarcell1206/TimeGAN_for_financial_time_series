from utils.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR, GENERATED_DATA_DIR, EVALUATION_DIR, SAVED_MODELS_DIR
from src.synthetic_time_series_generation.data import download_data, transform_from_log_return_to_price_form, slicing_up, real_and_generated_prices_visualization
import yaml
from utils.config import load_config
import numpy as np
from src.synthetic_time_series_generation.timegan.training import train_timegan
from src.synthetic_time_series_generation.timegan.sampling import sampling
from src.synthetic_time_series_generation.evaluation.visualization import get_evaluation_visualizations
from src.synthetic_time_series_generation.evaluation.discriminative_score import get_average_discriminative_score
from src.synthetic_time_series_generation.evaluation.predictive_score import get_average_predictive_score
import json
from utils.seed import set_seed
import argparse

def run_timegan_plus(distribution: str, seq_len: int = 24):
    set_seed(42)

    #data loading
    data_file = PROCESSED_DATA_DIR / 'log_return.npy'

    if data_file.exists():
        log_return_data = np.load(data_file)
    else:
        log_return_data = download_data()

    #training and generation
    if not (SAVED_MODELS_DIR / 'timegan_plus' / distribution / f'seq_len_{seq_len}.pth').exists():
        if (PROCESSED_DATA_DIR / f'log_return_seq_len_{seq_len}.npy').exists():
            log_return_data_sliced_up = np.load(PROCESSED_DATA_DIR / f'log_return_seq_len_{seq_len}.npy')
        else:
            log_return_data_sliced_up = slicing_up(np.expand_dims(log_return_data, axis = 0), seq_len)
            np.save(output_dir / f'log_return_seq_len_{seq_len}.npy', log_return_data_sliced_up)

        train_timegan(False, seq_len, log_return_data_sliced_up[0, :, :, :-1], distribution, seq_len, log_return_data_sliced_up.shape[1])
    else:
        log_return_data_sliced_up = np.load(PROCESSED_DATA_DIR / f'log_return_seq_len_{seq_len}.npy')

    n_sample = 10
    generated_data = sampling(seq_len, seq_len, False, distribution, log_return_data_sliced_up.shape[1], n_sample)

    output_dir = GENERATED_DATA_DIR / 'timegan_plus' / distribution
    output_dir.mkdir(parents = True, exist_ok = True)
    np.save(output_dir / f'seq_len_{seq_len}_sliced_up.npy', generated_data)

    #unifying into 1 long sequence
    log_return_unified = np.empty((generated_data.shape[0], log_return_data.shape[0], generated_data.shape[-1]), dtype = np.float32)
    for i in range(generated_data.shape[0]):
        log_return_unified[i] = np.concatenate((generated_data[i, 0], generated_data[i, 1:, -1]))

    np.save(output_dir / f'log_return_{seq_len}.npy', log_return_unified)

    #transformations
    price_form = transform_from_log_return_to_price_form(log_return_unified)
    np.save(output_dir / 'prices.npy', price_form)

    #real and generated prices visualization
    real_and_generated_prices_visualization(price_form, 'timegan_plus', distribution, seq_len)
    
    #pca, t-sne, umap
    original_log_return_sliced_up = np.load(PROCESSED_DATA_DIR / 'log_return_seq_len_24.npy')

    output_dir = EVALUATION_DIR / 'timegan_plus' / distribution / f'seq_len_{seq_len}'
    output_dir.mkdir(parents = True, exist_ok = True)

    get_evaluation_visualizations(original_log_return_sliced_up[0, :, :, :-1], generated_data[0], output_dir, 'timegan_plus', distribution)

    #discriminative, predictive scores
    discriminative_score_results = get_average_discriminative_score(original_log_return_sliced_up[0, :, :, :-1], generated_data[0], 'timegan_plus')
    with open(output_dir / 'discriminative_score.json', 'w') as f:
        json.dump(discriminative_score_results, f, indent = 4)

    predictive_score_results = get_average_predictive_score(original_log_return_sliced_up[0, :, :, :-1], generated_data[0], 'timegan_plus')
    with open(output_dir / 'predictive_score.json', 'w') as f:
        json.dump(predictive_score_results, f, indent = 4)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--distribution', choices = ['normal', 'student_t', 'uniform'])

    args = parser.parse_args()

    run_timegan_plus(args.distribution)

if __name__ == '__main__':
    main()