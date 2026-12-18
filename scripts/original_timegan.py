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

def run_original_timegan(distribution: str, seq_len: int):
    set_seed(42)

    #data loading
    data_file = PROCESSED_DATA_DIR / 'log_return.npy'

    if data_file.exists():
        log_return_data = np.load(data_file)
    else:
        log_return_data = download_data()

    #training and generation
    if not (SAVED_MODELS_DIR / 'original' / distribution / f'seq_len_{seq_len}.pth').exists():
        if (PROCESSED_DATA_DIR / f'log_return_seq_len_{seq_len}.npy').exists():
            log_return_data_sliced_up = np.load(PROCESSED_DATA_DIR / f'log_return_seq_len_{seq_len}.npy')
        else:
            log_return_data_sliced_up = slicing_up(np.expand_dims(log_return_data, axis = 0), seq_len)
            np.save(PROCESSED_DATA_DIR / f'log_return_seq_len_{seq_len}.npy', log_return_data_sliced_up)

        train_timegan(True, seq_len, log_return_data_sliced_up[0, :, :, :-1], distribution, log_return_data.shape[0])

    n_sample = 10
    generated_data = sampling(seq_len, log_return_data.shape[0], True, distribution, log_return_data.shape[0], n_sample)

    output_dir = GENERATED_DATA_DIR / 'original_timegan' / distribution
    output_dir.mkdir(parents = True, exist_ok = True)
    np.save(output_dir / f'seq_len_{seq_len}.npy', generated_data)


    #transformations
    price_form = transform_from_log_return_to_price_form(generated_data)
    np.save(output_dir / 'prices.npy', price_form)

    sliced_up = slicing_up(generated_data, 24)
    np.save(output_dir / 'log_return_seq_len_24_sliced_up.npy', sliced_up)


    #real and generated prices visualization
    real_and_generated_prices_visualization(price_form, 'original_timegan', distribution, seq_len)

    #pca, t-sne, umap
    original_log_return_sliced_up = np.load(PROCESSED_DATA_DIR / 'log_return_seq_len_24.npy')

    output_dir = EVALUATION_DIR / 'original_timegan' / distribution / f'seq_len_{seq_len}'
    output_dir.mkdir(parents = True, exist_ok = True)

    get_evaluation_visualizations(original_log_return_sliced_up[0, :, :, :-1], sliced_up[0], output_dir, 'original_timegan', distribution)


    #discriminative, predictive scores
    discriminative_score_results = get_average_discriminative_score(original_log_return_sliced_up[0, :, :, :-1], sliced_up[0], 'original_timegan')
    with open(output_dir / 'discriminative_score.json', 'w') as f:
        json.dump(discriminative_score_results, f, indent = 4)

    predictive_score_results = get_average_predictive_score(original_log_return_sliced_up[0, :, :, :-1], sliced_up[0], 'original_timegan')
    with open(output_dir / 'predictive_score.json', 'w') as f:
        json.dump(predictive_score_results, f, indent = 4)
    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--distribution', choices = ['normal', 'student_t', 'uniform'])
    parser.add_argument('--seq_len', type = int, choices = [24, 128])

    args = parser.parse_args()

    run_original_timegan(args.distribution, args.seq_len)

if __name__ == '__main__':
    main()