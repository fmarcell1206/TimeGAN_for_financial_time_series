from utils.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR, GENERATED_DATA_DIR, EVALUATION_DIR
from src.synthetic_time_series_generation.data import download_data, transform_from_log_return_to_price_form, slicing_up, real_and_generated_prices_visualization
import yaml
from utils.config import load_config
import numpy as np
from src.synthetic_time_series_generation.garch_simulation import garch_simulation
from src.synthetic_time_series_generation.evaluation.visualization import get_evaluation_visualizations
from src.synthetic_time_series_generation.evaluation.discriminative_score import get_average_discriminative_score
from src.synthetic_time_series_generation.evaluation.predictive_score import get_average_predictive_score
import json
from utils.seed import set_seed
import argparse

def run_garch(distribution: str):
    set_seed(42)

    #data loading
    data_file = PROCESSED_DATA_DIR / 'log_return.npy'

    if data_file.exists():
        log_return_data = np.load(data_file)
    else:
        log_return_data = download_data()

    #model fitting and generation
    generated_data = garch_simulation(log_return_data, distribution)

    output_dir = GENERATED_DATA_DIR / 'garch' / distribution
    output_dir.mkdir(parents = True, exist_ok = True)

    np.save(output_dir / 'log_return.npy', generated_data)

    #transformations
    price_form = transform_from_log_return_to_price_form(generated_data)
    np.save(output_dir / 'prices.npy', price_form)

    sliced_up = slicing_up(generated_data, 24)
    np.save(output_dir / 'log_return_seq_len_24.npy', sliced_up)

    #real and generated prices visualization
    real_and_generated_prices_visualization(price_form, 'garch', distribution)

    #pca, t-sne, umap
    original_log_return_sliced_up = np.load(PROCESSED_DATA_DIR / 'log_return_seq_len_24.npy')

    output_dir = EVALUATION_DIR / 'garch' / distribution
    output_dir.mkdir(parents = True, exist_ok = True)

    get_evaluation_visualizations(original_log_return_sliced_up[0, :, :, -2], sliced_up[0], output_dir, 'garch', distribution)

    print()

    #discriminative, predictive scores
    discriminative_score_results = get_average_discriminative_score(original_log_return_sliced_up[0, :, :, -2], sliced_up[0], 'garch')
    with open(output_dir / 'discriminative_score.json', 'w') as f:
        json.dump(discriminative_score_results, f, indent = 4)

    predictive_score_results = get_average_predictive_score(original_log_return_sliced_up[0, :, :, -2], sliced_up[0], 'garch')
    with open(output_dir / 'predictive_score.json', 'w') as f:
        json.dump(predictive_score_results, f, indent = 4)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--distribution", choices = ["normal", "student_t"], default = "student_t")

    args = parser.parse_args()

    run_garch(args.distribution)

if __name__ == '__main__':
    main()