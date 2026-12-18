from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIGS = PROJECT_ROOT / 'configs'
SEED_CONFIG = CONFIGS / 'seed.yaml'
ORIGINAL_TIME_SERIES_CONFIG = CONFIGS / 'original_time_series_config.yaml'
MODEL_CONFIG = CONFIGS / 'model.yaml'
TRAINING_CONFIG = CONFIGS / 'training.yaml'

DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
GENERATED_DATA_DIR = DATA_DIR / 'generated'

OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
SAVED_MODELS_DIR = OUTPUTS_DIR / 'models'
VISUALIZATIONS_DIR = OUTPUTS_DIR / 'visualizations'
T_SNE_DIR = OUTPUTS_DIR / 'visualizations' / 't_snes'
PCA_DIR = OUTPUTS_DIR / 'visualizations' / 'pcas'
UMAP_DIR = OUTPUTS_DIR / 'visualizations' / 'umaps'
EVALUATION_DIR = OUTPUTS_DIR / 'evaluation'
DISCRIMINATIVE_SCORE = OUTPUTS_DIR / 'evaluation' / 'discriminative_scores'
PREDICTIVE_SCORE = OUTPUTS_DIR / 'evaluation' / 'predictive_scores'

BACKTESTING = OUTPUTS_DIR / 'backtesting'

if __name__ == '__main__':
    print(PROJECT_ROOT)