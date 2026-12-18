from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np
from utils.paths import T_SNE_DIR, TRAINING_CONFIG, PROCESSED_DATA_DIR, GENERATED_DATA_DIR, PCA_DIR, UMAP_DIR, MODEL_CONFIG
from utils.config import load_config
import umap
from pathlib import Path

def plot_tsne(real: np.ndarray, generated: np.ndarray, n_sample: int, output_dir: Path, method: str, distribution: str):
    data = np.concatenate([real, generated], axis = 0)

    embedding = TSNE(random_state = 42).fit_transform(data)

    plt.figure(figsize = (8, 8))

    plt.scatter(embedding[:n_sample, 0], embedding[:n_sample, 1], alpha = 0.5, label = 'Valós')
    plt.scatter(embedding[n_sample:, 0], embedding[n_sample:, 1], alpha = 0.5, label = 'Generált')

    plt.xticks([])
    plt.yticks([])

    plt.tight_layout()
    plt.savefig(output_dir / f'{method}_{distribution}_tsne.pdf')
    plt.close()

def plot_pca(real: np.ndarray, generated: np.ndarray, output_dir: Path, method: str, distribution: str):
    pca = PCA(n_components = 2)
    pca.fit(real)
    pca_real = pca.transform(real)
    pca_generated = pca.transform(generated)

    plt.figure(figsize = (8, 8))

    plt.scatter(pca_real[:,0], pca_real[:,1], alpha = 0.5, label = 'Valós')
    plt.scatter(pca_generated[:,0], pca_generated[:,1], alpha = 0.5, label = 'Generált')

    plt.xticks([])
    plt.yticks([])

    plt.tight_layout()
    plt.savefig(output_dir / f'{method}_{distribution}_pca.pdf')
    plt.close()

def plot_umap(real: np.ndarray, generated: np.ndarray, n_sample: int, output_dir: Path, method: str, distribution: str):
    data = np.concatenate((real, generated), axis = 0)

    reducer = umap.UMAP(n_components = 2, random_state = 42)

    embedding = reducer.fit_transform(data)

    plt.figure(figsize = (8, 8))

    plt.scatter(embedding[:n_sample, 0], embedding[:n_sample, 1], alpha = 0.5, label = 'Valós')
    plt.scatter(embedding[n_sample:, 0], embedding[n_sample:, 1], alpha = 0.5, label = 'Generált')

    plt.xticks([])
    plt.yticks([])

    plt.tight_layout()
    plt.savefig(output_dir / f'{method}_{distribution}_umap.pdf')
    plt.close()

def get_evaluation_visualizations(real_data: np.ndarray, generated_data: np.ndarray, output_dir: Path, method: str, distribution: str):
    n_sample = min(1000, len(real_data))
    idx = np.random.permutation(len(real_data))[:n_sample]

    if method == 'garch':
        real = real_data[idx]
        generated = generated_data[idx]
    else:
        real = real_data[idx].mean(axis = 2)
        generated = generated_data[idx].mean(axis = 2)

    plot_tsne(real, generated, n_sample, output_dir, method, distribution)
    plot_pca(real, generated, output_dir, method, distribution)
    plot_umap(real, generated, n_sample, output_dir, method, distribution)
    
def get_visualizations():
    generated_datas = {
        'garch': {
            'data': 'garch_student_t_sliced_up.npy',
            'file_name': 'garch_student_t',
            'distribution': 'student_t'
        },
        'timegan_extrapolalt': {
            'data': 'GOOG_2009_2019_extrapolalt_normal_128_seq_len_sliced_up.npy',
            'file_name': 'timegan_extrapolalt_normal',
            'distribution': 'normal'
        },
        'timegan_plus': {
            'data': 'GOOG_2009_2019_normal.npy',
            'file_name': 'timegan_plus_normal',
            'distribution': 'normal'
        }
    }

    print('real_data:')
    real_data = np.load(PROCESSED_DATA_DIR / 'GOOG_2009_2019.npy')
    print(real_data.shape)
    print(real_data[:10])

    for method, values in generated_datas.items():
        print(f'method: {method}')
        generated_data = np.load(GENERATED_DATA_DIR / values['data'])
        print(generated_data.shape)
        if method == 'timegan_plus':    
            generated_data = generated_data[0]
            print(generated_data.shape)
        print(generated_data[:10])

        visualize(generated_data, values['file_name'], method, values['distribution'])