from numpy.random import default_rng
from arch.univariate import ConstantMean, GARCH, StudentsT, Normal
from typing import Literal
import numpy as np
from utils.paths import RAW_DATA_DIR, SAVED_MODELS_DIR, GENERATED_DATA_DIR

def garch_simulation(log_return_data: np.ndarray, distribution: Literal['normal', 'student_t'] = 'student_t', n_samples: int = 10) -> np.ndarray:
    log_return_adj_close = 100 * log_return_data[:, -2]

    data = np.load(RAW_DATA_DIR / 'data.npy')
    print(data.shape)
    adj_close = np.log(data[:, -2])
    returns = 100 * np.diff(adj_close)

    model = ConstantMean(returns)
    model.volatility = GARCH()

    rng = default_rng(42)
    model.distribution = StudentsT(seed = rng) if distribution == 'student_t' else Normal(seed = rng)

    fitted_model = model.fit(update_freq = 0)
    
    output_dir = SAVED_MODELS_DIR / 'garch' / distribution
    output_dir.mkdir(parents = True, exist_ok = True)
    with open(output_dir / 'garch_fitted_model.txt', 'w') as f:
        f.write(str(fitted_model.summary()))

    generated_data = np.empty((n_samples, len(log_return_adj_close)), dtype = np.float32)

    for i in range(n_samples):
        generated_data[i] = model.simulate(fitted_model.params, len(log_return_adj_close))['data'].to_numpy()

    generated_data = generated_data / 100

    return generated_data