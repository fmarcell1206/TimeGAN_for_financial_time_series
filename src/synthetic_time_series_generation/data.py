import numpy as np
import yfinance as yf
from utils.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR, VISUALIZATIONS_DIR
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()

def download_data() -> np.ndarray:
    data = yf.download(
        tickers = 'GOOG',
        start = '2009-01-01',
        end = '2019-01-01',
        interval = '1d',
        auto_adjust = False,
        progress = True
    )

    if data.columns.nlevels > 1:
        data.columns = data.columns.get_level_values(0)

    data = data[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    data = data.rename(columns = {'Adj Close': 'Adj_Close'}).to_numpy()
    
    output_dir = RAW_DATA_DIR
    output_dir.mkdir(parents = True, exist_ok = True)
    np.save(output_dir / 'data.npy', data)

    log_return_data = np.diff(np.log(data), axis = 0)
    assert log_return_data.shape[0] == data.shape[0] - 1
    output_dir = PROCESSED_DATA_DIR
    output_dir.mkdir(parents = True, exist_ok = True)
    np.save(output_dir / 'log_return.npy', log_return_data)

    log_return_data_sliced_up = slicing_up(np.expand_dims(log_return_data, axis = 0), 24)
    np.save(output_dir / 'log_return_seq_len_24.npy', log_return_data_sliced_up)

    return log_return_data

def transform_from_log_return_to_price_form(log_return_data: np.ndarray) -> np.ndarray:
    raw_data_start = np.load(RAW_DATA_DIR / 'data.npy')[0]
    if len(log_return_data.shape) == 2:
        prices = np.empty((log_return_data.shape[0], log_return_data.shape[1] + 1))
        start_price = raw_data_start[-2]

        for i in range(log_return_data.shape[0]):
            prices[i] = np.concatenate([[start_price], start_price * np.exp(np.cumsum(log_return_data[i]))])

    if len(log_return_data.shape) == 3:
        prices = np.empty((log_return_data.shape[0], log_return_data.shape[1] + 1, log_return_data.shape[2]))
        start_price = raw_data_start[:-1]

        for i in range(log_return_data.shape[0]):
            transposed = log_return_data[i].T
            temp = np.empty((log_return_data.shape[2], log_return_data.shape[1] + 1), dtype = np.float32)

            for j in range(log_return_data.shape[-1]):
                temp[j] = np.concatenate([[start_price[j]], start_price[j] * np.exp(np.cumsum(transposed[j]))])

            prices[i] = temp.T

    return prices

def slicing_up(data: np.ndarray, seq_len: int) -> np.ndarray:
    n_sequences = data.shape[1] - seq_len + 1
    if len(data.shape) == 2:
        sliced_up_data = np.empty((data.shape[0], n_sequences, seq_len))
    if len(data.shape) == 3:
        sliced_up_data = np.empty((data.shape[0], n_sequences, seq_len, data.shape[2]))

    for i in range(data.shape[0]):
        for j in range(n_sequences):
            sliced_up_data[i][j] = data[i][j:j + seq_len]

    return sliced_up_data

def real_and_generated_prices_visualization(generated_data: np.ndarray, method: str, distribution: str, seq_len: int = 0):
    plt.figure(figsize = (12, 6))

    real_data = np.load(RAW_DATA_DIR / 'data.npy')[:, -2]
    plt.plot(real_data, alpha = 0.6, label = 'Valós idősor', color = 'black')

    for i in range(generated_data.shape[0]):
        if method == 'garch':
            current = generated_data[i]
        else:
            current = generated_data[i, :, -2]

        plt.plot(current, alpha = 0.6, label = 'Generált idősor')

    plt.xlabel('Napok', fontsize = 22, labelpad = 10, fontstyle = 'italic')
    plt.ylabel('Korrigált záróár', fontsize = 22, labelpad = 10, fontstyle = 'italic')
    plt.tick_params(axis = 'both', labelsize = 20)
    plt.grid(True)
    plt.legend(fontsize = 12)
    plt.tight_layout()

    output_dir = VISUALIZATIONS_DIR / method / distribution
    output_dir.mkdir(parents = True, exist_ok = True)

    if seq_len != 0:
        plt.savefig(output_dir / f'{method}_{distribution}_{seq_len}_seq_len.pdf')
    else:
        plt.savefig(output_dir / f'{method}_{distribution}.pdf')

    plt.close()