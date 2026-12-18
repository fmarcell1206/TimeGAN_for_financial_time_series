import numpy as np

class ChaikinMoneyFlow():
    def __init__(self, n: int = 21):
        self.n = n

    def calculate_cmf(self, data: np.ndarray) -> np.ndarray:
        high = data[:, 1]
        low = data[:, 2]
        close = data[:, 4]
        volume = data[:, 5] 

        #Closing Location Value
        clv = ((close - low) - (high - close)) / (high - low + 1e-8)

        #Money Flow Volume
        mfv = clv * volume

        mfv_windows = np.lib.stride_tricks.sliding_window_view(mfv, self.n)
        volume_windows = np.lib.stride_tricks.sliding_window_view(volume, self.n)

        cmf_values = np.sum(mfv_windows, axis=1) / (np.sum(volume_windows, axis=1) + 1e-8)
        
        padding = np.zeros(self.n - 1, dtype=cmf_values.dtype)

        return np.concatenate((padding, cmf_values))

class SimpleMovingAverage():
    def __init__(self, n: int): 
        self.n = n

    def calculate_sma(self, data: np.ndarray) -> np.ndarray:
        adj_close = data

        sma_windows = np.lib.stride_tricks.sliding_window_view(adj_close, self.n)

        sma_values = np.mean(sma_windows, axis = 1)

        padding = np.full(self.n - 1, np.nan, dtype=sma_values.dtype)

        return np.concatenate((padding, sma_values))