import numpy as np
from src.backtesting.indicators import SimpleMovingAverage
from abc import ABC, abstractmethod

class Strategy(ABC):
    def __init__(self, data: np.ndarray):
        self.data = data

    @abstractmethod
    def generate_signals(self) -> np.ndarray: 
        pass

class SMACrossStrategy(Strategy):
    def __init__(self, data: np.ndarray, short_term: int = 15, long_term: int = 50):
        super().__init__(data)
        self.short_term = short_term
        self.short_term_sma = SimpleMovingAverage(short_term)
        self.short_term_sma_values = self.short_term_sma.calculate_sma(data)

        self.long_term = long_term 
        self.long_term_sma = SimpleMovingAverage(long_term)
        self.long_term_sma_values = self.long_term_sma.calculate_sma(data)

        assert self.short_term_sma_values.shape == self.long_term_sma_values.shape

        self.signals = np.zeros(self.short_term_sma_values.shape[0], dtype = np.int32)

    def generate_signals(self) -> np.ndarray:
        for i in range(self.long_term, self.short_term_sma_values.shape[0]):
            if (self.short_term_sma_values[i - 1] < self.long_term_sma_values[i - 1]) and (self.short_term_sma_values[i] > self.long_term_sma_values[i]):
                self.signals[i] = 1
            elif (self.short_term_sma_values[i - 1] > self.long_term_sma_values[i - 1]) and (self.short_term_sma_values[i] < self.long_term_sma_values[i]):
                self.signals[i] = 2

        return self.signals, self.short_term_sma_values, self.long_term_sma_values