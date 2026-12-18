import numpy as np
from src.backtesting.indicators import SimpleMovingAverage
from abc import ABC, abstractmethod

'''
Signals meaning:
0: there is no signals (if there is an open position then need to update the portfolios value based on the positions value)
1: buy signal
2: sell signal
'''

'''
class CMFOnlyStrategy():
    def __init__(self, account: Account, data: np.ndarray, buy_signal: float = 0.25, sell_signal: float = -0.25):
        self.account = account
        self.data = data
        self.buy_signal = buy_signal
        self.sell_signal = sell_signal

    def trade(self) -> np.ndarray:
        for row in self.data:
            if (row[6] >= self.buy_signal and self.account.stocks == 0):
                self.account.buy(row[3])
            elif (row[6] <= self.sell_signal and self.account.stocks > 0):
                self.account.sell(row[3])

            self.account.update_portfolio(row[3])

        return np.array(self.account.portfolio)
'''

class Strategy(ABC):
    def __init__(self, data: np.ndarray):
        self.data = data

    @abstractmethod
    def generate_signals(self) -> np.ndarray: 
        pass


class SMACrossStrategy(Strategy):
    '''
    There are a short and a long term Simple Moving Averages (SMA) and when they cross each other a signal is generated.

    Only long strategy.
    '''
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