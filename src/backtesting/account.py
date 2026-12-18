import numpy as np
from src.backtesting.strategies import Strategy

class Account():
    def __init__(self, data: np.ndarray, capital: float = 1000.0, risk: float = 0.1, fee: float = 0.001):
        self.original_capital = capital
        self.capital = capital
        self.risk = risk
        self.fee = fee
        self.stocks = 0
        self.adj_close = data
        self.n_data = data.shape[0]

    def run_strategy(self, signals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        portfolio = np.zeros(self.n_data, dtype = np.float32)
        capital_values = np.zeros(self.n_data, dtype = np.float32)
        trades = []
        lengths = [] 
        trade_returns = []
        actions = np.zeros(self.n_data, dtype = np.float32)

        for i in range(signals.shape[0]):
            if signals[i] == 1 and self.capital > 0.0:
                actions[i] = 1
                position_buy_price = self.capital * self.risk
                fee_paid = position_buy_price * self.fee
                self.capital -= position_buy_price
                self.stocks += (position_buy_price - fee_paid) / self.adj_close[i]

                trades.append(position_buy_price)
                lengths.append(i)
            elif signals[i] == 2 and self.stocks > 0.0:
                actions[i] = 2
                position_sell_price = self.stocks * self.adj_close[i]
                fee_paid = position_sell_price * self.fee
                self.capital += (position_sell_price - fee_paid)
                self.stocks = 0

                profit = position_sell_price - fee_paid - trades[-1]
                trade_returns.append(profit / trades[-1])
                trades[-1] = profit
                lengths[-1] = i - lengths[-1]

            capital_values[i] = self.capital
            portfolio[i] = self.stocks * self.adj_close[i]

        if self.stocks > 0:
            actions[-1] = 2
            position_sell_price = self.stocks * self.adj_close[-1]
            fee_paid = position_sell_price * self.fee
            self.capital += (position_sell_price - fee_paid)
            self.stocks = 0
            portfolio[-1] = 0
            capital_values[-1] = self.capital
            self.capital = self.original_capital
            
            profit = position_sell_price - fee_paid - trades[-1]
            trade_returns.append(profit / trades[-1])
            trades[-1] = profit
            lengths[-1] = (self.n_data - 1) - lengths[-1]

        equity = portfolio + capital_values
            
        return equity, trades, trade_returns, lengths, actions