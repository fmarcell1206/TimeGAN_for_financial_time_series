import numpy as np
from utils.paths import BACKTESTING
import json

def calculate_trade_statistics(trades: np.ndarray, trade_returns: np.ndarray, lengths: np.ndarray, total_days: int) -> dict:

    trades = np.asarray(trades, dtype = np.float32)
    trade_returns = np.asarray(trade_returns, dtype = np.float32)
    lengths = np.asarray(lengths, dtype = np.int32)

    n_trades = len(trades)

    if n_trades == 0:
        return {
            "number_of_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "average_profit": 0.0,
            "average_loss": 0.0,
            "largest_winner": 0.0,
            "largest_loser": 0.0,
            "expectancy": 0.0,
            "average_holding_period": 0.0,
            "min_holding_time": 0,
            "max_holding_time": 0,
            "exposure": 0.0,
        }

    winners = trades[trades > 0]
    losers = trades[trades < 0]

    gross_profit = winners.sum()
    gross_loss = -losers.sum()

    avg_trade_statistics = {
        "number_of_trades": int(n_trades),

        "win_rate": float(len(winners) / n_trades),

        "profit_factor": float(gross_profit / gross_loss if gross_loss > 0 else np.inf),

        "average_profit": float(winners.mean() if len(winners) > 0 else 0.0),

        "average_loss": float(losers.mean() if len(losers) > 0 else 0.0),

        "largest_winner": float(winners.max() if len(winners) > 0 else 0.0),

        "largest_loser": float(losers.min() if len(losers) > 0 else 0.0),

        "expectancy": float(trade_returns.mean() if len(trade_returns) > 0 else 0.0),

        "average_holding_period": float(lengths.mean() if len(lengths) > 0 else 0.0),

        "min_holding_time": int(lengths.min() if len(lengths) > 0 else 0),

        "max_holding_time": int(lengths.max() if len(lengths) > 0 else 0),

        "exposure": float(lengths.sum() / total_days if total_days > 0 else 0.0)
    }

    return avg_trade_statistics