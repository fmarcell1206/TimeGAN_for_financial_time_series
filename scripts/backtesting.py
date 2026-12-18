from src.backtesting.indicators import ChaikinMoneyFlow
from src.backtesting.strategies import SMACrossStrategy
from utils.paths import GENERATED_DATA_DIR, TRAINING_CONFIG, BACKTESTING, RAW_DATA_DIR, OUTPUTS_DIR
from utils.config import load_config
import numpy as np
from src.backtesting.metrics import calculate_metrics, plot_equities, plot_trades_and_indicators
from src.backtesting.trade_statistics import calculate_trade_statistics
import json
from src.backtesting.account import Account
from tqdm import tqdm

def backtest():
    training_config = load_config(TRAINING_CONFIG)

    generated_data = np.load(GENERATED_DATA_DIR / 'garch' / 'student_t' / 'prices.npy')
    
    real_data = np.load(RAW_DATA_DIR / 'data.npy')[:, 4]

    real_data = np.expand_dims(real_data, axis = 0)

    data = np.concatenate((real_data, generated_data), axis = 0)

    all_equities = [] 
    all_metrics = []
    all_trade_statistics = []

    for i in tqdm(range(len(data)), desc = "Backtesting"):
        sample = data[i]

        strategy = SMACrossStrategy(sample)
        signals, short_term_sma_values, long_term_sma_values = strategy.generate_signals()

        account = Account(sample)

        equity, trades, trade_returns, lengths, actions = account.run_strategy(signals)

        metrics = calculate_metrics(equity, sample)

        trade_stats = calculate_trade_statistics(trades, trade_returns, lengths, len(equity))

        all_equities.append(equity)
        all_metrics.append(metrics)
        all_trade_statistics.append(trade_stats)

        if i == 1:
            #plot_equities(equity)
            plot_trades_and_indicators(sample, actions, short_term_sma_values, long_term_sma_values)

            output_dir = BACKTESTING
            output_dir.mkdir(parents = True, exist_ok = True)

            with open(BACKTESTING / 'single_sample_metrics_and_statistics.json', 'w') as f:
                json.dump(metrics | trade_stats, f, indent = 4)

    all_equities = np.asarray(all_equities)

    avg_metrics = {
        key: float(np.mean([m[key] for m in all_metrics]))
        for key in all_metrics[0]
    }

    std_metrics = {
        key: float(np.std([m[key] for m in all_metrics]))
        for key in all_metrics[0]
    }

    avg_trade_statistics = {
        key: float(np.mean([s[key] for s in all_trade_statistics]))
        for key in all_trade_statistics[0]
    }

    std_trade_statistics = {
        key: float(np.std([s[key] for s in all_trade_statistics]))
        for key in all_trade_statistics[0]
    }

    with open(BACKTESTING / 'avg_metrics_and_trade_statictics.json', 'w') as f:
        json.dump(avg_metrics | avg_trade_statistics , f, indent = 4)

    with open(BACKTESTING / 'std_metrics_and_trade_statictics.json', 'w') as f:
        json.dump(std_metrics | std_trade_statistics, f, indent = 4)

    results = {
        "equities": all_equities,
        "metrics": all_metrics,
        "trade_statistics": all_trade_statistics,
        "average_metrics": avg_metrics,
        "std_metrics": std_metrics,
        "average_trade_statistics": avg_trade_statistics,
        "std_trade_statistics": std_trade_statistics
    }

    print("\nAverage Performance Metrics")
    print(avg_metrics) 

    print("\nAverage Trade Statistics")
    print(avg_trade_statistics)

    plot_equities(all_equities)

    return results

def main():
    backtest()

if __name__ == '__main__':
    main()