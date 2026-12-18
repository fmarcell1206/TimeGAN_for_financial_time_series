import numpy as np
from utils.paths import OUTPUTS_DIR, BACKTESTING
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme() 

def calculate_metrics(portfolio: np.ndarray, sample: np.ndarray, risk_free_rate: float = 0.05) -> dict:
    portfolio_returns = np.diff(portfolio) / portfolio[:-1]
    benchmark_returns = np.diff(sample) / sample[:-1]      #buy and hold returns

    #ROI
    roi = (portfolio[-1] - portfolio[0]) / portfolio[0]

    #Maximum Drawdown
    running_max = np.maximum.accumulate(portfolio)
    drawdown = (portfolio - running_max) / running_max
    mdd = drawdown.min()

    #Standard deviation
    std = np.std(portfolio_returns, ddof = 1)

    #Sharpe ratio
    rf_daily = risk_free_rate / 252
    excess_returns = portfolio_returns - rf_daily

    sharpe = np.sqrt(252) * np.mean(excess_returns) / std

    #Sortino ratio
    downside = np.minimum(0, excess_returns)
    downside_std = np.sqrt(np.mean(downside ** 2))

    sortino = np.sqrt(252) * np.mean(excess_returns) / downside_std

    #Beta
    covariance = np.cov(portfolio_returns, benchmark_returns)

    beta = covariance[0, 1] / covariance[1, 1]

    #R-squared
    correlation = np.corrcoef(portfolio_returns, benchmark_returns)[0, 1]
    r_squared = correlation ** 2

    return {
        "ROI": float(roi),
        "MDD": float(mdd),
        "Beta": float(beta),
        "Sharpe Ratio": float(sharpe),
        "Standard Deviation": float(std),
        "R Squared": float(r_squared),
        "Sortino Ratio": float(sortino)
    }

def plot_equities(equities: np.ndarray, single: bool = False):
    plt.figure(figsize=(12, 6)) 

    for i in range(equities.shape[0]):
        if i == 0:
            plt.plot(equities[i], alpha = 0.7, label = 'Valós idősoron', color = 'black')
        else:
            plt.plot(equities[i], alpha = 0.7, label = 'Generált idősoron')

    plt.xlabel("Napok")
    plt.ylabel("Egyenleg")
    plt.title("Egyenlegek")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    output_dir = BACKTESTING
    output_dir.mkdir(parents = True, exist_ok = True)

    if single:
        plt.savefig(output_dir / "single_equity.pdf")
    else:
        plt.savefig(output_dir / "equities.pdf")
    
    plt.close()

def plot_trades_and_indicators(price, actions, short_term_sma_values, long_term_sma_values):
    plt.figure(figsize=(12, 6)) 

    plt.plot(price[:1000], alpha = 0.7, label = 'Generált idősor')
    plt.plot(short_term_sma_values[:1000], alpha = 0.7, label = 'Rövid egyszerű mozgóátlag')
    plt.plot(long_term_sma_values[:1000], alpha = 0.7, label = 'Hosszú egyszerű mozgóátlag')

    down_traingular = '\u25bc'
    up_triangular = '\u25b2'

    plt.text(0, 13.2, 'Nyitás', fontsize = 22, ha = 'left', color = 'black')
    plt.text(0, 13.3, f'{down_traingular} ', fontsize = 22, ha = 'right', color = 'green')

    plt.text(0, 12.2, 'Lezárás', fontsize = 22, ha = 'left', color = 'black')
    plt.text(0, 12.3, f'{up_triangular} ', fontsize = 22, ha = 'right', color = 'red')

    for i in range(1000):
        if actions[i] == 1:
            plt.text(i, price[i] + 0.5, down_traingular, fontsize = 16, ha = 'center', color = 'green')
        elif actions[i] == 2:
            plt.text(i, price[i] - 0.5, up_triangular, fontsize = 16, ha = 'center', color = 'red')
    
    '''
    plt.xlabel('Napok', fontsize = 22, labelpad = 10, fontstyle = 'italic')
    plt.ylabel('Korrigált záróár', fontsize = 22, labelpad = 10, fontstyle = 'italic')
    plt.tick_params(axis = 'both', labelsize = 20)
    #plt.title('TimeGAN, egyenletes, extrapolálás, 24 hosszú ablakok', fontsize = 22, fontstyle = 'italic', fontweight = 'bold', pad = 20)
    plt.grid(True)
    plt.legend(fontsize = 12)
    plt.tight_layout()
    '''

    plt.xlabel('Napok', fontsize = 22, labelpad = 10, fontstyle = 'italic')
    plt.ylabel('Korrigált záróár', fontsize = 22, labelpad = 10, fontstyle = 'italic')
    #plt.title('Kereskedések')
    plt.tick_params(axis = 'both', labelsize = 20)
    plt.grid(True)
    plt.legend(fontsize = 16)
    plt.tight_layout()

    output_dir = BACKTESTING
    output_dir.mkdir(parents = True, exist_ok = True)

    plt.savefig(output_dir / "trades_and_signals.pdf")
    
    plt.close()

def main():
    calculate_metrics()

if __name__ == '__main__':
    main()