from src.evaluation.discriminative_score_garch import get_average_discriminative_score
from src.evaluation.predictive_score_garch import get_average_predictive_score

def main():
    get_average_discriminative_score()
    get_average_predictive_score()

if __name__ == '__main__':
    main()