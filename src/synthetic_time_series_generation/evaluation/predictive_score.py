from src.synthetic_time_series_generation.evaluation.evaluation_net import Evaluation_Net
from utils.paths import MODEL_CONFIG, TRAINING_CONFIG, PROCESSED_DATA_DIR, GENERATED_DATA_DIR, DISCRIMINATIVE_SCORE, PREDICTIVE_SCORE
import numpy as np
from torch.utils.data import DataLoader
from utils.device import get_device
import torch
import json
import torch.nn as nn
from utils.config import load_config
from src.synthetic_time_series_generation.evaluation.evaluation_dataset import Evaluation_Dataset

def get_predictive_score(real, generated, model_config, training_config, method):
    if (method == 'garch'):     #garch esete
        x_train = generated[:, :-1]
        y_train = generated[:, 1:]

        x_test = real[:, :-1]
        y_test = real[:, 1:]
    else:                                   #timegan esete
        x_train = generated[:, :-1, :-1]
        y_train = generated[:, 1:, -1]

        x_test = real[:, :-1, :-1]
        y_test = real[:, 1:, -1]

    train_dataset = Evaluation_Dataset(x_train, y_train)
    test_dataset = Evaluation_Dataset(x_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size = training_config['evaluation_batch_size'], shuffle = True)
    test_loader = DataLoader(test_dataset, batch_size = training_config['evaluation_batch_size'], shuffle = False)

    device = get_device()

    if method == 'garch':
        input_dim = 1
    else:
        input_dim = x_train.shape[-1]

    predictor = Evaluation_Net(input_dim, model_config['evaluation_hidden_dim'], model_config['evaluation_models_num_layers'], sequence_output = True).to(device)

    mae = nn.L1Loss()

    optimizer = torch.optim.Adam(predictor.parameters(), lr = training_config['learning_rate'])

    predictor.train()

    for epoch in range(training_config['predictive_evaluation_epoch']):
        epoch_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()

            if method == 'garch':
                x = x.unsqueeze(-1)

            x = x.to(device)
            y = y.to(device)

            prediction = predictor(x)
            loss = mae(prediction.squeeze(-1), y)
            epoch_loss += loss.item()

            loss.backward()
            optimizer.step()

        print(f'Epoch {epoch+1}: {epoch_loss / len(train_loader):.4f} loss')

    predictor.eval()

    total_mae = 0.0

    with torch.no_grad():
        for x, y in test_loader:
            if method == 'garch':
                x = x.unsqueeze(-1)

            x = x.to(device)
            y = y.to(device)

            prediction = predictor(x)
            loss = mae(prediction.squeeze(-1), y)
            total_mae += loss.item()

    score = total_mae / len(test_loader)

    return float(score)

def get_average_predictive_score(real_data, generated_data, method):
    model_config = load_config(MODEL_CONFIG)
    training_config = load_config(TRAINING_CONFIG)

    iterations = training_config['evaluation_iterations']

    scores = np.empty(iterations, dtype = np.float32)

    for i in range(iterations):
        scores[i] = get_predictive_score(real_data, generated_data, model_config, training_config, method)
        
    average_score = scores.mean()
    std_score = scores.std()

    result = {
        'average_predictive_score': float(average_score),
        "std_predictive_score": float(std_score),
        'scores': scores.tolist()
    }

    print(f'Average predictive score: {average_score:.4f} ± {std_score:.4f}')

    return result