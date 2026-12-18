from src.synthetic_time_series_generation.evaluation.evaluation_net import Evaluation_Net
from utils.paths import MODEL_CONFIG, TRAINING_CONFIG, PROCESSED_DATA_DIR, GENERATED_DATA_DIR, DISCRIMINATIVE_SCORE
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from utils.device import get_device
import torch
import json
import torch.nn as nn
from utils.config import load_config
from src.synthetic_time_series_generation.evaluation.evaluation_dataset import Evaluation_Dataset
from sklearn.metrics import accuracy_score

def get_discriminative_score(data, labels, model_config, training_config, method):
    train_data, test_data, train_labels, test_labels = train_test_split(data, labels, test_size = 0.2, shuffle = True)

    train_dataset = Evaluation_Dataset(train_data, train_labels)
    test_dataset = Evaluation_Dataset(test_data, test_labels)

    train_loader = DataLoader(train_dataset, batch_size = training_config['evaluation_batch_size'], shuffle = True)
    test_loader = DataLoader(test_dataset, batch_size = training_config['evaluation_batch_size'], shuffle = False)

    device = get_device()

    if method == 'garch':
        input_dim = 1
    else:
        input_dim = data.shape[-1]

    classifier = Evaluation_Net(input_dim, model_config['evaluation_hidden_dim'], model_config['evaluation_models_num_layers']).to(device)

    bce = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(classifier.parameters(), lr = training_config['learning_rate'])

    classifier.train()

    for epoch in range(training_config['discriminative_evaluation_epoch']):
        epoch_loss = 0.0
        for x, y in train_loader:
            if method == 'garch':
                x = x.unsqueeze(dim = -1)
            optimizer.zero_grad()

            x = x.to(device)
            y = y.to(device)

            prediction = classifier(x)
            loss = bce(prediction.squeeze(-1), y)
            epoch_loss += loss.item()

            loss.backward()
            optimizer.step()

        print(f'Epoch {epoch+1}: {epoch_loss / len(train_loader):.4f} loss')

    classifier.eval()

    predictions = []

    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            if method == 'garch':
                x = x.unsqueeze(dim = -1)

            prediction = torch.sigmoid(classifier(x))
            prediction = (prediction > 0.5).int().cpu().numpy().squeeze(-1)

            predictions.extend(prediction)

    accuracy = accuracy_score(test_labels, predictions)
    score = abs(0.5 - accuracy)

    return float(accuracy), float(score)

def get_average_discriminative_score(real_data, generated_data, method):
    model_config = load_config(MODEL_CONFIG)
    training_config = load_config(TRAINING_CONFIG)

    real_label = np.ones(len(real_data), dtype = np.float32)
    generated_label = np.zeros(len(generated_data), dtype = np.float32)

    data = np.concatenate((real_data, generated_data), axis = 0)
    labels = np.concatenate((real_label, generated_label), axis = 0)

    iterations = training_config['evaluation_iterations']

    scores = np.empty(iterations, dtype = np.float32)
    accuracies = np.empty(iterations, dtype = np.float32)

    for i in range(iterations):
        accuracies[i], scores[i] = get_discriminative_score(data, labels, model_config, training_config, method)
        
    average_score = scores.mean()
    std_score = scores.std()

    result = {
        'average_discriminative_score': float(average_score),
        "std_discriminative_score": float(std_score),
        'scores': scores.tolist(),
        'accuracies': accuracies.tolist()
    }

    print(f'Average discriminative score: {average_score:.4f} ± {std_score:.4f}')

    return result