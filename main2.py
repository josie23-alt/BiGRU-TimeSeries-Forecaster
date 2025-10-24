import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset, SequentialSampler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import optuna

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Read the first 500 rows from the Excel file
file_path = 'Australia.xlsx'
data = pd.read_excel(file_path, nrows=500)

# Select required columns
base_columns = ['price', 'wind_speed', 'temperature', 'precipitation', 'dateType']
imf_columns = ['IMF1', 'IMF2', 'IMF3', 'IMF4', 'IMF5']

# Define the BiGRU network
class BiGRUModel(nn.Module):
    def __init__(self, feature_size, hidden_size, num_layers, output_size):
        super(BiGRUModel, self).__init__()
        self.feature_size = feature_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(feature_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.dropout1 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(2 * hidden_size, output_size)

    def forward(self, x):
        output, _ = self.gru(x)
        output = self.dropout1(output)
        output = self.fc1(output)
        output = output[:, -1, :]
        return output

# Define a linear transformation layer
class LinearTransform(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearTransform, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)

# Define loss calculation function
def compute_loss(original, compressed):
    k = original.shape[2]
    t = compressed.shape[2]
    # Concatenate the compressed vector with zero vectors to match the dimension of the original vector
    compressed_padded = torch.cat((compressed, torch.zeros(original.shape[0], original.shape[1], k - t).to(device)), dim=2)
    loss = torch.mean((compressed_padded - original) ** 2)
    return loss

# Define the training process for the Transfusion Network
def train_transfusion_network(data_loader, transform_layer, num_epochs=10):
    optimizer = torch.optim.Adam(transform_layer.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    for epoch in range(num_epochs):
        total_loss = 0
        for batch_sequences, _ in data_loader:
            transform_layer.train()

            optimizer.zero_grad()

            # Move data to GPU
            batch_sequences = batch_sequences.to(device)

            # Apply linear transformation
            compressed_vectors = transform_layer(batch_sequences)

            # Compute loss
            loss = compute_loss(batch_sequences, compressed_vectors)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {total_loss / len(data_loader)}')

# Define the Optuna objective function
def objective(trial):
    # Define parameter search space
    hidden_dim = trial.suggest_int('hidden_dim', 32, 256)
    num_layers = trial.suggest_int('num_layers', 1, 10)
    output_dim = 1

    # Create model instance
    model = BiGRUModel(compressed_dim, hidden_dim, num_layers, output_dim).to(device)

    # Define optimizer and loss function
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    # Train the model
    train_model(compressed_data_loader, model, optimizer, criterion, num_epochs=10)

    # Validate the model
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch_sequences, _ in compressed_data_loader:
            batch_sequences = batch_sequences.to(device)
            preds = model(batch_sequences)
            predictions.append(preds)
    predictions = torch.cat(predictions, dim=0)

    # Inverse transform the predicted and actual values
    true_labels = inverse_transform(scaler, labels.numpy(), imf_index)  # Use the current IMF index
    predicted_labels = inverse_transform(scaler, predictions.cpu().numpy().squeeze(), imf_index)  # Use the current IMF index

    # Calculate evaluation metric (MSE)
    mse = mean_squared_error(true_labels, predicted_labels)
    return mse

# Define the training process for the BiGRU model
def train_model(data_loader, model, optimizer, criterion, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for batch_sequences, batch_labels in data_loader:
            optimizer.zero_grad()
            batch_sequences = batch_sequences.to(device)
            batch_labels = batch_labels.to(device)
            predictions = model(batch_sequences)
            loss = criterion(predictions.squeeze(), batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {total_loss / len(data_loader)}')

# Define inverse normalization function
def inverse_transform(scaler, data, feature_index):
    mean = scaler.mean_[feature_index]
    std = scaler.scale_[feature_index]
    return data * std + mean

# Loop through IMF1 to IMF5 for prediction
results = {'IMF1': {}, 'IMF2': {}, 'IMF3': {}, 'IMF4': {}, 'IMF5': {}}
for imf in imf_columns:
    # Data preprocessing
    scaler = StandardScaler()
    current_columns = base_columns + [imf]
    scaled_data = scaler.fit_transform(data[current_columns])  # Standardization
    # Convert the processed data into PyTorch tensors
    features = torch.tensor(scaled_data, dtype=torch.float32)

    # Create time series dataset
    sequence_length = 10  # Define time sequence length
    sequences = []
    labels = []

    imf_index = len(current_columns) - 1  # Get the current IMF index in the standardized data

    for i in range(len(features) - sequence_length):
        sequences.append(features[i:i + sequence_length])
        labels.append(features[i + sequence_length, imf_index])  # Target is the next time step's IMF value

    sequences = torch.stack(sequences)
    labels = torch.tensor(labels, dtype=torch.float32)

    dataset = TensorDataset(sequences, labels)
    data_loader = DataLoader(dataset, batch_size=32, shuffle=False, sampler=SequentialSampler(dataset))

    input_dim = features.shape[1]  # Input dimension includes all features
    compressed_dim = 3  # Compression dimension

    # Create linear transformation layer
    linear_transform = LinearTransform(input_dim, compressed_dim).to(device)

    # Train the Transfusion Network
    train_transfusion_network(data_loader, linear_transform)

    # Extract compressed features
    compressed_features = []
    with torch.no_grad():
        for batch_sequences, _ in data_loader:
            batch_sequences = batch_sequences.to(device)
            compressed_vectors = linear_transform(batch_sequences)
            compressed_features.append(compressed_vectors)

    compressed_features = torch.cat(compressed_features, dim=0)

    # Create a new data loader for BiGRU model training
    compressed_dataset = TensorDataset(compressed_features, labels)
    compressed_data_loader = DataLoader(compressed_dataset, batch_size=32, shuffle=False, sampler=SequentialSampler(compressed_dataset))

    # Create an Optuna study and perform optimization
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=5)

    # Output the best parameters
    trial = study.best_trial
    best_hidden_dim = trial.params['hidden_dim']
    best_num_layers = trial.params['num_layers']
    best_learning_rate = trial.params['learning_rate']

    # Create the best model
    output_dim = 1  # Predict only the IMF
    best_model = BiGRUModel(compressed_dim, best_hidden_dim, best_num_layers, output_dim).to(device)

    # Retrain the best model
    train_model(compressed_data_loader, best_model, torch.optim.Adam(best_model.parameters(), lr=best_learning_rate), nn.MSELoss(), num_epochs=3)

    # Predict and calculate evaluation metrics
    best_model.eval()
    predictions = []
    with torch.no_grad():
        for batch_sequences, _ in compressed_data_loader:
            batch_sequences = batch_sequences.to(device)
            preds = best_model(batch_sequences)
            predictions.append(preds)
    predictions = torch.cat(predictions, dim=0)

    # Inverse transform predictions and actual labels
    true_labels = inverse_transform(scaler, labels.numpy(), imf_index)
    predicted_labels = inverse_transform(scaler, predictions.cpu().numpy().squeeze(), imf_index)

    # Calculate evaluation metrics
    mse = mean_squared_error(true_labels, predicted_labels)
    rmse = mean_squared_error(true_labels, predicted_labels, squared=False)
    mape = mean_absolute_percentage_error(true_labels, predicted_labels)
    r2 = r2_score(true_labels, predicted_labels)

    results[imf]['true_labels'] = true_labels
    results[imf]['predicted_labels'] = predicted_labels
    results[imf]['mse'] = mse
    results[imf]['rmse'] = rmse
    results[imf]['mape'] = mape
    results[imf]['r2'] = r2

    print(f'{imf} - MSE: {mse}, RMSE: {rmse}, MAPE: {mape}, R2: {r2}')

# Summarize evaluation metrics for all IMFs
total_true_labels = []
total_predicted_labels = []

for imf in results:
    total_true_labels.extend(results[imf]['true_labels'])
    total_predicted_labels.extend(results[imf]['predicted_labels'])

total_mse = mean_squared_error(total_true_labels, total_predicted_labels)
total_rmse = mean_squared_error(total_true_labels, total_predicted_labels, squared=False)
total_mape = mean_absolute_percentage_error(total_true_labels, total_predicted_labels)
total_r2 = r2_score(total_true_labels, total_predicted_labels)

print(f'Total - MSE: {total_mse}, RMSE: {total_rmse}, MAPE: {total_mape}, R2: {total_r2}')
