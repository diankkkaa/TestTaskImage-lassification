import torch
import torch.nn as nn
import torch.optim as optim
from .interfaces import MnistClassifierInterface

# ========================
# CNN model definition
# ========================
class CNNModel(nn.Module):
    """
    Convolutional Neural Network for MNIST classification.
    Architecture:
    - 2 convolutional layers with ReLU and MaxPooling
    - Fully connected layers with Dropout for regularization
    """
    def __init__(self):
        super(CNNModel, self).__init__()
        # Convolutional part
        self.cnn_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # [B, 32, 28, 28]
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                          # [B, 32, 14, 14]

            nn.Conv2d(32, 64, kernel_size=3, padding=1), # [B, 64, 14, 14]
            nn.ReLU(),
            nn.MaxPool2d(2, 2)                           # [B, 64, 7, 7]
        )

        # Fully connected part
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),  # Dropout layer for regularization
            nn.Linear(128, 10) # 10 output classes for MNIST digits
        )

    def forward(self, x):
        """
        Forward pass of the CNN
        :param x: input tensor of shape [B, 1, 28, 28]
        :return: logits tensor of shape [B, 10]
        """
        x = self.cnn_layers(x)
        x = self.fc_layers(x)
        return x


# ========================
# Wrapper class implementing the interface
# ========================
class CNNMnistClassifier(MnistClassifierInterface):
    """
    CNN classifier implementing MnistClassifierInterface
    Provides train() and predict() methods
    """
    def __init__(self, device=None):
        # Use GPU if available, otherwise CPU
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize CNN model
        self.model = CNNModel().to(self.device)

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0008)

    def train(self, X_train, y_train, epochs=5, batch_size=32):
        """
        Train the CNN model on the provided training data.
        :param X_train: FloatTensor [N, 1, 28, 28]
        :param y_train: LongTensor [N]
        :param epochs: number of training epochs
        :param batch_size: batch size for training
        """
        print("Training CNN (PyTorch)...")

        # Create PyTorch Dataset and DataLoader
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()  # Set model to training mode
        for epoch in range(epochs):
            total_loss = 0
            for images, labels in dataloader:
                images, labels = images.to(self.device), labels.to(self.device)

                # Zero the gradients
                self.optimizer.zero_grad()

                # Forward pass
                outputs = self.model(images)

                # Compute loss
                loss = self.criterion(outputs, labels)

                # Backpropagation
                loss.backward()

                # Update parameters
                self.optimizer.step()

                total_loss += loss.item()

            # Print average loss for the epoch
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(dataloader):.4f}")

        print("Training completed.")

    def predict(self, X_test):
        """
        Predict labels for the given test data.
        :param X_test: FloatTensor of shape [N, 1, 28, 28]
        :return: numpy array of predicted class labels [N]
        """
        self.model.eval() 
        with torch.no_grad():  # No gradient computation for inference
            outputs = self.model(X_test.to(self.device))
            _, preds = torch.max(outputs, 1)  # Get class with highest score
        return preds.cpu().numpy()
