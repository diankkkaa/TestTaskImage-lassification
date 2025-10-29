import torch
import torch.nn as nn
import torch.optim as optim
from .interfaces import MnistClassifierInterface

# ========================
# Feed-Forward Neural Network definition
# ========================
class FeedForwardNet(nn.Module):
    """
    Simple Fully Connected Neural Network for MNIST classification.
    Architecture:
    - Flatten input 28x28 -> 784
    - Hidden layer 1: 128 neurons + ReLU
    - Hidden layer 2: 64 neurons + ReLU
    - Output layer: 10 classes
    """
    def __init__(self):
        super(FeedForwardNet, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),           # Flatten 28x28 image to 784 vector
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)      # 10 output classes for MNIST
        )

    def forward(self, x):
        """
        Forward pass of the Feed-Forward network
        :param x: input tensor of shape [B, 1, 28, 28] or [B, 28, 28]
        :return: logits tensor of shape [B, 10]
        """
        return self.model(x)


# ========================
# Wrapper class implementing the interface
# ========================
class FeedForwardMnistClassifier(MnistClassifierInterface):
    """
    Feed-Forward Neural Network classifier implementing MnistClassifierInterface
    Provides train() and predict() methods
    """
    def __init__(self, device=None):
        # It is using CPU
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize model
        self.model = FeedForwardNet().to(self.device)

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def train(self, X_train, y_train, epochs=5, batch_size=32):
        """
        Train the Feed-Forward NN model on the provided training data.
        :param X_train: FloatTensor [N, 1, 28, 28] or [N, 28, 28]
        :param y_train: LongTensor [N]
        :param epochs: number of training epochs
        :param batch_size: batch size for training
        """
        print("Training Feed-Forward NN (PyTorch)...")

        # Create PyTorch Dataset and DataLoader
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train() 
        for epoch in range(epochs):
            total_loss = 0
            for images, labels in dataloader:
                images, labels = images.to(self.device), labels.to(self.device)

                # Zero gradients
                self.optimizer.zero_grad()

                # Forward pass
                outputs = self.model(images)

                # Compute loss
                loss = self.criterion(outputs, labels)

                # Backpropagation
                loss.backward()

                # Update weights
                self.optimizer.step()

                total_loss += loss.item()

            print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(dataloader):.4f}")

        print("Training completed.")

    def predict(self, X_test):
        """
        Predict labels for the given test data.
        :param X_test: FloatTensor [N, 1, 28, 28] or [N, 28, 28]
        :return: numpy array of predicted class labels [N]
        """
        self.model.eval() 
        with torch.no_grad():  # Disable gradient computation
            outputs = self.model(X_test.to(self.device))
            _, preds = torch.max(outputs, 1)  # Get class with highest score
        return preds.cpu().numpy()
