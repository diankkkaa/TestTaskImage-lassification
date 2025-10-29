import sys
import torch
from torchvision import datasets, transforms
from mnist_classifier.mnist_classifier import MnistClassifier

# ========================
# Function to load MNIST dataset as PyTorch tensors
# ========================
def load_mnist_tensors(normalize=True):
    """
    Load MNIST dataset and convert to FloatTensor / LongTensor.
    
    :param normalize: bool, whether to normalize to [0,1] range
    :return: X_train, y_train, X_test, y_test tensors
    """
    # Minimal transform (ToTensor converts PIL image to tensor [0,1])
    transform = transforms.ToTensor()

    # Load training and test datasets
    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        transform=transform,
        download=True
    )
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        transform=transform,
        download=True
    )

    # Convert to FloatTensor and scale to [0,1] (divide by 255)
    X_train = train_dataset.data.unsqueeze(1).float() / 255.0  # [N,1,28,28]
    y_train = train_dataset.targets.long()                     # [N]

    X_test = test_dataset.data.unsqueeze(1).float() / 255.0
    y_test = test_dataset.targets.long()

    return X_train, y_train, X_test, y_test


# ========================
# Main function
# ========================
def main():
    # Command line argument parsing
    if len(sys.argv) < 2:
        print("Usage: python main.py --algorithm [rf/nn/cnn]")
        return

    # Read algorithm argument (rf, nn, cnn)
    algo = sys.argv[-1]
    print(f"Selected algorithm: {algo}")

    # Load MNIST dataset as PyTorch tensors
    X_train, y_train, X_test, y_test = load_mnist_tensors()

    # Create classifier object (unified interface)
    classifier = MnistClassifier(algorithm=algo)

    # ========================
    # Training and prediction
    # ========================
    if algo == "rf":
        # Random Forest requires flattened numpy arrays
        X_train_flat = X_train.view(len(X_train), -1).numpy()
        y_train_np = y_train.numpy()
        classifier.train(X_train_flat, y_train_np)

        X_test_flat = X_test.view(len(X_test), -1).numpy()
        preds = classifier.predict(X_test_flat)
    else:
        # NN and CNN can take 4D tensors directly
        classifier.train(X_train, y_train, epochs=5, batch_size=64)
        preds = classifier.predict(X_test)

    # ========================
    # Evaluate accuracy
    # ========================
    accuracy = (preds == y_test.numpy()).mean()
    print(f"Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
