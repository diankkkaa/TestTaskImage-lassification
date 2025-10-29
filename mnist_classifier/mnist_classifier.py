from .rf_classifier import RandomForestMnistClassifier
from .nn_classifier import FeedForwardMnistClassifier
from .cnn_classifier import CNNMnistClassifier


class MnistClassifier:
    """
    Wrapper that hides implementation details of specific models
    and provides a unified interface: train() and predict()
    """

    def __init__(self, algorithm: str):
        """
        :param algorithm: "rf", "nn", or "cnn"
        """
        algorithm = algorithm.lower()

        if algorithm == "rf":
            self.model = RandomForestMnistClassifier()
        elif algorithm == "nn":
            self.model = FeedForwardMnistClassifier()
        elif algorithm == "cnn":
            self.model = CNNMnistClassifier()
        else:
            raise ValueError(
                "Invalid algorithm. Choose from: 'rf', 'nn', or 'cnn'"
            )

    def train(self, X_train, y_train, **kwargs):
        """
        Delegates training to the selected model
        """
        return self.model.train(X_train, y_train, **kwargs)

    def predict(self, X_test):
        """
        Delegates prediction to the selected model
        """
        return self.model.predict(X_test)
