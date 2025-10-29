from abc import ABC, abstractmethod

class MnistClassifierInterface(ABC):
    @abstractmethod
    def train(self, X_train, y_train):
        """
        Train the model using training data.
        :param X_train: Training features
        :param y_train: Training labels
        """
        raise NotImplementedError("train() method must be implemented in the subclass.")

    @abstractmethod
    def predict(self, X_test):
        """
        Predict labels for the given test data.
        :param X_test: Test features
        :return: Predicted labels
        """
        raise NotImplementedError("predict() method must be implemented in the subclass.")

