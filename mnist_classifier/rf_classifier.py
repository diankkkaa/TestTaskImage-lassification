from sklearn.ensemble import RandomForestClassifier
from .interfaces import MnistClassifierInterface

class RandomForestMnistClassifier(MnistClassifierInterface):
    def __init__(self, n_estimators = 400, min_samples_split = 5, max_features= 'sqrt', max_depth = 50, random_state=42): # hyperparameters taked from tuning results
        """
        Initialize Random Forest model with default parameters
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_split=min_samples_split,
            max_features=max_features,
            max_depth=max_depth,
            random_state=random_state
        )

    def train(self, X_train, y_train):
        """
        Train Random Forest model
        """
        print("Training Random Forest model...")
        self.model.fit(X_train, y_train)
        print("Training completed.")

    def predict(self, X_test):
        """
        Predict labels for the test set
        """
        return self.model.predict(X_test)
