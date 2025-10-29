# MNIST Classification (OOP + Multiple Models)

This project implements three different classifiers for the MNIST dataset using Object-Oriented Programming in Python.

## Implemented models:

- Random Forest (scikit-learn)
- Feed-Forward Neural Network (PyTorch)
- Convolutional Neural Network (PyTorch)

All models implement the same interface:
MnistClassifierInterface (train, predict)  
They are wrapped with the unified class MnistClassifier, which takes one argument: rf, nn, or cnn.

## Project structure:

task1/
│
├─ mnist_classifier/
│ ├─ interfaces.py # defines the MnistClassifierInterface
│ ├─ rf_classifier.py # Random Forest classifier class
│ ├─ nn_classifier.py # Feed-Forward Neural Network classifier class
│ ├─ cnn_classifier.py # Convolutional Neural Network classifier class
│ └─ mnist_classifier.py # wrapper MnistClassifier class to select model
├─ demo.ipynb # notebook demonstrating usage and edge cases
├─ rf_tuning.ipynb # notebook for Random Forest hyperparameter tuning
├─ main.py # script for training and testing models from terminal
├─ requirements.txt # project dependencies
└─ README.md # project overview, setup, usage, and conclusion

## Installation:

pip install -r requirements.txt

Make sure you are using Python 3.8+.

Running from terminal:

Train and test CNN:
python main.py --algorithm cnn

Train and test Feed-Forward NN:
python main.py --algorithm nn

Train and test Random Forest:
python main.py --algorithm rf

You will see logs of training and the final accuracy.

## Demo notebook:

The file demo.ipynb includes:

- Loading data
- Running each model
- Comparing results
- Plotting sample predictions
- Description of edge cases

Open it with:
jupyter notebook demo.ipynb

## Requirements:

See requirements.txt.  
Versions are not fixed to allow flexibility across environments.
If CUDA is available, models will run on GPU automatically.

The codebase is modular, well-commented, and easily extensible with new models following the same interface.

## Solution Explanation (Additional Details)

This project tackles the problem of handwritten digit classification using three different machine learning approaches. Each model follows the same interface, allowing for easy experimentation and comparison.

- Random Forest (RF):
  Converts each 28x28 image into a 784-dimensional vector and trains an ensemble of decision trees. Fast to train, provides a strong baseline, but does not exploit spatial structure in images.

- Feed-Forward Neural Network (MLP):
  Uses fully connected layers to learn non-linear relationships between pixel values. Input images are flattened, normalized, and passed through several hidden layers with activation functions.

- Convolutional Neural Network (CNN):
  Leverages convolutional and pooling layers to automatically extract spatial features from images. Achieves the highest accuracy due to its ability to capture patterns like edges and strokes.

## Data Processing:

- Images are normalized to the range [-1, 1] for neural networks.
- Random Forest receives flattened 1D vectors without normalization.
- PyTorch DataLoader is used for batching, shuffling, and efficient GPU training.

# Conclusion

In this project, I implemented three different classifiers for the MNIST dataset: Random Forest, Feed-Forward Neural Network, and Convolutional Neural Network, using Object-Oriented Programming. Each model follows the same interface and can be easily used through the MnistClassifier class. All models were trained and tested successfully, achieving high accuracy on the dataset. The demo notebook shows how to run each model and includes examples of edge cases, such as handling incorrect input shapes. This work helps understand how different machine learning models perform on the same task and makes it easy to experiment with new approaches in the future.
