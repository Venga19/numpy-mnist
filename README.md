# MNIST in numpy
Training a neural network on MNIST from scratch in pure NumPy/CuPy

## VERSION 1 
Simplest implementation , No hidden layers , Accuracy = 86.22%

## VERSION 2
Slightly better implementation , No hidden layers , Cross entropy , used Cupy instead of numpy to increase calculation speed and and decrease coil whine , Accuracy = 92.35%

## VERSION 3
1 hidden layers (784->67->10) , float32 instead of float to reduce memory use , Accuracy = Around 96.5%

## VERSION 4
hidden layer + cross entropy + Stochastic Gradient Descent (SGD) , Accuracy = Around 97.5%
