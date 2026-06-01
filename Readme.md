# Micrograd From Scratch: Neural Network & Automatic Differentiation

## Overview

This project implements a complete neural network framework from scratch in Python, inspired by Andrej Karpathy's Micrograd.

The objective was to understand how modern deep learning libraries work internally by building:

* Automatic Differentiation (Autograd)
* Computational Graph Construction
* Reverse-Mode Backpropagation
* Neurons
* Layers
* Multi-Layer Perceptrons (MLPs)
* Gradient Descent Optimization

without using PyTorch, TensorFlow, or any deep learning framework.

The final model was trained on the Two Moons dataset and successfully learned a nonlinear decision boundary.

---

## Features

### Automatic Differentiation Engine

Implemented a custom `Value` class that supports:

* Addition
* Multiplication
* Division
* Exponentiation
* Tanh Activation
* ReLU Activation
* Exponential Function

Each operation dynamically constructs a computational graph and stores the local gradient function required for backpropagation.

---

## Backpropagation

Gradients are computed automatically using:

1. Computational Graph Construction
2. Topological Sorting
3. Reverse Graph Traversal
4. Chain Rule Application

This reproduces the behavior of modern autograd systems such as:

```python
loss.backward()
```

---

## Neural Network Architecture

The project implements:

### Neuron

Computes:

```text
activation(w·x + b)
```

### Layer

A collection of neurons.

### MLP (Multi-Layer Perceptron)

A stack of layers forming a feed-forward neural network.

Architecture used for classification:

```text
Input Layer      : 2 neurons
Hidden Layer 1   : 16 neurons
Hidden Layer 2   : 16 neurons
Output Layer     : 1 neuron
```

Visual representation:

```text
x1   x2
 │   │
 ▼   ▼

16 neurons

 ▼

16 neurons

 ▼

Output
```

---

## Dataset

### Two Moons Dataset

Generated using:

```python
from sklearn.datasets import make_moons
```

Properties:

* 200 samples
* 2 input features
* Binary classification
* Non-linearly separable

The dataset is commonly used to demonstrate the ability of neural networks to learn nonlinear decision boundaries.

---

## Training

Loss Function:

```text
Hinge Loss (Max-Margin Classification)
```

Optimization:

```text
Stochastic Gradient Descent (SGD)
```

Configuration:

```text
Architecture : MLP(2, [16,16,1])
Epochs       : 100
Learning Rate: 0.05
```

---

## Results

Training Loss:

```text
Epoch 0  : 131.5220
Epoch 10 : 19.8012
Epoch 20 : 5.0209
Epoch 30 : 31.8607
Epoch 40 : 24.9473
Epoch 50 : 6.6806
Epoch 60 : 5.9291
Epoch 70 : 30.0818
Epoch 80 : 1.9631
Epoch 90 : 0.0079
```

Final Test Accuracy:

```text
97.5%
```

---

## Decision Boundary

The trained neural network successfully learns a nonlinear decision boundary that separates the two moon-shaped classes.

The visualization demonstrates:

* Feature learning
* Nonlinear classification
* Hidden layer representation learning
* Successful backpropagation-based optimization
![Decision Boundary](decision_boundary.png)
---

## Graph Visualization

Graphviz was used to visualize:

* Computational Graphs
* Gradient Flow
* Neural Network Architecture
* Learned Weights and Biases

These visualizations provide insight into how gradients propagate through the network during training.

---

## Key Learnings

This project helped build a practical understanding of:

* Automatic Differentiation
* Computational Graphs
* Reverse-Mode Backpropagation
* Gradient Descent
* Neural Network Internals
* Optimization
* Nonlinear Classification

Instead of treating deep learning frameworks as black boxes, this project demonstrates how they operate internally.

---

## Technologies Used

* Python
* Graphviz
* NumPy
* Scikit-Learn
* Matplotlib

---

## Future Improvements

Potential extensions include:

* Cross Entropy Loss
* Softmax Output Layer
* Mini-Batch Training
* Xavier / He Initialization
* Vectorized Operations
* Convolutional Neural Networks
* Transformer Components
* GPU Acceleration

---

## References

* Andrej Karpathy — Micrograd
* Neural Networks: Zero to Hero
* Graphviz Documentation
* Scikit-Learn Documentation

---

## Author

Built as a learning project to understand neural networks and automatic differentiation from first principles.
