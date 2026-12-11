# """Fully connected classifier with explicit NumPy backpropagation."""
import numpy as np

# Neural Network
# need: 
# initialization - create weight and biases 
# forward prop - pass inputs through layers to create class scores 

#

class NeuralNetwork: 
    # setup weights and biases
    # size: the amount of layers in the NN
    #
    def __init__(self, sizes, seed=42): 
        # the conditions makes the initialization require 
        # want at least 1 hidden network 
        # want at least 1 neuron in each network 
        # want more than 1 output 
        if len(sizes) < 3  or any(n < 1 for n in sizes) or sizes[-1] < 2: 
            raise ValueError("Provide inputs, at least one hidden layer, and >= 2 classes")
        self.sizes = list(sizes)
        rng = np.random.default_rng(seed)
        # init random weights
        self.weights = [rng.normal(0, np.sqrt(2 / a), (a, b))
                        for a, b, in zip(sizes[:-1], sizes[1:])]
        # init 0 for biases 
        self.biases = [np.zeros(b) for b in sizes[1:]]

    # returns log probabilties and activations in the NN
    def forward(self, X):
        activations = [np.asarray(X, dtype=np.float64)]
        # each W is a matrix, and each b is a vector 
        # select all weights and biases besides the last output layer
        # we need that to compute the log probabilities for entropy
        for W, b in zip(self.weights[:-1], self.biases[:-1]): 
            # compute the linear combination of neurons * weights + bias
            sum = activations[-1] @ W + b
            activations.append(np.maximum(0, sum))

        # compute log probs 
        logits = activations[-1] @ self.weights[-1] + self.biases[-1]    
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

        return log_probs, activations

    # return the loss value and gradients, but does not update weights or biases  
    def loss_and_gradients(self, X, y): 
        # call the forward function for the log probs and activations
        log_probs, activations = self.forward(X)

        #compute mean cross-entropy
        loss = -log_probs[np.arange(len(y)), y].mean()
        # compute gradient
        delta = np.exp(log_probs)
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)

        dw, db = [None] * len(self.weights), [None] * len(self.biases)

        # iterate in reverse order for backprop 
        for i in reversed(range(len(self.weights))):
            dw[i] = activations[i].T @ delta
            db[i] = delta.sum(axis=0)
            if i: 
                delta = (delta @ self.weights[i].T) * (activations[i] > 0)
        return float(loss), dw, db 

    # selects class with largest log prob
    def predict(self, X): 
        return self.forward(X)[0].argmax(axis=1)

    # stores the trained network parameters in a file 
    def save(self, path): 
        arrays = {f"W{i}": W for i, W in enumerate(self.weights)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.biases)})
        np.savez_compressed(path, sizes=self.sizes, **arrays)

    # restores saved network
    @classmethod
    def load(cls, path): 
        with np.load(path, allow_pickle=False) as data:
            model = cls(data["sizes"].tolist())
            model.weights = [data[f"W{i}"].copy() for i in range(len(model.weights))]
            model.biases = [data[f"b{i}"].copy() for i in range(len(model.biases))]
        return model 