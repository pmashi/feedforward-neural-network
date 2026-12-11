import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.network import NeuralNetwork
from src.train import train
from src.data import validation_split
from src.evaluate import evaluate


class NetworkTests(unittest.TestCase):
    # check backpropagation against a numerical derivative for every parameter
    def test_gradients(self):
        model = NeuralNetwork([3, 4, 3, 2], seed=7)
        X = np.random.default_rng(4).normal(size=(5, 3))
        y = np.array([0, 1, 1, 0, 1])
        _, dw, db = model.loss_and_gradients(X, y)
        for parameter, gradient in zip(model.weights + model.biases, dw + db):
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                # measure how the loss changes just above and below this parameter value
                parameter[index] = original + 1e-6
                plus = model.loss_and_gradients(X, y)[0]
                parameter[index] = original - 1e-6
                minus = model.loss_and_gradients(X, y)[0]
                # restore the original parameter before comparing the derivatives
                parameter[index] = original
                self.assertAlmostEqual(gradient[index], (plus - minus) / 2e-6, places=6)

    # check nonlinear learning and whether saving/loading preserves predictions
    def test_xor_and_serialization(self):
        X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        y = np.array([0, 1, 1, 0])
        model = NeuralNetwork([2, 8, 2])
        # Same data for this intentional tiny-set fit check, not benchmark evaluation.
        train(model, X, y, X, y, epochs=1500, batch_size=4, learning_rate=0.1, patience=1500)
        self.assertEqual(evaluate(model, X, y)["accuracy"], 1.0)
        self.assertLess(evaluate(model, X, y)["loss"], 0.02)
        # use a temporary checkpoint so the test does not overwrite saved experiments
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            model.save(path)
            np.testing.assert_array_equal(model.predict(X), NeuralNetwork.load(path).predict(X))

    # check that extreme logits still produce finite loss and gradients
    def test_stable_loss(self):
        model = NeuralNetwork([2, 2, 2])
        model.biases[-1][:] = [10000, -10000]
        loss, dw, db = model.loss_and_gradients(np.ones((2, 2)), np.array([0, 1]))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.isfinite(a).all() for a in dw + db))

    # check subject separation, time order, and disjoint complete partitions
    def test_validation_boundaries(self):
        indices = np.arange(20)
        y = indices % 2
        groups = indices // 4
        fitting, validation = validation_split(indices, y, .2, 42, groups=groups)
        self.assertFalse(set(groups[fitting]) & set(groups[validation]))
        fitting, validation = validation_split(indices, y, .2, 42, chronological=True)
        self.assertLess(fitting.max(), validation.min())
        fitting, validation = validation_split(indices, y, .2, 42)
        self.assertFalse(set(fitting) & set(validation))
        self.assertEqual(set(fitting) | set(validation), set(indices))


if __name__ == "__main__":
    unittest.main()
