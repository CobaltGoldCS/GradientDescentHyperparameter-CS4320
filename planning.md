## 1. The Multivariate Calculus Bridge

In Calc 3, you learned that given a differentiable scalar-valued function $f(x, y, z, \dots)$, the gradient vector:
$$\nabla f(\mathbf{x}) = \left[ \frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n} \right]^T$$
points in the direction of the **steepest ascent** (maximum rate of increase). 

In machine learning and optimization, we usually want to **minimize** a loss or cost function $L(\mathbf{w})$. Because the negative gradient $-\nabla L(\mathbf{w})$ points in the direction of **steepest descent** (maximum rate of decrease), we can iteratively step "downhill" toward a local minimum.

The core iterative update rule is:
$$\mathbf{w}_{t+1} = \mathbf{w}_t - \alpha \nabla L(\mathbf{w}_t)$$

Where:
* $\mathbf{w}_t$ is the parameter vector at iteration $t$.
* $\alpha$ is the **learning rate** (step size, akin to choosing how far to step along the directional derivative).
* $\nabla L(\mathbf{w}_t)$ is the gradient evaluated at the current parameter values.

---

## 2. Designing an `sklearn`-Style Estimator

To build a custom optimizer or search class in the style of `scikit-learn` (similar to how `RandomizedSearchCV` or custom estimators wrap parameters), you will want to follow scikit-learn's architectural conventions:

1. **Inheritance**: Inherit from `BaseEstimator` (and optionally `ClassifierMixin` or `RegressorMixin`).
2. **Parameters in `__init__`**: Accept all hyperparameters (e.g., `learning_rate`, `max_iter`, `tol`) as arguments in `__init__` and assign them directly to attributes with *exact* matching names, with **no validation or modification**.
3. **The `fit(X, y)` Method**:
   * Initialize weights (randomly or to zeros).
   * Run the gradient descent loop until convergence or `max_iter`.
   * Store learned parameters with a trailing underscore (e.g., `self.coef_`, `self.intercept_`).
   * Return `self`.

### Implementation Skeleton

```python
from sklearn.base import BaseEstimator, RegressorMixin
import numpy as np

class GradientDescentRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, learning_rate=0.01, max_iter=1000, tol=1e-4):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        # 1. Initialize weights and bias
        n_samples, n_features = X.shape
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0

        for i in range(self.max_iter):
            # 2. Compute predictions and residuals
            y_pred = np.dot(X, self.coef_) + self.intercept_
            error = y_pred - y

            # 3. Compute gradients (partial derivatives of MSE loss)
            grad_coef = (2 / n_samples) * np.dot(X.T, error)
            grad_intercept = (2 / n_samples) * np.sum(error)

            # 4. Update weights using the negative gradient
            self.coef_ -= self.learning_rate * grad_coef
            self.intercept_ -= self.learning_rate * grad_intercept

            # 5. Check for convergence (optional tolerance check)
            if np.linalg.norm(grad_coef) < self.tol:
                break

        return self

    def predict(self, X):
        return np.dot(X, self.coef_) + self.intercept__