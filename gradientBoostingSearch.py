from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import cross_val_score
import numpy as np
from typing import Any

class GradientBoostingSearch(RegressorMixin):
    def __init__(self, estimator: BaseEstimator, initial_params: dict[str, Any], step_size: float =0.01, n_iter: int = 10, epsilon: float = 1e-3, cv: int = 3):
        self.estimator = estimator
        self.initial_params: dict[str, Any] = initial_params
        self.step_size = step_size
        self.n_iter = n_iter
        self.epsilon = epsilon
        self.cv = cv

    def fit(self, X, y):
        current_params = self.initial_params.copy()
        self.param_history_ = {k: [v] for k, v in current_params.items()}
        self.loss_history_: list[float] = []
        
        best_loss = np.inf
        best_params = current_params.copy()

        for _ in range(self.n_iter):
            hypergradients = {}

            # Evaluate baseline loss via cross-validation
            est = clone(self.estimator).set_params(**current_params)
            cv_scores = cross_val_score(est, X, y, cv=self.cv, scoring='neg_mean_squared_error')
            base_loss = -np.mean(cv_scores)
            self.loss_history_.append(base_loss)

            if base_loss < best_loss:
                best_loss = base_loss
                best_params = current_params.copy()

            # Compute numerical hypergradients using finite differences
            for param_name, param_val in current_params.items():
                params_plus = current_params.copy()
                params_plus[param_name] = param_val + self.epsilon
                est_plus = clone(self.estimator).set_params(**params_plus)
                loss_plus = -np.mean(cross_val_score(est_plus, X, y, cv=self.cv, scoring='neg_mean_squared_error'))

                params_minus = current_params.copy()
                params_minus[param_name] = max(1e-12, param_val - self.epsilon)
                est_minus = clone(self.estimator).set_params(**params_minus)
                loss_minus = -np.mean(cross_val_score(est_minus, X, y, cv=self.cv, scoring='neg_mean_squared_error'))

                hypergradients[param_name] = self.hypergradient(loss_plus, loss_minus)

            # Update hyperparameters using self.step_size
            for param_name in current_params:
                current_params[param_name] -= self.step_size * hypergradients[param_name]
                current_params[param_name] = max(1e-5, current_params[param_name])
                self.param_history_[param_name].append(current_params[param_name])

        self.best_params_ = best_params
        self.best_estimator_ = clone(self.estimator).set_params(**best_params)
        self.best_estimator_.fit(X, y)

        return self

    def hypergradient(self, loss_plus: float, loss_minus: float):
        # Central difference approximation of the derivative: d(Loss) / d(param)
        return (loss_plus - loss_minus) / (2 * self.epsilon)

    def best_estimator(self):
        return self.best_estimator_

    def predict(self, X):
        return self.best_estimator_.predict(X)


