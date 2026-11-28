from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import cross_val_score, KFold
import numpy as np
from typing import Any, Sequence, TypeAlias
from numpy.typing import NDArray
import pandas as pd
from scipy.sparse import spmatrix

MatrixLike: TypeAlias = NDArray[Any] | pd.DataFrame | spmatrix

class GradientBoostingSearch(RegressorMixin):
    def __init__(
      self,
      estimator: BaseEstimator,
      initial_params: dict[str, Any],
      step_size: float =0.01,
      n_iter: int = 10,
      epsilon: float = 1e-3,
      cv: int = 3,
      random_state: int | None  = None,
      **kwargs: dict[str, Any]
    ):
      self.estimator = estimator
      self.initial_params: dict[str, Any] = initial_params
      self.step_size = step_size
      self.n_iter = n_iter
      self.epsilon = epsilon
      self.cv = cv
      self.random_state = random_state
      self.min_params = kwargs.get("min_params", {key: 1e-5 for key in initial_params.keys()})
      self.scoring = kwargs.get("scoring", 'neg_mean_squared_error')

    def fit(self, X: MatrixLike, y: Sequence[Any]):
        current_params = self.initial_params.copy()
        self.param_history_ = {k: [v] for k, v in current_params.items()}
        self.loss_history_: list[float] = []

        cv = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        
        best_loss = np.inf
        best_params = current_params.copy()

        for _ in range(self.n_iter):
            hypergradients = {}

            # Evaluate baseline loss via cross-validation
            est = clone(self.estimator).set_params(**current_params)
            cv_scores = cross_val_score(est, X, y, cv=cv, scoring=self.scoring)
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
                loss_plus = -np.mean(cross_val_score(est_plus, X, y, cv=cv, scoring=self.scoring))

                params_minus = current_params.copy()
                params_minus[param_name] = max(1e-12, param_val - self.epsilon)
                est_minus = clone(self.estimator).set_params(**params_minus)
                loss_minus = -np.mean(cross_val_score(est_minus, X, y, cv=cv, scoring=self.scoring))

                hypergradients[param_name] = self.hypergradient(loss_plus, loss_minus)

            # Update hyperparameters using self.step_size
            for param_name in current_params:
                current_params[param_name] -= self.step_size * hypergradients[param_name]
                
                current_params[param_name] = max(self.min_params[param_name], current_params[param_name])
                self.param_history_[param_name].append(current_params[param_name])

        self.best_params_ = best_params
        self.best_estimator_ = clone(self.estimator).set_params(**best_params)
        self.best_estimator_.fit(X, y)

        return self

    def hypergradient(self, loss_plus: float, loss_minus: float):
        # Central difference approximation of the derivative: d(Loss) / d(param)
        return (loss_plus - loss_minus) / (2 * self.epsilon)

    def predict(self, X: Sequence[Any]):
        return self.best_estimator_.predict(X)



class MomentumGradientBoostingSearch(GradientBoostingSearch):
  def __init__(
      self,
      estimator: BaseEstimator,
      initial_params: dict[str, Any],
      step_size: float = 0.01,
      momentum: float = 0.9,
      n_iter: int = 10,
      epsilon: float = 1e-3,
      cv: int = 3,
      random_state: int | None = None,
      **kwargs: dict[str, Any]
  ):
    super().__init__(
        estimator=estimator,
        initial_params=initial_params,
        step_size=step_size,
        n_iter=n_iter,
        epsilon=epsilon,
        cv=cv,
        random_state=random_state,
        kwargs=kwargs
    )
    self.momentum = momentum

  def fit(self, X: MatrixLike, y: Sequence[Any]):

    current_params = self.initial_params.copy()
    velocity = {k: 0.0 for k in current_params}

    self.param_history_ = {k: [v] for k, v in current_params.items()}
    self.velocity_history_ = {k: [0.0] for k, _ in current_params.items()}
    self.loss_history_: list[float] = []

    cv = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)

    def _eval_loss(params: dict[str, Any]) -> float:
      est = clone(self.estimator).set_params(**params)
      scores = cross_val_score(est, X, y, cv=cv, scoring=self.scoring)
      return float(-np.mean(scores))

    best_loss = np.inf
    best_params = current_params.copy()

    for _ in range(self.n_iter):
      hypergradients: dict[str, float] = {}

      base_loss = _eval_loss(current_params)
      self.loss_history_.append(base_loss)

      if base_loss < best_loss:
        best_loss = base_loss
        best_params = current_params.copy()

      for param_name, param_val in current_params.items():
        params_plus = current_params.copy()
        params_plus[param_name] = param_val + self.epsilon
        loss_plus = _eval_loss(params_plus)

        params_minus = current_params.copy()
        params_minus[param_name] = max(1e-12, param_val - self.epsilon)
        loss_minus = _eval_loss(params_minus)

        hypergradients[param_name] = self.hypergradient(loss_plus, loss_minus)

      for param_name in current_params:
        velocity[param_name] = (
            self.momentum * velocity[param_name] + hypergradients[param_name]
        )
        current_params[param_name] -= self.step_size * velocity[param_name]
        current_params[param_name] = max(self.min_params[param_name], current_params[param_name])

        self.velocity_history_[param_name].append(velocity[param_name])
        self.param_history_[param_name].append(current_params[param_name])

    self.best_params_ = best_params
    self.best_estimator_ = clone(self.estimator).set_params(**best_params)
    self.best_estimator_.fit(X, y)

    return self


class AdamGradientBoostingSearch(GradientBoostingSearch):
  def __init__(
      self,
      estimator: BaseEstimator,
      initial_params: dict[str, Any],
      step_size: float = 0.05,
      beta1: float = 0.9,
      beta2: float = 0.999,
      adam_eps: float = 1e-8,
      n_iter: int = 10,
      epsilon: float = 1e-3,
      cv: int = 3,
      random_state: int | None = None,
      **kwargs: dict[str, Any]
  ):
    super().__init__(
        estimator=estimator,
        initial_params=initial_params,
        step_size=step_size,
        n_iter=n_iter,
        epsilon=epsilon,
        cv=cv,
        random_state=random_state,
        kwargs=kwargs
    )
    self.beta1 = beta1
    self.beta2 = beta2
    self.adam_eps = adam_eps

  def fit(self, X: MatrixLike, y: Sequence[Any]):
    rng = np.random.default_rng(self.random_state)
    est_seed = (
        int(rng.integers(0, 2**31 - 1))
        if self.random_state is not None
        else None
    )

    current_params = self.initial_params.copy()
    m = {k: 0.0 for k in current_params}
    v = {k: 0.0 for k in current_params}

    self.param_history_ = {k: [val] for k, val in current_params.items()}
    self.loss_history_: list[float] = []

    cv = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)

    def _eval_loss(params: dict[str, Any]) -> float:
      est = clone(self.estimator).set_params(**params)
      if "random_state" in est.get_params():
        est.set_params(random_state=est_seed)
      scores = cross_val_score(est, X, y, cv=cv, scoring=self.scoring)
      return float(-np.mean(scores))

    best_loss = np.inf
    best_params = current_params.copy()

    for step in range(1, self.n_iter + 1):
      hypergradients: dict[str, float] = {}

      base_loss = _eval_loss(current_params)
      self.loss_history_.append(base_loss)

      if base_loss < best_loss:
        best_loss = base_loss
        best_params = current_params.copy()

      for param_name, param_val in current_params.items():
        params_plus = current_params.copy()
        params_plus[param_name] = param_val + self.epsilon
        loss_plus = _eval_loss(params_plus)

        params_minus = current_params.copy()
        params_minus[param_name] = max(1e-12, param_val - self.epsilon)
        loss_minus = _eval_loss(params_minus)

        hypergradients[param_name] = self.hypergradient(loss_plus, loss_minus)

      bias_corr1 = 1.0 - (self.beta1**step)
      bias_corr2 = 1.0 - (self.beta2**step)

      for param_name in current_params:
        g = hypergradients[param_name]
        m[param_name] = self.beta1 * m[param_name] + (1.0 - self.beta1) * g
        v[param_name] = self.beta2 * v[param_name] + (1.0 - self.beta2) * (
            g**2
        )

        m_hat = m[param_name] / bias_corr1
        v_hat = v[param_name] / bias_corr2

        update = self.step_size * m_hat / (np.sqrt(v_hat) + self.adam_eps)
        current_params[param_name] = max(
            self.min_params[param_name], current_params[param_name] - update
        )
        self.param_history_[param_name].append(current_params[param_name])

    self.best_params_ = best_params
    self.best_estimator_ = clone(self.estimator).set_params(**best_params)
    if "random_state" in self.best_estimator_.get_params():
      self.best_estimator_.set_params(random_state=est_seed)
    self.best_estimator_.fit(X, y)

    return self