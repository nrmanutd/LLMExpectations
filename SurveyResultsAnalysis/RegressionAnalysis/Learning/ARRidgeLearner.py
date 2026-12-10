import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner


class _PartialRidgeModel:
    """Fitted linear model; coefficients are in the original feature scale."""

    def __init__(self, coef, intercept):
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.intercept_ = intercept
        self.n_features_in_ = self.coef_.shape[-1]

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError('Unexpected shape of x')
        return x @ self.coef_.T + self.intercept_


class ARRidgeLearner(BaseLearner):
    """OLS for explicitly selected columns; L2 penalty for the remaining block.

    Column indices are zero-based; negative indices are supported.
    If neither block is specified, the first p columns are unpenalized.
    If only one block is specified, the other is its complement.
    If both are specified, they must partition all columns.

    alpha is the penalty in SSE + alpha * ||gamma||^2, on standardized
    Ridge columns if standardize=True. For mean squared error + lambda
    * ||gamma||^2, pass penalty_scale='mean' and alpha=lambda instead.
    All projections and scaling are fit on x_train only.
    """

    def __init__(self, isDummy: bool, p: int, alpha: float = 1.0,
                 ar_indices=None, ridge_indices=None, standardize: bool = True,
                 penalty_scale: str = 'sum', dummy_indices=None):
        self.isDummy = isDummy
        self.p = p
        self.alpha = float(alpha)
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError('alpha must be finite and strictly positive')
        if penalty_scale not in ('sum', 'mean'):
            raise ValueError("penalty_scale must be 'sum' or 'mean'")
        if not isinstance(p, (int, np.integer)) or p < 0:
            raise ValueError('p must be a nonnegative integer')
        self.ar_indices = None if ar_indices is None else tuple(ar_indices)
        self.ridge_indices = None if ridge_indices is None else tuple(ridge_indices)
        self.standardize = standardize
        self.penalty_scale = penalty_scale
        self.dummy_indices = None if dummy_indices is None else tuple(dummy_indices)

    @staticmethod
    def _indices(indices, n):
        result = []
        for i in indices:
            if not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_)):
                raise ValueError('Column indices must be integers')
            j = int(i) + n if i < 0 else int(i)
            if not 0 <= j < n:
                raise ValueError(f'Column index {i} is outside {n} columns')
            result.append(j)
        if len(set(result)) != len(result):
            raise ValueError('Duplicate column indices')
        return np.asarray(result, dtype=int)

    def _partition(self, n):
        all_cols = np.arange(n)
        a, r = self.ar_indices, self.ridge_indices
        if a is None and r is None:
            a = range(self.p)
        a = None if a is None else self._indices(a, n)
        r = None if r is None else self._indices(r, n)
        if a is None:
            a = np.setdiff1d(all_cols, r)
        if r is None:
            r = np.setdiff1d(all_cols, a)
        if np.intersect1d(a, r).size or len(a) + len(r) != n:
            raise ValueError('AR and Ridge indices must partition all columns')
        return a, r

    def train(self, x_train, y_train):
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)
        if x.ndim != 2 or y.ndim not in (1, 2) or len(x) != len(y) or not len(x):
            raise ValueError('Invalid training shapes')
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Training data contain NaN or Inf')
        n, p = x.shape

        a, r = self._partition(p)
        # Unpenalized design, including an intercept even if a is empty.
        z = np.column_stack((np.ones(n), x[:, a]))
        y2 = y[:, None] if y.ndim == 1 else y
        e = x[:, r]
        if len(r):
            scaler = StandardScaler().fit(e) if self.standardize else None
            es = scaler.transform(e) if scaler is not None else e
            # One SVD of the small unpenalized design; residualize both blocks.
            projection = np.linalg.lstsq(z, np.column_stack((y2, es)), rcond=None)[0]
            k = y2.shape[1]
            ry = y2 - z @ projection[:, :k]
            re = es - z @ projection[:, k:]
            alpha = self.alpha * n if self.penalty_scale == 'mean' else self.alpha
            # sklearn's Cholesky solver uses the dual n x n system when d > n.
            ridge = Ridge(alpha=alpha, fit_intercept=False, solver='cholesky')
            ridge.fit(re, ry)
            gamma = np.asarray(ridge.coef_).reshape(k, len(r)).T
            # Recover the joint OLS coefficients, then undo scaling.
            beta = projection[:, :k] - projection[:, k:] @ gamma
            if scaler is not None:
                gamma = gamma / scaler.scale_[:, None]
                beta[0] -= scaler.mean_ @ gamma
        else:
            beta = np.linalg.lstsq(z, y2, rcond=None)[0]
            gamma = np.empty((0, y2.shape[1]))
        coef = np.zeros((p, y2.shape[1]), dtype=np.float64)
        coef[a] = beta[1:]
        coef[r] = gamma
        model = _PartialRidgeModel(coef[:, 0] if y.ndim == 1 else coef.T,
                                   float(beta[0, 0]) if y.ndim == 1 else beta[0])
        model.ar_indices_ = a
        model.ridge_indices_ = r
        return model

    def test(self, model, x_test):
        x = np.array(x_test, dtype=np.float64, copy=True)
        if self.isDummy:
            # Preserve ARLearner's original last-column-zeroing convention.
            indices = self._indices((-1,) if self.dummy_indices is None else
                                    self.dummy_indices, x.shape[1])
            x[:, indices] = 0.0
        return model.predict(x)
