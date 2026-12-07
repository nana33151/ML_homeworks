import numpy as np
from regression_tree import RegressionTree

import numpy as np
from regression_tree import RegressionTree


class GradientBoostingRegressor:
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.init_pred = 0.0

    def fit(self, X, y, feature_types):
        X = np.asarray(X)
        y = np.asarray(y, dtype=float)

        self.init_pred = float(np.mean(y))
        current_preds = np.full(len(y), self.init_pred, dtype=float)
        self.trees = []

        for _ in range(self.n_estimators):
            residuals = y - current_preds
            tree = RegressionTree(X, residuals, feature_types,
                                  max_depth=self.max_depth)
            current_preds += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        single = X.ndim == 1
        if single:
            X = X[None, :]

        preds = np.full(len(X), self.init_pred, dtype=float)
        for tree in self.trees:
            preds += self.learning_rate * tree.predict(X)

        return float(preds[0]) if single else preds

class GradientBoostingClassifier:
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=3,
                 eps=1e-6):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.eps = eps
        self.trees = []
        self.classes_ = None
        self.init_pred = None
        self._is_binary = None

    def fit(self, X, y, feature_types):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("Нужно минимум 2 класса")
        self.trees = []
        self._is_binary = (K == 2)

        if self._is_binary:
            self._fit_binary(X, y, feature_types)
        else:
            self._fit_multiclass(X, y, feature_types, K)
        return self

    def _fit_binary(self, X, y, feature_types):
        y_bin = (y == self.classes_[1]).astype(float)
        p0 = np.clip(y_bin.mean(), self.eps, 1 - self.eps)
        self.init_pred = float(np.log(p0 / (1 - p0)))
        F = np.full(len(y), self.init_pred, dtype=float)

        for _ in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-F))
            resid = y_bin - p
            tree = RegressionTree(X, resid, feature_types,
                                  max_depth=self.max_depth)
            F += self.learning_rate * tree.predict(X)
            self.trees.append(tree)

    def _fit_multiclass(self, X, y, feature_types, K):
        Y = np.zeros((len(y), K))
        for k, c in enumerate(self.classes_):
            Y[y == c, k] = 1.0

        priors = np.clip(Y.mean(axis=0), self.eps, 1.0)
        self.init_pred = np.log(priors)                   
        F = np.tile(self.init_pred, (len(y), 1))          

        for _ in range(self.n_estimators):
            P = self._softmax(F)
            trees_k = []
            for k in range(K):
                resid = Y[:, k] - P[:, k]
                tree = RegressionTree(X, resid, feature_types,
                                      max_depth=self.max_depth)
                F[:, k] += self.learning_rate * tree.predict(X)
                trees_k.append(tree)
            self.trees.append(trees_k)

    # ---- predict ----
    @staticmethod
    def _softmax(F):
        E = np.exp(F - F.max(axis=1, keepdims=True))
        return E / E.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        X = np.asarray(X)
        single = X.ndim == 1
        if single:
            X = X[None, :]

        if self._is_binary:
            F = np.full(len(X), self.init_pred, dtype=float)
            for tree in self.trees:
                F += self.learning_rate * tree.predict(X)
            p1 = 1.0 / (1.0 + np.exp(-F))
            proba = np.column_stack([1 - p1, p1])
        else:
            K = len(self.classes_)
            F = np.tile(self.init_pred, (len(X), 1))
            for trees_k in self.trees:
                for k in range(K):
                    F[:, k] += self.learning_rate * trees_k[k].predict(X)
            proba = self._softmax(F)

        return proba[0] if single else proba

    def predict(self, X):
        proba = self.predict_proba(X)
        single = np.asarray(X).ndim == 1
        if single:
            proba = proba[None, :]
        labels = self.classes_[np.argmax(proba, axis=1)]
        return labels[0] if single else labels

rng = np.random.default_rng(42)
X_train = np.column_stack([
    rng.uniform(0, 10, 100),   # continuous
    rng.integers(0, 3, 100),   # categorical
])
# Нелинейная зависимость: 5 * x0 + 10 * (если категория == 2) + шум
y_train = 5.0 * X_train[:, 0] + np.where(X_train[:, 1] == 2, 10.0, 0.0) + rng.normal(0, 1.0, 100)

gbr = GradientBoostingRegressor(n_estimators=40, learning_rate=0.1, max_depth=2)
gbr.fit(X_train, y_train, feature_types=["continuous", "categorical"])

preds = gbr.predict(X_train)
print("MSE до обучения (только среднее):", np.mean((y_train - np.mean(y_train)) ** 2))
print("MSE после 40 деревьев бустинга:  ", np.mean((y_train - preds) ** 2))
