import numpy as np
from tree import Tree
from regression_tree import RegressionTree

class RandomForest:
    def __init__(self, n_estimators=10, max_features="sqrt",
                 random_state=None, task="classification", **tree_kwargs):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state
        self.task = task
        self.tree_kwargs = tree_kwargs
        self.trees = []

    def _resolve_k(self, n_features):
        mf = self.max_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, int):
            return mf
        return n_features

    def fit(self, X, y, feature_types):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        X = np.asarray(X)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        k = self._resolve_k(n_features)

        self.trees = []
        for _ in range(self.n_estimators):
            idx = np.random.choice(n_samples, size=n_samples, replace=True)
            if self.task == "classification":
                tree = Tree(X[idx], y[idx], feature_types,
                            max_features=k, **self.tree_kwargs)
            elif self.task == "regression":
                tree = RegressionTree(X[idx], y[idx].astype(float), feature_types,
                                      max_features=k, **self.tree_kwargs)
            else:
                raise ValueError(f"Неизвестный task: {self.task!r}")
            self.trees.append(tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        single = X.ndim == 1
        if single:
            X = X[None, :]

        all_preds = np.array([tree.predict(X) for tree in self.trees])
        
        final_preds = []
        for col in all_preds.T:
            vals, counts = np.unique(col, return_counts=True)
            final_preds.append(vals[np.argmax(counts)])

        res = np.array(final_preds)
        return res[0] if single else res

# 1. Генерируем синтетический датасет (200 объектов, 4 признака: 2 числовых + 2 категориальных)
rng = np.random.default_rng(42)
n_samples = 200

x0 = rng.uniform(0, 10, size=n_samples)       # continuous
x1 = rng.uniform(-5, 5, size=n_samples)       # continuous
x2 = rng.integers(0, 3, size=n_samples)       # categorical (3 категории: 0, 1, 2)
x3 = rng.integers(0, 2, size=n_samples)       # categorical (2 категории: 0, 1)

X_data = np.column_stack([x0, x1, x2, x3])
feature_types = ["continuous", "continuous", "categorical", "categorical"]

# Истинное правило для класса 1
y_clean = ((x0 > 5.0) & (x1 > 0.0) | (x2 == 2)).astype(int)

# Добавляем 15% случайного шума в обучающие метки, чтобы спровоцировать переобучение
y_noisy = y_clean.copy()
noise_idx = rng.choice(n_samples, size=int(0.15 * n_samples), replace=False)
y_noisy[noise_idx] = 1 - y_noisy[noise_idx]

# 2. Делим на train (обучаем на зашумлённых данных) и test (проверяем на чистых)
split = 140
X_train, y_train = X_data[:split], y_noisy[:split]
X_test, y_test = X_data[split:], y_clean[split:]

# 3. Обучаем одиночное дерево
single_tree = Tree(X_train, y_train, feature_types=feature_types)
tree_acc = (single_tree.predict(X_test) == y_test).mean()

# 4. Обучаем случайный лес из 25 деревьев
rf = RandomForest(n_estimators=25, max_features="sqrt", random_state=42)
rf.fit(X_train, y_train, feature_types=feature_types)
rf_acc = (rf.predict(X_test) == y_test).mean()

# 5. Сравниваем результаты
print(f"Точность одиночного дерева на тесте: {tree_acc:.3f}")
print(f"Точность случайного леса на тесте:   {rf_acc:.3f}")
print("Пример предсказания для 1 объекта:", rf.predict(X_test[0]), "| Истина:", y_test[0])
