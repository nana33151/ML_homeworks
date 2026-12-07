import multileaves_tree_model as mtm
import numpy as np


class RegressionTree:
    def __init__(self, X, y, feature_types, max_features = None, max_depth=5, min_samples_split=2):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.MIN_MSE_DECREASE = 1e-10
        self.root = self.__build__(np.asarray(X), np.asarray(y, dtype=float), depth=0)

    def _child_index(self, x, route: mtm.Route) -> int:
        match route:
            case mtm.ContinuousRoute(feature=f, thresholds=ts):
                v = x[f]
                i = 0
                while i < len(ts) and v > ts[i]:
                    i += 1
                return i
            case mtm.CategoricalRoute(feature=f, mapping=m):
                v = x[f]
                if hasattr(v, "item"):
                    v = v.item()
                for cat, idx in m:
                    if cat == v:
                        return idx
                raise ValueError(f"Неизвестная категория {v!r} для признака #{f}")

    def _predict_node(self, node: mtm.Node, x) -> float:
        match node:
            case mtm.Leaf(prediction=p):
                return float(p)
            case mtm.Split(route=r, children=children):
                idx = self._child_index(x, r)
                return self._predict_node(children[idx], x)
            case _:
                raise TypeError(f"Неизвестный тип узла: {type(node).__name__}")

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            return self._predict_node(self.root, X)
        return np.array([self._predict_node(self.root, row) for row in X], dtype=float)

    def _feature_kind(self, feature_idx):
        t = self.feature_types[feature_idx]
        if isinstance(t, str):
            return t.lower()
        return str(t.value).lower()

    def _mse(self, y: np.ndarray) -> float:
        return float(np.var(y)) if len(y) > 0 else 0.0

    def __best_split__(self, X, y) -> tuple[mtm.Route, float] | None:
        n_samples, n_features = X.shape
        parent_mse = self._mse(y)
        best_gain = self.MIN_MSE_DECREASE
        best_route = None

        if self.max_features is not None and self.max_features < n_features:
            features = np.random.choice(n_features, self.max_features, replace=False)
        else:
            features = range(n_features)

        for feature in features:
            col = X[:, feature]
            unique_vals = np.unique(col)
            if len(unique_vals) < 2:
                continue

            kind = self._feature_kind(feature)

            if kind == "categorical":
                # Взвешенная MSE после разбиения по всем категориям
                children_mse = sum(
                    (np.sum(col == val) / n_samples) * self._mse(y[col == val])
                    for val in unique_vals
                )
                gain = parent_mse - children_mse
                if gain > best_gain:
                    best_gain = gain
                    mapping = tuple(
                        (val, i) for i, val in enumerate(unique_vals.tolist())
                    )
                    best_route = mtm.CategoricalRoute(feature=feature, mapping=mapping)

            elif kind == "continuous":
                sorted_vals = np.sort(unique_vals)
                medians = (sorted_vals[:-1] + sorted_vals[1:]) / 2.0

                for m in medians:
                    left_mask = col <= m
                    right_mask = ~left_mask
                    w_left = left_mask.sum() / n_samples
                    w_right = 1.0 - w_left

                    gain = parent_mse - (
                        w_left * self._mse(y[left_mask])
                        + w_right * self._mse(y[right_mask])
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_route = mtm.ContinuousRoute(
                            feature=feature,
                            thresholds=(float(m),),
                        )
            else:
                raise ValueError(
                    f"Неизвестный тип признака #{feature}: {kind!r}. "
                    f"Ожидается 'categorical' или 'continuous'."
                )

        if best_route is None:
            return None
        return best_route, best_gain

    def __build__(self, X, y, depth=0) -> mtm.Node:
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or self._mse(y) < self.MIN_MSE_DECREASE
        ):
            return mtm.Leaf(
                prediction=float(np.mean(y)),
                n_samples=len(y),
                impurity=self._mse(y),
            )

        result = self.__best_split__(X, y)
        if result is None:
            return mtm.Leaf(
                prediction=float(np.mean(y)),
                n_samples=len(y),
                impurity=self._mse(y),
            )

        route, _ = result
        col = X[:, route.feature]
        children = []
        dummy_leaf = mtm.Leaf(prediction=float(np.mean(y)), n_samples=0, impurity=0.0)

        match route:
            case mtm.CategoricalRoute():
                for cat, _ in route.mapping:
                    mask = col == cat
                    if mask.any():
                        children.append(self.__build__(X[mask], y[mask], depth + 1))
                    else:
                        children.append(dummy_leaf)

            case mtm.ContinuousRoute():
                prev = -np.inf
                for th in route.thresholds:
                    mask = (col > prev) & (col <= th)
                    if mask.any():
                        children.append(self.__build__(X[mask], y[mask], depth + 1))
                    else:
                        children.append(dummy_leaf)
                    prev = th

                mask = col > prev
                if mask.any():
                    children.append(self.__build__(X[mask], y[mask], depth + 1))
                else:
                    children.append(dummy_leaf)

        return mtm.Split(
            route=route,
            children=tuple(children),
            n_samples=len(y),
            impurity=self._mse(y),
        )
    
    def _post_pruning_node(self, X, y, node: mtm.Node):
        dummy_leaf = mtm.Leaf(
            prediction=float(np.mean(y)),
            n_samples=len(y),
            impurity=self._mse(y),
        )
        pred_dummy = np.array([self._predict_node(dummy_leaf, row) for row in X])
        pred_node = np.array([self._predict_node(node, row) for row in X])

        mse_dummy = np.mean((pred_dummy - y) ** 2)
        mse_node = np.mean((pred_node - y) ** 2)

        return dummy_leaf if mse_dummy <= mse_node else node

    def __post_pruning__(self, X, y, node=None):
        is_root = node is None
        if is_root:
            node = self.root

        if isinstance(node, mtm.Leaf) or len(y) == 0:
            return node

        col = X[:, node.route.feature]
        new_children = []

        match node.route:
            case mtm.CategoricalRoute(mapping=mapping):
                for (cat, _), child in zip(mapping, node.children):
                    mask = col == cat
                    new_children.append(self.__post_pruning__(X[mask], y[mask], child))

            case mtm.ContinuousRoute(thresholds=thresholds):
                prev = -np.inf
                for th, child in zip(thresholds, node.children[:-1]):
                    mask = (col > prev) & (col <= th)
                    new_children.append(self.__post_pruning__(X[mask], y[mask], child))
                    prev = th
                mask = col > prev
                new_children.append(self.__post_pruning__(X[mask], y[mask], node.children[-1]))

        updated_node = mtm.Split(
            route=node.route,
            children=tuple(new_children),
            n_samples=node.n_samples,
            impurity=node.impurity,
        )

        pruned = self._post_pruning_node(X, y, updated_node)
        if is_root:
            self.root = pruned
        return pruned


# --- Пример проверки регрессионного дерева ---
X_reg = np.array([
    [1.0, 0], [1.5, 1],
    [3.0, 0], [3.5, 1],
    [5.0, 0], [5.5, 1],
])
y_reg = np.array([10.0, 12.0, 20.0, 22.0, 30.0, 32.0])

reg_tree = RegressionTree(X_reg, y_reg, feature_types=["continuous", "categorical"], max_depth=3)
print("Предсказания:", reg_tree.predict(X_reg))
print("MSE на train:", np.mean((reg_tree.predict(X_reg) - y_reg) ** 2))
