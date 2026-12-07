import multileaves_tree_model as mtm
import numpy as np
from metrics import *

class Tree():
    def __init__(self,X,y, feature_types, max_features=None, max_depth=None, min_samples__split=2):
        self.feature_types = feature_types 
        self.MIN_GAIN_RATIO = 1e-10
        self.max_features= max_features
        self.max_depth=None
        self.min_samples_split=2
        self.root = self.__build__(X,y)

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
                raise ValueError(
                    f"Неизвестная категория {v!r} для признака #{f}"
                )

    def _predict_node(self, node: mtm.Node, x) -> int | float:
        match node:
            case mtm.Leaf(prediction=p):
                return p
            case mtm.Split(route=r, children=children):
                idx = self._child_index(x, r)
                return self._predict_node(children[idx], x)
            case _:
                raise TypeError(f"Неизвестный тип узла: {type(node).__name__}")

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            return self._predict_node(self.root, X)
        return np.array([self._predict_node(self.root, row) for row in X])

    def _feature_kind(self, feature_idx):
        t = self.feature_types[feature_idx]
        if isinstance(t, str):
            return t.lower()
        return str(t.value).lower()

    def __best_split__(self, X, y) -> tuple[mtm.Route, float]|None:

        n_features = X.shape[1]
        best_gain_ratio = self.MIN_GAIN_RATIO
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
                gr = gain_ratio(col, y)
                if gr > best_gain_ratio:
                    best_gain_ratio = gr
                    mapping = tuple(
                        (val, i) for i, val in enumerate(unique_vals.tolist())
                    )
                    best_route = mtm.CategoricalRoute(
                        feature=feature, mapping=mapping
                    )

            elif kind == "continuous":
                sorted_vals = np.sort(unique_vals)
                medians = (sorted_vals[:-1] + sorted_vals[1:]) / 2.0

                for m in medians:
                    binarized = (col > m).astype(int)
                    gr = gain_ratio(binarized, y)
                    if gr > best_gain_ratio:
                        best_gain_ratio = gr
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
        return best_route, best_gain_ratio

    def __build__(self,X,y, depth=0) -> mtm.Node:
        unique = np.unique(y)
        vals, counts = np.unique(y, return_counts=True)
        majority = vals[np.argmax(counts)]
        stop = (
            len(vals) == 1
            or (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < self.min_samples_split
        )
        if stop:
            return mtm.Leaf(prediction=majority,
                            n_samples=len(y),
                            impurity=entropy(y))
        else:
            result = self.__best_split__(X,y)
            if result is None:
                vals, counts = np.unique(y, return_counts=True)
                return mtm.Leaf(
                    prediction=vals[np.argmax(counts)],
                    n_samples=len(y),
                    impurity=entropy(y),
                )
            route,gain = result
            col = X[:, route.feature]
            children = []
            vals, counts = np.unique(y, return_counts=True)
            majority = vals[np.argmax(counts)]
            dummy_leaf = mtm.Leaf(prediction=majority, n_samples=0, impurity=0.0)
        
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
                    impurity=entropy(y),
                )
        
    def _post_pruning_node(self, X, y, node:mtm.Node):
            vals, counts = np.unique(y, return_counts=True)
            dummy_leaf = mtm.Leaf(prediction=vals[np.argmax(counts)], n_samples=y, impurity=entropy(y))
            predictions_dummy = np.array([self._predict_node(dummy_leaf, row) for row in X])
            predictions_node = np.array([self._predict_node(node, row) for row in X])
            mask_dummy = predictions_dummy == y
            mask_node = predictions_node == y
            dummy_counts = mask_dummy.sum()
            node_counts = mask_node.sum()
            if dummy_counts > node_counts:
                return dummy_leaf
            else:
                return node
            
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

# Обучающая выборка (с одним шумовым выбросом на x0=2.0, x1=0)
X_train = np.array([
    [1.0, 0], [1.0, 1],
    [2.0, 0], [2.0, 1],
    [3.0, 0], [3.0, 1],
])
y_train = np.array([0, 0, 0, 1, 1, 1])  # выброс в 3-м элементе

# Валидационная выборка (истинная закономерность: x0 >= 2.0 -> класс 1)
X_val = np.array([
    [1.0, 0], [1.0, 1],
    [2.0, 0], [2.0, 1],
    [3.0, 0], [3.0, 1],
])
y_val = np.array([0, 0, 1, 1, 1, 1])

def count_nodes(node):
    if isinstance(node, mtm.Leaf):
        return 1
    return 1 + sum(count_nodes(c) for c in node.children)

tree = Tree(X_train, y_train, feature_types=["continuous", "categorical"])

print("До прунинга:")
print("  Узлов в дереве:", count_nodes(tree.root))
print("  Точность на val:", (tree.predict(X_val) == y_val).mean())

tree.__post_pruning__(X_val, y_val)

print("После прунинга:")
print("  Узлов в дереве:", count_nodes(tree.root))
print("  Точность на val:", (tree.predict(X_val) == y_val).mean())
