from multileaves_tree_model import Route, ContinuousRoute, CategoricalRoute, Leaf, Split, Node
def child_index(x, route:Route):
    match route:
        case ContinuousRoute(feature = f, thresholds=ts):
            v = x[f]
            i=0
            while i < len(ts) and v > ts[i]:
                i += 1
            return i
        case CategoricalRoute(feature=f, mapping=m):
            for cat, idx in m:
                if cat == x[f]:
                    return idx
            raise ValueError(f"unknown category {x[f]!r} for feature {f}")

    def predict(node:Node,x):
        match Node:
            case Leaf(prediction = p):
                return p
            case Split(route = r, children= c):
                return predict(c[child_index(x,r)], x)