import numpy as np

def entropy(y):
    _, counts = np.unique(y, return_counts=True)
    probs = counts/len(y)
    probs = probs[probs > 0]

    return -np.sum(probs * np.log2(probs))

def split_info(feature_column):
    _, counts = np.unique(feature_column, return_counts=True)
    probs = counts/len(feature_column)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

def gain_ratio(X_column, y):
    parent_entropy = entropy(y)
    values, counts = np.unique(X_column, return_counts = True)
    weighted_child_entropy = 0.0

    for val, count in zip(values, counts):
        subset_y = y[X_column == val]
        weight = count / len(y)
        weighted_child_entropy += weight * entropy(subset_y)

    info_gain = parent_entropy - weighted_child_entropy

    s_info = split_info(X_column)
    
    if s_info == 0:
        return 0.0

    return info_gain / s_info

