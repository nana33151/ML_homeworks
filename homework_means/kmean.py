import numpy as np


class KMeans():
    def __init__(self, eps = 1e-4, max_iter = 300, n_centers = 3, random_state = 42):
        self.eps = eps
        self.max_iter = max_iter
        self.n_centers = n_centers
        self.random_state = random_state
        self.centers = None


    def center_init(self, X, n_centers):
        rng = np.random.default_rng(self.random_state)
        first_idx = rng.choice(len(X))
        first_center = X[first_idx]
        centers = [first_center] # k,d; X - n,d
        while len(centers) < n_centers:
            centers_broadcasted = np.array(centers)[None, : , :]
            X_broadcasted = X[:, None, :]
            mins = np.min(np.sum((X_broadcasted - centers_broadcasted)**2, axis = 2), axis = 1)
            centers_distancce = np.sum(np.min(np.sum((X_broadcasted - centers_broadcasted)**2, axis = 2), axis = 1), axis = 0)
            probabilities = mins/(centers_distancce + 1e-8)
            next_idx = rng.choice(len(X), p=probabilities)
            centers.append(X[next_idx])
        return np.array(centers)
        
    def center_update(self, X, centers):
        centers_broadcasted = centers[None, : , :]
        X_broadcasted = X[:, None, :]
        mins = np.argmin(np.sum((X_broadcasted - centers_broadcasted)**2, axis = 2), axis = 1)
        new_centers = []
        for i in range(self.n_centers):
            mask = (mins == i)
            filtered = X[mask] 
            if len(filtered) > 0:
                new_centers.append(filtered.mean(axis = 0))
            else:
                new_centers.append(centers[i])
        return np.array(new_centers)


    def loss(self, X, centers):
        centers_broadcasted = centers[None, : , :]
        X_broadcasted = X[:, None, :]
        centers_distancce = np.sum(np.min(np.sum((X_broadcasted - centers_broadcasted)**2, axis = 2), axis = 1), axis = 0)
        
        return centers_distancce
        

    def fit(self,X):
        initial_centers = self.center_init(X, self.n_centers)
        updated_centers = self.center_update(X, initial_centers)
        old_centers = initial_centers
        old_loss = self.loss(X, old_centers)
        for i in range(self.max_iter):
            loss = self.loss(X,updated_centers)
            if abs(loss - old_loss) < self.eps:
                break
            else:
                old_centers = updated_centers
                old_loss = loss
                updated_centers = self.center_update(X, updated_centers)
        self.centers = updated_centers
        return updated_centers

    def predict(self, X):
        X_broadcasted = X[:, None, :]
        centers_broadcasted = self.centers[None, :, :]
        dists = np.sum((X_broadcasted - centers_broadcasted)**2, axis=2)
        return np.argmin(dists, axis=1)