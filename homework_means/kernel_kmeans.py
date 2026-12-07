import numpy as np
class KKmeans():
    def __init__(self, eps=1e-4, max_iter=300, n_centers=3,
                random_state=42, gamma=1.0):
        self.eps = eps,
        self.max_iter = max_iter
        self.n_centers = n_centers
        self.random_state = random_state
        self.centers = None
        self.gamma = gamma
        self.K = self.X_ = self.labels_ = None

    def _dists(self, assign):
        diag = np.diag(self.K)
        D = np.full((len(diag), self.n_centers), np.inf)
        for k in range(self.n_centers):
            m = assign == k
            if m.any():
                D[:, k] = diag - 2*self.K[:, m].mean(1) + self.K[np.ix_(m, m)].mean()
        return D

    def fit(self, X):
        self.K = np.exp(-self.gamma * ((X[:, None] - X[None])**2).sum(-1))
        self.X_ = X
        rng = np.random.default_rng(self.random_state)
        diag = np.diag(self.K)
        idx = [rng.integers(len(X))]
        while len(idx) < self.n_centers:            # k-means++ в ядровом пространстве
            d = (diag[:, None] - 2*self.K[:, idx] + diag[idx][None]).min(1).clip(0)
            idx.append(rng.choice(len(X), p=d / (d.sum() + 1e-8)))
        assign = np.full(len(X), -1); assign[idx] = np.arange(self.n_centers)
        prev = np.inf
        for _ in range(self.max_iter):
            new = self._dists(assign).argmin(1)
            loss = self._dists(new).min(1).sum()
            if abs(loss - prev) < self.eps: assign = new; break
            prev, assign = loss, new
        self.labels_ = assign
        # centers оставлены только для совместимости/отладки — predict их не использует
        self.centers = np.array([X[assign == k].mean(0) for k in range(self.n_centers)])
        return self.centers

    def predict(self, X):
        K_new = np.exp(-self.gamma * ((X[:, None] - self.X_[None])**2).sum(-1))
        D = np.empty((len(X), self.n_centers))
        for k in range(self.n_centers):
            m = self.labels_ == k
            D[:, k] = 1 - 2*K_new[:, m].mean(1) + self.K[np.ix_(m, m)].mean()
        return D.argmin(1)