"""k-means clustering with k-means++ initialisation (stdlib only)."""
from __future__ import annotations

import math
import random


class KMeansError(ValueError):
    pass


def _validate_points(points):
    if not isinstance(points, (list, tuple)) or not points:
        raise KMeansError("points must be a non-empty list of numeric vectors")
    dim = None
    out = []
    for i, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or not point:
            raise KMeansError(f"point {i} must be a non-empty list of numbers")
        if dim is None:
            dim = len(point)
        elif len(point) != dim:
            raise KMeansError("all points must have the same dimension")
        row = []
        for value in point:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise KMeansError(f"point {i} contains a non-number: {value!r}")
            if math.isnan(value) or math.isinf(value):
                raise KMeansError(f"point {i} contains a non-finite value")
            row.append(float(value))
        out.append(row)
    return out


def _sq_dist(a, b):
    total = 0.0
    for x, y in zip(a, b):
        diff = x - y
        total += diff * diff
    return total


def _dist(a, b):
    return math.sqrt(_sq_dist(a, b))


def kmeans_pp_init(points, k, seed=None, rng=None):
    """k-means++ seeding; returns list of k centroids (copies of points)."""
    if rng is None:
        rng = random.Random(seed)
    points = list(points)
    n = len(points)
    if k <= 0 or k > n:
        raise KMeansError(f"k must be between 1 and {n}")
    first = rng.randrange(n)
    centroids = [list(points[first])]
    closest = [_sq_dist(point, centroids[0]) for point in points]
    while len(centroids) < k:
        total = sum(closest)
        if total <= 0:
            # all remaining points coincide with chosen centroids: pick any unused point
            unused = [i for i in range(n) if all(_sq_dist(points[i], c) > 0 for c in centroids)]
            if not unused:
                centroids.append(list(points[rng.randrange(n)]))
                closest.append(0.0)
                continue
            index = unused[rng.randrange(len(unused))]
        else:
            threshold = rng.random() * total
            cumulative = 0.0
            index = n - 1
            for i, d in enumerate(closest):
                cumulative += d
                if cumulative >= threshold:
                    index = i
                    break
        centroids.append(list(points[index]))
        for i in range(n):
            d = _sq_dist(points[i], centroids[-1])
            if d < closest[i]:
                closest[i] = d
    return centroids


def _assign(points, centroids):
    labels = []
    for point in points:
        best = 0
        best_d = _sq_dist(point, centroids[0])
        for c in range(1, len(centroids)):
            d = _sq_dist(point, centroids[c])
            if d < best_d:
                best_d = d
                best = c
        labels.append(best)
    return labels


def _centroids_from_labels(points, labels, k):
    dim = len(points[0])
    sums = [[0.0] * dim for _ in range(k)]
    counts = [0] * k
    for point, label in zip(points, labels):
        conv = sums[label]
        for j in range(dim):
            conv[j] += point[j]
        counts[label] += 1
    centroids = []
    for c in range(k):
        if counts[c] == 0:
            centroids.append(None)
        else:
            centroids.append([value / counts[c] for value in sums[c]])
    return centroids, counts


def _reseed_empty(points, centroids, labels):
    """Replace empty centroids with the point farthest from its assigned centroid."""
    dim = len(points[0])
    counts = [0] * len(centroids)
    for label in labels:
        counts[label] += 1
    for c, count in enumerate(counts):
        if count == 0:
            worst_index = 0
            worst_dist = -1.0
            for i, point in enumerate(points):
                d = _sq_dist(point, centroids[labels[i]])
                if d > worst_dist:
                    worst_dist = d
                    worst_index = i
            centroids[c] = list(points[worst_index])
            labels[worst_index] = c
    return centroids, labels


def inertia(points, labels, centroids):
    total = 0.0
    for point, label in zip(points, labels):
        total += _sq_dist(point, centroids[label])
    return total


def silhouette_score(points, labels):
    points = _validate_points(points)
    if not isinstance(labels, (list, tuple)) or len(labels) != len(points):
        raise KMeansError("labels must be a list with one label per point")
    clusters = {}
    for i, label in enumerate(labels):
        if isinstance(label, bool) or not isinstance(label, int) or label < 0:
            raise KMeansError(f"labels must be non-negative integers, got {label!r}")
        clusters.setdefault(label, []).append(i)
    if len(clusters) < 2:
        raise KMeansError("silhouette_score needs at least two clusters")
    n = len(points)
    silhouette = [0.0] * n
    for i in range(n):
        own = labels[i]
        own_members = clusters[own]
        if len(own_members) <= 1:
            silhouette[i] = 0.0
            continue
        a = sum(_dist(points[i], points[j]) for j in own_members if j != i) / (len(own_members) - 1)
        b = None
        for other, members in clusters.items():
            if other == own:
                continue
            mean_d = sum(_dist(points[i], points[j]) for j in members) / len(members)
            if b is None or mean_d < b:
                b = mean_d
        silhouette[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return sum(silhouette) / n


class KMeans:
    def __init__(self, k, seed=None, max_iter=100, tol=1e-6, n_init=1,
                 min_k=2, max_k=8):
        self.k = k
        self.seed = seed
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.min_k = min_k
        self.max_k = max_k
        self.centroids = None
        self.labels = None
        self.inertia_ = None
        self.history = []
        self.chosen_k = None

    def _fit_one(self, points, k, rng):
        n = len(points)
        if k < 1 or k > n:
            raise KMeansError(f"k must be between 1 and {n}, got {k}")
        centroids = kmeans_pp_init(points, k, rng=rng)
        labels = None
        for iteration in range(self.max_iter):
            labels = _assign(points, centroids)
            if any(labels.count(c) == 0 for c in range(k)):
                centroids, labels = _reseed_empty(points, centroids, labels)
            new_centroids, _counts = _centroids_from_labels(points, labels, k)
            max_shift = 0.0
            for old, new in zip(centroids, new_centroids):
                if new is None:
                    continue
                shift = max(abs(a - b) for a, b in zip(old, new))
                max_shift = max(max_shift, shift)
            centroids = [list(new) if new is not None else list(old)
                         for old, new in zip(centroids, new_centroids)]
            if max_shift < self.tol:
                break
        labels = _assign(points, centroids)
        return centroids, labels, inertia(points, labels, centroids)

    def fit(self, points):
        points = _validate_points(points)
        rng = random.Random(self.seed)
        self.history = []
        if self.k == 0:
            if not (1 <= self.min_k <= self.max_k):
                raise KMeansError("min_k must be >= 1 and <= max_k")
            if self.max_k > len(points):
                raise KMeansError(f"max_k {self.max_k} exceeds number of points {len(points)}")
            best = None
            for k in range(self.min_k, self.max_k + 1):
                centroids, labels, inertia_value = self._fit_with_restarts(points, k, rng)
                try:
                    score = silhouette_score(points, labels) if k >= 2 else None
                except KMeansError:
                    score = None
                self.history.append({"k": k, "inertia": inertia_value, "silhouette": score})
                rank = (score if score is not None else -2.0, -k)
                if best is None or rank > best[0]:
                    best = (rank, k, centroids, labels, inertia_value)
            _rank, chosen_k, centroids, labels, inertia_value = best
            self.chosen_k = chosen_k
            self.centroids = centroids
            self.labels = labels
            self.inertia_ = inertia_value
            return self
        centroids, labels, inertia_value = self._fit_with_restarts(points, self.k, rng)
        self.chosen_k = self.k
        self.centroids = centroids
        self.labels = labels
        self.inertia_ = inertia_value
        return self

    def _fit_with_restarts(self, points, k, rng):
        best = None
        restarts = max(1, self.n_init)
        for _ in range(restarts):
            centroids, labels, inertia_value = self._fit_one(points, k, rng)
            if best is None or inertia_value < best[2]:
                best = (centroids, labels, inertia_value)
        return best

    def predict(self, points):
        if self.centroids is None:
            raise KMeansError("call fit() first")
        points = _validate_points(points)
        for point in points:
            if len(point) != len(self.centroids[0]):
                raise KMeansError("point dimension does not match fitted centroids")
        return _assign(points, self.centroids)
