# kmeans

Zero-dependency **k-means clustering** in pure Python (Python 3.8+ stdlib
only): deterministic k-means++ initialisation, Lloyd's algorithm with
tolerance-based convergence, inertia, silhouette score, and automatic `k`
selection (elbow / best silhouette).

## Usage

```bash
python -m kmeans --data points.csv --k 3 --json
python -m kmeans --data points.csv --k 0 --min-k 2 --max-k 8 --json
python -m kmeans --features "0,0;0.1,0.2;5,5;5.2,5.1;10,0;10.1,0.1" --k 3 --seed 1
```

```python
from kmeans import KMeans, kmeans_pp_init, silhouette_score, inertia

km = KMeans(k=3, seed=42)
km.fit(points)              # [[x, y], ...]
km.labels                   # cluster index per point
km.centroids                # [[cx, cy], ...]
km.inertia_                 # sum of squared distances to assigned centroid
km.predict([[0.05, 0.1]])   # -> 0

silhouette_score(points, km.labels)
best = KMeans(k=0, min_k=2, max_k=8, seed=0).fit(points)  # chooses k by silhouette
```

## How it works

- **k-means++** (seeded): first centroid uniform over points; each next
  centroid sampled with probability proportional to squared distance to the
  nearest chosen centroid. Deterministic for a given `seed`.
- **Lloyd's iterations**: assign each point to its nearest centroid (ties go
  to the lower centroid index), recompute centroids as means, stop when the
  centroid shift `max |new - old|` is `< tol` (default `1e-6`) or after
  `max_iter` (default 100).
- Empty clusters are re-seeded from the point farthest from its centroid.
- `KMeans(k=0, min_k, max_k)` tries every `k` in `[min_k, max_k]` and picks the
  one with the best silhouette; ties prefer the smaller `k`. `history` lists
  `(k, inertia, silhouette)` for each tried value.
- `silhouette_score(points, labels)` — standard definition: for each point
  `s = (b - a) / max(a, b)` where `a` is mean distance within its cluster and
  `b` the smallest mean distance to any other cluster; mean over points;
  singleton clusters score 0.

## Honest scope

- Euclidean distance and numeric (float) features only; no mixed categorical
  data, no kernel k-means, no variational/Dirichlet models.
- `silhouette_score` is O(n²) in pure Python: fine for a few thousand points,
  slow beyond; `inertia`/`fit` are O(n·k·d·iters).
- Automatic `k` selection via silhouette can be fooled by elongated or
  nested clusters (a limitation of silhouette itself, not just this code).
- k-means assumes clusters are roughly spherical and equally sized where
  variance differs; it will split large clusters. It is also a local method:
  increase `n_init` to take the best of several runs.
- No sampling/streaming k-means; all points are kept in memory.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover k-means++ determinism with a seed (and different seeds differing),
separation of clearly clustered 1-D/2-D data, exact centroid recovery for a
symmetric 2-cluster case, convergence being reached (no further shift),
empty-cluster re-seeding, inertia decreasing with more clusters on separable
data, silhouette = 1 for perfectly separated clusters and low for random
overlap, automatic `k` choice recovering the planted number of clusters,
`predict`, and the CLI (CSV input, JSON output, `--k 0` sweep).

## License

MIT
