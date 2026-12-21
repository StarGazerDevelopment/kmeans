"""Zero-dependency k-means clustering (stdlib only)."""
from .kmeans import (  # noqa: F401
    KMeans,
    KMeansError,
    inertia,
    kmeans_pp_init,
    silhouette_score,
)

__version__ = "1.0.0"
