import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestCentroid
from sklearn.utils.validation import check_is_fitted, validate_data


class EuclideanNearestCentroid(NearestCentroid):
    """Use the CM1 Euclidean distance for both predictions and rankings."""

    def __init__(self):
        super().__init__(metric="euclidean", shrink_threshold=None, priors="uniform")

    def _decision_function(self, X):
        # The default ranking scales by within-class deviation. Match predict's geometry.
        check_is_fitted(self, "centroids_")
        X = validate_data(self, X, reset=False, accept_sparse="csr", dtype=np.float64)
        return -euclidean_distances(X, self.centroids_, squared=True)
