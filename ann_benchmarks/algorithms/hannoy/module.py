import numpy as np
import hannoy
from hannoy import Metric
import tempfile

from ..base.module import BaseANN

LMDB_INDEX: int = 0


def get_hannoy_metric(metric: str) -> Metric:
    if metric=="angular":
        return Metric.COSINE
    if metric=="euclidean":
        return Metric.EUCLIDEAN
    
    # panic otherwise
    raise ValueError("Metric not supported!")


class Hannoy(BaseANN):
    # this is set by the config `args`
    def __init__(self, metric: str, ef: int):
        # build
        self._metric = get_hannoy_metric(metric)
        self._ef_construction = ef
        # search
        self._ef_search = None

    def fit(self, X):
        self.hannoy = hannoy.Database(tempfile.gettempdir(), self._metric)

        with self.hannoy.writer(LMDB_INDEX, X.shape[1]) as writer:
            writer.ef_construction = self._ef_construction
            for i, x in enumerate(X):
                writer.add_item(i, x.tolist())

    # this is set by the config `query_args`
    def set_query_arguments(self, ef_search):
        self._ef_search = ef_search

    def query(self, v, n: int):
        reader = self.hannoy.reader(LMDB_INDEX)
        nns = reader.by_vec(v.tolist(), n, self._ef_search)
        return np.array([idx for idx, _dist in nns])


    def __str__(self):
        return "hannoy"
