import os
import numpy as np
import hannoy
from hannoy import Metric
import tempfile

from ..base.module import BaseANN


def get_hannoy_metric(metric: str) -> Metric:
    if metric == "angular":
        return Metric.COSINE
    if metric == "euclidean":
        return Metric.EUCLIDEAN

    # panic otherwise
    raise ValueError("Metric not supported!")


class Hannoy(BaseANN):
    # this is set by the config `args`
    def __init__(self, metric: str, m: int, ef: int):
        self._tempdir = tempfile.gettempdir()
        # build params
        self._metric = get_hannoy_metric(metric)
        self._ef_construction = ef
        self._m = m
        # search params
        self._ef_search = None

    def fit(self, X):
        self.hannoy = hannoy.Database(self._tempdir, self._metric)

        with self.hannoy.writer(X.shape[1], m=self._m, ef=self._ef_construction) as writer:
            for i, x in enumerate(X):
                writer.add_item(i, x.tolist())

        # init reader here to madvise outside of timed loop
        self.fetch_file()
        self.reader = self.hannoy.reader()

    # this is set by the config `query_args`
    def set_query_arguments(self, ef_search):
        self._ef_search = ef_search

    def query(self, v, n: int):
        nns = self.reader.by_vec(v.tolist(), n, self._ef_search)
        return np.array([idx for idx, _dist in nns])

    def __str__(self):
        return f"Hannoy(m={self._m}, ef={self._ef_construction})"

    # override since index not in RAM
    def get_memory_usage(self):
        """Returns the current memory usage of this ANN algorithm instance in kilobytes."""
        db_path = os.path.join(self._tempdir, "data.mdb")
        try:
            size = os.path.getsize(db_path)
            return size / 1024
        except FileNotFoundError:
            return 0

    def fetch_file(self):
        import mmap

        db_path = os.path.join(self._tempdir, "data.mdb")

        with open(db_path, "rb") as f:
            fd = f.fileno()
            mm = mmap.mmap(fd, os.stat(fd).st_size, access=mmap.ACCESS_READ)
            mm.madvise(mmap.MADV_WILLNEED)
            mm.read()
