"""Downstream assertions: Any must not escape Ridge's fluent API."""
import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

from sklearn_rust import Ridge


class CustomRidge(Ridge):
    pass


x = np.array([[0., 1.], [1., 0.], [2., 1.]])
y = np.array([1., 2., 4.])
targets = np.column_stack((y, 10. + 2. * y))
query = np.array([[0.5, 1.], [3., 0.]])

assert_type(Ridge().fit(x, y), Ridge)
assert_type(Ridge().fit(x, targets), Ridge)
assert_type(Ridge().fit(x, y).predict(query), NDArray[np.float64])
assert_type(Ridge().fit(x, targets).predict(query), NDArray[np.float64])
assert_type(Ridge().fit(x, targets, sample_weight=[1., 2., 1.]), Ridge)
assert_type(Ridge().partial_fit(x, y), Ridge)
assert_type(Ridge().partial_fit(x, y).predict(query), NDArray[np.float64])
assert_type(CustomRidge().fit(x, y), CustomRidge)
assert_type(CustomRidge().partial_fit(x, y), CustomRidge)

# --strict reports an unused ignore if the required target becomes optional or Any.
Ridge().fit(x)  # type: ignore[call-arg]
