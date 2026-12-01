import warnings

import numpy as np
import pytest

from reinvent.scoring.aggregators import arithmetic_mean
from reinvent.scoring.aggregators import geometric_mean


def test_arithmetic_mean():
    data1 = np.array([-4.43, -1.94, -2.93, 8.50, 3.71], dtype=np.float32)
    weight1 = 2.71828

    data2 = np.array([0.90, -7.40, 0.47, 2.29, -1.94], dtype=np.float32)
    weight2 = 3.14159
    data = [(data1, weight1), (data2, weight2)]

    result = arithmetic_mean(data)
    assert np.allclose(result, [-1.57, -4.86, -1.10, 5.17, 0.68], atol=1e-2)


def test_arithmetic_mean_nan():
    data1 = np.array([-4.43, -1.94, -2.93, 8.50, 3.71], dtype=np.float32)
    weight1 = 2.71828

    data2 = np.array([0.90, -7.40, np.nan, 2.29, -1.94], dtype=np.float32)
    weight2 = 3.14159
    data = [(data1, weight1), (data2, weight2)]

    result = arithmetic_mean(data)
    assert np.allclose(result, [-1.57, -4.86, -2.93, 5.17, 0.68], atol=1e-2)


def test_geometric_mean():
    data1 = np.array([4.43, 1.94, 2.93, 8.50, 3.71], dtype=np.float32)
    weight1 = 2.71828

    data2 = np.array([0.90, 7.40, 0.47, 2.29, 1.94], dtype=np.float32)
    weight2 = 3.14159
    data = [(data1, weight1), (data2, weight2)]

    result = geometric_mean(data)
    assert np.allclose(result, [1.88, 3.97, 1.09, 4.20, 2.62], atol=1e-2)


def test_geometric_mean_mismatch():
    data1 = np.array([4.43, 1.94, 8.50, 3.71], dtype=np.float32)
    weight1 = 2.71828

    data2 = np.array([0.90, 7.40, 0.47, 2.29, 1.94], dtype=np.float32)
    weight2 = 3.14159
    data = [(data1, weight1), (data2, weight2)]

    with pytest.raises(ValueError):
        geometric_mean(data)


def test_geometric_mean_nan():
    data1 = np.array([4.43, 1.94, 2.93, 8.50, 3.71], dtype=np.float32)
    weight1 = 2.71828

    data2 = np.array([0.90, 7.40, np.nan, 2.29, 1.94], dtype=np.float32)
    weight2 = 3.14159
    data = [(data1, weight1), (data2, weight2)]

    result = geometric_mean(data)
    assert np.allclose(result, [1.88, 3.97, 2.93, 4.20, 2.62], atol=1e-2)


def test_geometric_mean_negative():
    data1 = np.array([4.43, 1.94, 2.93, 8.50, 3.71], dtype=np.float32)
    weight1 = 2.71828

    data2 = np.array([0.90, 7.40, -0.47, 2.29, 1.94], dtype=np.float32)
    weight2 = 3.14159
    data = [(data1, weight1), (data2, weight2)]

    result = geometric_mean(data)
    assert np.allclose(result, [1.88, 3.97, 0.0, 4.20, 2.62], atol=1e-2)


def test_geometric_mean_all_nan():
    data1 = np.array([np.nan, 0.25, 0.5], dtype=np.float32)
    data2 = np.array([np.nan, 0.81, np.nan], dtype=np.float32)

    result = geometric_mean([(data1, 1.0), (data2, 1.0)])

    assert np.isnan(result[0])
    assert result[1] == pytest.approx(0.45)
    assert result[2] == pytest.approx(0.5)


def test_arithmetic_mean_all_nan():
    data1 = np.array([np.nan, 0.25, 0.5], dtype=np.float32)
    data2 = np.array([np.nan, 0.81, np.nan], dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = arithmetic_mean([(data1, 1.0), (data2, 1.0)])

    assert np.isnan(result[0])
    assert result[1] == pytest.approx(0.53)
    assert result[2] == pytest.approx(0.5)


@pytest.mark.parametrize("aggregator", [arithmetic_mean, geometric_mean])
def test_all_nan_molecule_warns(aggregator, caplog):
    data1 = np.array([np.nan, 0.25, 0.5], dtype=np.float32)
    data2 = np.array([np.nan, 0.81, np.nan], dtype=np.float32)

    with caplog.at_level("WARNING", logger="reinvent.scoring.aggregators.means"):
        aggregator([(data1, 1.0), (data2, 1.0)])

    records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(records) == 1
    assert "NaN for 1 of 3 molecules" in records[0].message


@pytest.mark.parametrize("aggregator", [arithmetic_mean, geometric_mean])
def test_all_molecules_all_nan_raises(aggregator):
    data = [(np.array([np.nan, np.nan], dtype=np.float32), 1.0)]

    with pytest.raises(RuntimeError, match="NaN for all 2 molecules"):
        aggregator(data)
