import numpy as np

from clickrl.stats import bootstrap_means, interval


def test_interval_surrounds_the_mean():
    values = np.random.default_rng(0).normal(1.0, 1.0, 400)
    low, high = interval(bootstrap_means(values))
    assert low < values.mean() < high
    assert 0.15 < high - low < 0.25  # theory: 2 * 1.96 / sqrt(400) = 0.196


def test_grouping_widens_the_interval_when_groups_agree():
    values = np.repeat([0.0, 1.0] * 10, 10)
    groups = np.repeat(np.arange(20), 10)
    low, high = interval(bootstrap_means(values))
    grouped_low, grouped_high = interval(bootstrap_means(values, groups))
    assert grouped_high - grouped_low > 2 * (high - low)
