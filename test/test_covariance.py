"""Validate covariance conventions of the descriptor estimator."""

import unittest

import numpy as np

from fisher_rao.covariance import estimate_descriptors


class TestEstimateDescriptors(unittest.TestCase):
    def test_sample_estimates_match_numpy(self) -> None:
        """Check vectorized covariance estimates (ddof 1 and 0) against independent np.cov."""
        cases = [(3, 10), (10, 15), (10, 30), (10, 60)]
        for dimension, batch_size in cases:
            for ddof in (1, 0):
                with self.subTest(dimension=dimension, batch_size=batch_size, ddof=ddof):
                    batches = np.random.default_rng(73).normal(size=(5, batch_size, dimension))
                    means, covariances = estimate_descriptors(batches, ddof=ddof)
                    for index, batch in enumerate(batches):
                        np.testing.assert_allclose(means[index], np.mean(batch, axis=0), atol=1e-14)
                        np.testing.assert_allclose(covariances[index], np.cov(batch, rowvar=False, ddof=ddof),
                                                   atol=1e-14)
                    with self.assertRaises(ValueError):
                        estimate_descriptors(np.zeros((2, 10, 3)), ddof=ddof)
                    with self.assertRaises(ValueError):
                        estimate_descriptors(np.ones((2, 3, 3)), ddof=ddof)

    def test_default_is_unbiased_and_ddof_rescales(self) -> None:
        """Check the default denominator m-1 and the exact ratio (m-1)/m between ddof=0 and 1."""
        batches = np.random.default_rng(5).normal(size=(4, 20, 3))
        _, unbiased = estimate_descriptors(batches)
        np.testing.assert_array_equal(unbiased, estimate_descriptors(batches, ddof=1)[1])
        np.testing.assert_allclose(estimate_descriptors(batches, ddof=0)[1], unbiased * 19 / 20, rtol=1e-14)

    def test_rejects_other_ddof(self) -> None:
        """Check that ddof values other than 0 and 1 are refused."""
        batches = np.random.default_rng(5).normal(size=(2, 10, 3))
        for ddof in (-1, 2, 0.5, True):
            with self.subTest(ddof=ddof), self.assertRaises(ValueError):
                estimate_descriptors(batches, ddof=ddof)


if __name__ == "__main__":
    unittest.main()
