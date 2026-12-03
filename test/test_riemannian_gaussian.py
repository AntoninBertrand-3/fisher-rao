import unittest

import numpy as np
from scipy.integrate import quad

from fisher_rao.riemannian_gaussian import mvn_from_log_coordinates, sample_riemannian_gaussian


class TestLogCoordinates(unittest.TestCase):
    def test_volume_factor_matches_jacobian(self):
        """log det(Sigma)^{-(p+2)/2} |dJac| - log_volume is the same constant at every point."""
        p, h = 3, 1e-6
        rows, cols = np.triu_indices(p)
        rng = np.random.default_rng(0)

        def mvn_coordinates(x):
            """
            Returns (mu, upper entries of Sigma), the coordinates of the Lebesgue reference.

            Parameters
            ----------
            x : ndarray
                Log coordinates (m, S).

            Returns
            -------
            ndarray
                Concatenation of mu and the upper-triangular entries of Sigma.
            """
            mu, Sigma, _ = mvn_from_log_coordinates(x, p)
            return np.concatenate([mu, Sigma[rows, cols]])

        differences = []
        for _ in range(5):
            x = rng.normal(size=p + rows.size)
            jacobian = np.column_stack([(mvn_coordinates(x + h * e) - mvn_coordinates(x - h * e)) / (2 * h)
                                        for e in np.eye(x.size)])
            _, Sigma, log_volume = mvn_from_log_coordinates(x, p)
            log_fisher_volume = (np.linalg.slogdet(jacobian)[1]
                                 - (p + 2) / 2 * np.linalg.slogdet(Sigma)[1])
            differences.append(log_fisher_volume - log_volume)
        np.testing.assert_allclose(differences, differences[0], atol=1e-6)

    def test_zero_coordinates_give_standard_normal(self):
        mu, Sigma, log_volume = mvn_from_log_coordinates(np.zeros(2 + 3), 2)
        np.testing.assert_allclose(mu, 0.0)
        np.testing.assert_allclose(Sigma, np.eye(2))
        self.assertEqual(log_volume, 0.0)


class TestSampler(unittest.TestCase):
    def test_univariate_radial_law(self):
        """For p = 1 the radius r = d_F(P, N(0,1)) has density ~ exp(-r^2/(2 tau^2)) sinh(r/sqrt(2))."""
        tau = 0.7
        chain = sample_riemannian_gaussian(1, tau, n_samples=4000, thin=10, burn_in=500, seed=1)
        density = lambda r: np.exp(-r**2 / (2 * tau**2)) * np.sinh(r / np.sqrt(2))
        normalization = quad(density, 0, 30 * tau)[0]
        for power in (1, 2):
            exact = quad(lambda r: r**power * density(r), 0, 30 * tau)[0] / normalization
            batch_means = (chain['dist_F']**power).reshape(20, -1).mean(axis=1)
            standard_error = batch_means.std(ddof=1) / np.sqrt(batch_means.size)
            self.assertLess(abs(batch_means.mean() - exact), 4 * standard_error)

    def test_stored_distances_and_shapes(self):
        chain = sample_riemannian_gaussian(2, 0.5, n_samples=5, thin=3, burn_in=10, seed=2)
        self.assertEqual(chain['mus'].shape, (5, 2))
        self.assertEqual(chain['Sigmas'].shape, (5, 2, 2))
        self.assertTrue(np.all(np.linalg.eigvalsh(chain['Sigmas']) > 0))


if __name__ == '__main__':
    unittest.main()
