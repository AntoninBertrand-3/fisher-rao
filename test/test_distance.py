import unittest
import numpy as np
from fisher_rao.distance import (dist2_L2, dist2_Fisher, dist2_d0, dist2_dF, dist2_dF_iterates, dist2_delta_c, dist2_delta_perp,
                          dist2_dF_with_minimizer, _reduced_problem, _skew_objective)


class TestDistances(unittest.TestCase):
    def setUp(self):
        self.mu0 = np.array([1., -2.])
        self.mu1 = np.array([.5, 3.])
        self.A = np.array([[2., 0.5],
                           [0.5, 1.5]])
        self.B = np.array([[1.5, 0.2],
                           [0.2, 2.0]])
        self.I = np.eye(2)
        rng = np.random.default_rng(0)
        self.random_pairs = []
        for d in [1, 3, 5, 10]:
            X, Z = rng.normal(size=(2, d, d))
            self.random_pairs.append((rng.normal(size=d), X @ X.T + 0.1 * np.eye(d),
                                      rng.normal(size=d), Z @ Z.T + 0.1 * np.eye(d)))

    # ---------- 1. Distance nulle entre MVN ou matrices identiques ----------
    def test_zero_distance_same_point(self):
        self.assertAlmostEqual(dist2_L2(self.mu0, self.A, self.mu0, self.A), 0.0, places=12)
        self.assertAlmostEqual(dist2_Fisher(self.A, self.A), 0.0, places=12)
        self.assertAlmostEqual(dist2_d0(self.mu0, self.A, self.mu0, self.A), 0.0, places=12)

    # ---------- 2. Symétrie ----------
    def test_symmetry(self):
        for mu0, C0, mu1, C1 in self.random_pairs:
            self.assertAlmostEqual(dist2_L2(mu0, C0, mu1, C1), dist2_L2(mu1, C1, mu0, C0), places=10)
            self.assertAlmostEqual(dist2_Fisher(C0, C1), dist2_Fisher(C1, C0), places=8)
            self.assertAlmostEqual(dist2_d0(mu0, C0, mu1, C1), dist2_d0(mu1, C1, mu0, C0), places=8)

    # ---------- 3. Positivité ----------
    def test_positive(self):
        self.assertGreater(dist2_L2(self.mu0, self.A, self.mu1, self.B), 0.0)
        self.assertGreater(dist2_Fisher(self.A, self.B), 0.0)
        self.assertGreater(dist2_d0(self.mu0, self.A, self.mu1, self.B), 0.0)

    # ---------- 4. Cas connus ----------
    def test_known_identity_case(self):
        mu = np.zeros(2)
        self.assertAlmostEqual(dist2_L2(mu, self.I, mu, 2 * self.I), 2.0, places=12)
        self.assertAlmostEqual(dist2_Fisher(self.I, 2 * self.I), 2 * np.log(2)**2, places=10)

    def test_d0_equal_means(self):
        # Moyennes égales : d_0^2 = dist2_Fisher / 2 (facteur 1/2 de la métrique de Fisher).
        self.assertAlmostEqual(dist2_d0(self.mu0, self.A, self.mu0, self.B),
                               dist2_Fisher(self.A, self.B) / 2, places=10)

    def test_d0_univariate(self):
        # Distance hyperbolique exacte pour n = 1.
        for m0, v0, m1, v1 in [(1., 4., 3., 9.), (0., 1., 2., 1.), (0., 1., 0., 4.)]:
            expected = 2 * np.arccosh(((m1 - m0)**2 + 2 * (v0 + v1)) / (4 * np.sqrt(v0 * v1)))**2
            self.assertAlmostEqual(dist2_d0(np.array([m0]), np.array([[v0]]),
                                            np.array([m1]), np.array([[v1]])), expected, places=10)

    def test_d0_equal_isotropic_covariances(self):
        # Covariances isotropes égales : réduction à un seul facteur hyperbolique.
        mu = np.array([1., 2., -1.])
        expected = 2 * np.arccosh(1 + (mu @ mu) / 8)**2
        self.assertAlmostEqual(dist2_d0(np.zeros(3), 2 * np.eye(3), mu, 2 * np.eye(3)), expected, places=10)

    # ---------- 5. Invariance affine de d_0 ----------
    def test_d0_affine_invariance(self):
        for mu0, C0, mu1, C1 in self.random_pairs:
            d = mu0.size
            T = np.eye(d) + 0.3 * np.triu(np.ones((d, d)), 1)
            b = np.arange(d, dtype=float)
            self.assertAlmostEqual(dist2_d0(T @ mu0 + b, T @ C0 @ T.T, T @ mu1 + b, T @ C1 @ T.T),
                                   dist2_d0(mu0, C0, mu1, C1), places=8)

    # ---------- 6. d_F par optimisation ----------
    def test_dF_below_d0(self):
        for mu0, C0, mu1, C1 in self.random_pairs:
            self.assertLessEqual(dist2_dF(mu0, C0, mu1, C1), dist2_d0(mu0, C0, mu1, C1) + 1e-12)

    def test_dF_exact_cases(self):
        # n = 1 et moyennes égales : d_0 est exact.
        args = (np.array([1.]), np.array([[4.]]), np.array([3.]), np.array([[9.]]))
        self.assertAlmostEqual(dist2_dF(*args), dist2_d0(*args), places=12)
        self.assertAlmostEqual(dist2_dF(self.mu0, self.A, self.mu0, self.B),
                               dist2_Fisher(self.A, self.B) / 2, places=10)

    def test_dF_improves_on_d0(self):
        # Exemple où la correction antisymétrique diminue strictement la distance.
        args = (np.array([.2, -.3]), np.eye(2), np.array([2., 3.]), np.diag([.2, 5.]))
        self.assertLess(dist2_dF(*args), dist2_d0(*args) - 1e-5)

    def test_dF_symmetry_and_affine_invariance(self):
        for mu0, C0, mu1, C1 in self.random_pairs:
            d = mu0.size
            T = np.eye(d) + 0.3 * np.triu(np.ones((d, d)), 1)
            b = np.arange(d, dtype=float)
            reference = dist2_dF(mu0, C0, mu1, C1)
            self.assertAlmostEqual(dist2_dF(mu1, C1, mu0, C0), reference, places=8)
            self.assertAlmostEqual(dist2_dF(T @ mu0 + b, T @ C0 @ T.T, T @ mu1 + b, T @ C1 @ T.T),
                                   reference, places=8)

    def test_dF_iterates(self):
        # Les itérés partent de K = 0 (J = d_0^2) et finissent en d_F^2, J décroissant.
        for mu0, C0, mu1, C1 in self.random_pairs:
            dist2, Ks, J, grad_norms = dist2_dF_iterates(mu0, C0, mu1, C1)
            d = mu0.size
            self.assertEqual(Ks.shape, (J.size, d, d))
            self.assertEqual(grad_norms.shape, J.shape)
            np.testing.assert_array_equal(Ks[0], np.zeros((d, d)))
            np.testing.assert_allclose(Ks, -Ks.swapaxes(-1, -2), atol=0)
            self.assertAlmostEqual(J[0], dist2_d0(mu0, C0, mu1, C1), places=10)
            self.assertEqual(dist2, J[-1])
            self.assertAlmostEqual(dist2, dist2_dF(mu0, C0, mu1, C1), places=12)
            self.assertTrue(np.all(np.diff(J) <= 1e-12))

    def test_dF_iterates_K_init(self):
        # Départ en K_init : premier itéré K_init, même minimum que depuis K = 0.
        rng = np.random.default_rng(1)
        for mu0, C0, mu1, C1 in self.random_pairs:
            d = mu0.size
            X = rng.standard_normal((d, d))
            K_init = 0.5 * (X - X.T)
            dist2, Ks, J, _ = dist2_dF_iterates(mu0, C0, mu1, C1, K_init=K_init)
            np.testing.assert_allclose(Ks[0], K_init, atol=1e-15)
            self.assertAlmostEqual(dist2, dist2_dF(mu0, C0, mu1, C1), places=10)
            self.assertTrue(np.all(np.diff(J) <= 1e-12))

    def test_dF_with_minimizer(self):
        # Même valeur que dist2_dF, K* antisymétrique, et redémarrage en K* stable.
        for mu0, C0, mu1, C1 in self.random_pairs:
            dist2, K = dist2_dF_with_minimizer(mu0, C0, mu1, C1)
            d = mu0.size
            self.assertEqual(K.shape, (d, d))
            np.testing.assert_array_equal(K, -K.T)
            self.assertEqual(dist2, dist2_dF(mu0, C0, mu1, C1))
            dist2_warm, K_warm = dist2_dF_with_minimizer(mu0, C0, mu1, C1, K_init=K)
            self.assertAlmostEqual(dist2_warm, dist2, places=10)
            np.testing.assert_allclose(K_warm, K, atol=1e-6)

    # ---------- 7. Objectif J(K) et son gradient ----------
    def test_skew_gradient_finite_differences(self):
        # Gradient analytique comparé aux différences finies centrées, en K = 0 et K aléatoire.
        rng = np.random.default_rng(1)
        h = 1e-6
        for mu0, C0, mu1, C1 in self.random_pairs[1:]:
            W, Y = _reduced_problem(mu0, C0, mu1, C1)
            n_params = mu0.size * (mu0.size - 1) // 2
            for params in (np.zeros(n_params), rng.normal(size=n_params)):
                steps = h * np.eye(n_params)
                numerical = np.array([(_skew_objective(params + e, W, Y)[0]
                                       - _skew_objective(params - e, W, Y)[0]) / (2 * h) for e in steps])
                np.testing.assert_allclose(_skew_objective(params, W, Y)[1], numerical,
                                           rtol=1e-6, atol=1e-6)

    def test_skew_zero_critical_when_mean_is_eigenvector(self):
        # Si mu est vecteur propre de Sigma, Sigma commute avec Y(0) et grad J(0) = 0.
        Q = np.linalg.qr(np.random.default_rng(2).normal(size=(4, 4)))[0]
        Sigma = Q @ np.diag([5., 2., 1., .1]) @ Q.T
        for mu in (np.zeros(4), 3 * Q[:, 1]):
            W, Y = _reduced_problem(np.zeros(4), np.eye(4), mu, Sigma)
            np.testing.assert_allclose(_skew_objective(np.zeros(6), W, Y)[1], 0, atol=1e-12)

    def test_skew_objective_matches_kobayashi_lift(self):
        # J(S/2) = ||log G(S)||_F^2 / 4, G(S) = M_{mu,S} D_Sigma M_{mu,S}^T le relevé de Kobayashi.
        rng = np.random.default_rng(3)
        for _, _, mu, Sigma in self.random_pairs[1:]:
            n = mu.size
            S_upper = np.triu(rng.normal(size=(n, n)), 1)
            S = S_upper - S_upper.T
            I, Z, z, m = np.eye(n), np.zeros((n, n)), np.zeros((n, 1)), mu[:, None]
            M = np.block([[I, z, Z], [m.T, np.ones((1, 1)), z.T], [S - 0.5 * m @ m.T, -m, I]])
            D = np.block([[np.linalg.inv(Sigma), z, Z], [z.T, np.ones((1, 1)), z.T], [Z, z, Sigma]])
            lifted = 0.25 * np.sum(np.log(np.linalg.eigvalsh(M @ D @ M.T))**2)
            W, Y = _reduced_problem(np.zeros(n), I, mu, Sigma)
            rows, cols = np.triu_indices(n, 1)
            self.assertAlmostEqual(_skew_objective(S[rows, cols] / 2, W, Y)[0] / lifted, 1.0, places=10)


class TestTriangleDivergences(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.cases = []
        for n in [2, 3, 5]:
            X, Z = rng.normal(size=(2, n, n))
            self.cases.append((rng.normal(size=n), X @ X.T + 0.2 * np.eye(n),
                               rng.normal(size=n), Z @ Z.T + 0.2 * np.eye(n)))

    def test_univariate_delta_c_is_fisher_rao(self):
        """For n = 1, delta_c^2 = 2 arccosh^2(1 + ((mu0-mu1)^2/2 + (s0-s1)^2) / (2 s0 s1))."""
        for mu0, s0, mu1, s1 in [(0.3, 0.5, -1.2, 2.0), (1.0, 3.0, 1.0, 0.2), (-2.0, 1.0, 4.0, 1.0)]:
            exact = 2 * np.arccosh(1 + ((mu0 - mu1)**2 / 2 + (s0 - s1)**2) / (2 * s0 * s1))**2
            value = dist2_delta_c(np.array([mu0]), np.array([[s0**2]]), np.array([mu1]), np.array([[s1**2]]))
            self.assertAlmostEqual(value, exact, places=10)

    def test_equal_means_give_fisher_rao(self):
        for _, C0, mu1, C1 in self.cases:
            exact = dist2_Fisher(C0, C1) / 2
            self.assertAlmostEqual(dist2_delta_c(mu1, C0, mu1, C1), exact, places=10)
            self.assertAlmostEqual(dist2_delta_perp(mu1, C0, mu1, C1), exact, places=10)

    def test_equal_covariances_delta_c_is_fisher_rao(self):
        for mu0, C0, mu1, _ in self.cases:
            self.assertAlmostEqual(dist2_delta_c(mu0, C0, mu1, C0) / dist2_dF(mu0, C0, mu1, C0), 1.0, places=8)

    def test_affine_invariance(self):
        rng = np.random.default_rng(2)
        for mu0, C0, mu1, C1 in self.cases:
            n = mu0.size
            A, b = rng.normal(size=(n, n)) + 2 * np.eye(n), rng.normal(size=n)
            for divergence in (dist2_delta_c, dist2_delta_perp):
                moved = divergence(A @ mu0 + b, A @ C0 @ A.T, A @ mu1 + b, A @ C1 @ A.T)
                self.assertAlmostEqual(moved / divergence(mu0, C0, mu1, C1), 1.0, places=8)

    def test_zero_on_identical_inputs(self):
        mu0, C0, _, _ = self.cases[1]
        self.assertAlmostEqual(dist2_delta_c(mu0, C0, mu0, C0), 0.0, places=12)
        self.assertAlmostEqual(dist2_delta_perp(mu0, C0, mu0, C0), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
