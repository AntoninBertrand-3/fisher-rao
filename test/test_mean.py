import unittest
import numpy as np
from scipy.linalg import sqrtm
from fisher_rao.distance import dist2_L2, dist2_d0, dist2_dF, dist2_delta_c, dist2_delta_perp
from fisher_rao.mean import (arithmetic_mean, geometric_mean, geometric_mean_mvn, frechet_mean,
                      triangle_frechet_mean, riemannian_frechet_mean, _triangle_objective, _pack,
                      _unpack, _center_terms, _relative, _d0_terms)
from fisher_rao.mvn import fisher_norm2, log_map_mvn
from fisher_rao.simulated_data import random_SPD, random_MVNs


class TestMeans(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.mu = np.array([1., -0.5, 2.])
        self.C = random_SPD(3, 10.0)
        self.means, self.covs = random_MVNs(self.mu, self.C, 10, radius=0.5)
        A3 = np.array([[3., 1., 0.],
                       [1., 2., 1.],
                       [0., 1., 2.]])
        B3 = np.array([[2., 0., 1.],
                       [0., 2., 0.5],
                       [1., 0.5, 3.]])
        self.A3, self.B3 = A3, B3

    # ---------- Moyenne arithmétique ----------
    def test_arithmetic_mean(self):
        m, S = arithmetic_mean(self.means, self.covs)
        self.assertTrue(np.allclose(m, self.means.mean(axis=0)))
        self.assertTrue(np.allclose(S, self.covs.mean(axis=0)))

    # ---------- Moyenne géométrique SPD ----------
    def test_geometric_two_matrix_closed_form(self):
        G_impl = geometric_mean(np.stack([self.A3, self.B3]), max_iter=300, tol=1e-12)
        A_half = sqrtm(self.A3)
        A_mhalf = np.linalg.inv(A_half)
        G_closed = A_half @ sqrtm(A_mhalf @ self.B3 @ A_mhalf) @ A_half
        self.assertTrue(np.allclose(G_impl, G_closed, atol=1e-8))

    def test_geometric_commuting_case(self):
        # Matrices diagonales : moyenne géométrique coefficient par coefficient.
        diagonals = np.array([[1., 2., 4.], [3., 5., 2.], [7., 1., 9.]])
        G = geometric_mean(np.array([np.diag(d) for d in diagonals]), max_iter=200, tol=1e-12)
        self.assertTrue(np.allclose(G, np.diag(np.exp(np.log(diagonals).mean(axis=0))), atol=1e-10))

    # ---------- Moyenne de Fréchet ----------
    def test_frechet_L2_is_arithmetic(self):
        # Pour la distance euclidienne, la moyenne de Fréchet est la moyenne arithmétique.
        m, S = frechet_mean(self.means, self.covs, dist2_L2)
        am, aS = arithmetic_mean(self.means, self.covs)
        self.assertTrue(np.allclose(m, am, atol=1e-6))
        self.assertTrue(np.allclose(S, aS, atol=1e-6))

    def test_frechet_single_mvn(self):
        m, S = frechet_mean(self.means[:1], self.covs[:1], dist2_d0)
        self.assertTrue(np.allclose(m, self.means[0], atol=1e-5))
        self.assertTrue(np.allclose(S, self.covs[0], atol=1e-5))

    def test_frechet_d0_equal_means(self):
        # Moyennes égales : d_0^2 = dist2_Fisher / 2, donc la covariance est la moyenne géométrique SPD.
        same = np.repeat(self.mu[None], len(self.covs), axis=0)
        m, S = frechet_mean(same, self.covs, dist2_d0)
        G = geometric_mean(self.covs, max_iter=200, tol=1e-12)
        self.assertTrue(np.allclose(m, self.mu, atol=1e-5))
        self.assertTrue(np.allclose(S, G, atol=1e-5))

    def test_frechet_dF_equal_means(self):
        # Même propriété pour d_F, sur un petit exemple (le calcul est plus coûteux).
        same = np.zeros((3, 2))
        covs = np.stack([self.A3[:2, :2], self.B3[:2, :2], np.diag([0.5, 4.])])
        m, S = frechet_mean(same, covs, dist2_dF)
        G = geometric_mean(covs, max_iter=200, tol=1e-12)
        self.assertTrue(np.allclose(m, 0, atol=1e-5))
        self.assertTrue(np.allclose(S, G, atol=1e-5))

    def test_frechet_outputs_spd(self):
        for dist2 in (dist2_d0, dist2_dF):
            m, S = frechet_mean(self.means[:4, :2], self.covs[:4, :2, :2], dist2)
            self.assertTrue(np.allclose(S, S.T, atol=1e-12))
            self.assertTrue((np.linalg.eigvalsh(S) > 0).all())

    # ---------- Moyenne géométrique de Fisher-Rao (MVN) ----------
    def test_geometric_mvn_karcher_equation(self):
        # Au résultat, la moyenne des logarithmes est nulle (équation de Karcher).
        m, S = geometric_mean_mvn(self.means, self.covs, tol=1e-9)
        logs = [log_map_mvn(m, S, mu, C) for mu, C in zip(self.means, self.covs)]
        v = np.mean([log[0] for log in logs], axis=0)
        T = np.mean([log[1] for log in logs], axis=0)
        self.assertLess(np.sqrt(fisher_norm2(S, v, T)), 1e-8)
        self.assertTrue((np.linalg.eigvalsh(S) > 0).all())

    def test_geometric_mvn_equal_means(self):
        # Moyennes égales : moyenne fixe et covariance égale à la moyenne géométrique SPD.
        same = np.repeat(self.mu[None], len(self.covs), axis=0)
        m, S = geometric_mean_mvn(same, self.covs, tol=1e-10)
        np.testing.assert_allclose(m, self.mu, atol=1e-9)
        np.testing.assert_allclose(S, geometric_mean(self.covs, max_iter=200, tol=1e-13), atol=1e-8)

    def test_geometric_mvn_univariate_pair(self):
        # n = 1 : la moyenne de N(-a, s^2) et N(a, s^2) est N(0, s^2 + a^2 / 2).
        a, s2 = 2., 1.5
        m, S = geometric_mean_mvn(np.array([[-a], [a]]), np.array([[[s2]], [[s2]]]), tol=1e-12)
        np.testing.assert_allclose(m, [0.], atol=1e-10)
        np.testing.assert_allclose(S, [[s2 + a**2 / 2]], rtol=1e-10)

    def test_geometric_mvn_single_and_iterates(self):
        m, S, im, iS = geometric_mean_mvn(self.means[:1], self.covs[:1], return_iterates=True)
        np.testing.assert_allclose(m, self.means[0], atol=1e-12)
        np.testing.assert_allclose(S, self.covs[0], atol=1e-12)
        self.assertEqual(im.shape, (1, 3))
        self.assertEqual(iS.shape, (1, 3, 3))

    def test_geometric_mvn_affine_equivariance(self):
        A = np.array([[1.2, .3, 0.], [-.2, .8, .5], [.1, 0., 1.5]])
        b = np.array([1., -2., .5])
        m, S = geometric_mean_mvn(self.means[:5], self.covs[:5], tol=1e-10)
        m_t, S_t = geometric_mean_mvn(self.means[:5] @ A.T + b, A @ self.covs[:5] @ A.T, tol=1e-10)
        np.testing.assert_allclose(m_t, A @ m + b, atol=1e-8)
        np.testing.assert_allclose(S_t, A @ S @ A.T, atol=1e-8)

    def test_geometric_mvn_backtracking_same_mean(self):
        # On well-spread data both variants converge to the same Karcher mean.
        m, S = geometric_mean_mvn(self.means, self.covs, tol=1e-10)
        m_b, S_b = geometric_mean_mvn(self.means, self.covs, tol=1e-10, backtracking=True)
        np.testing.assert_allclose(m_b, m, atol=1e-9)
        np.testing.assert_allclose(S_b, S, atol=1e-9)

    def test_geometric_mvn_backtracking_far_univariate_pair(self):
        # n = 1, far pair: the mean of N(-a, s^2) and N(a, s^2) is N(0, s^2 + a^2 / 2).
        a, s2 = 30., 0.01
        m, S, im, iS = geometric_mean_mvn(np.array([[-a], [a]]), np.array([[[s2]], [[s2]]]), tol=1e-10,
                                          max_iter=500, backtracking=True, return_iterates=True)
        np.testing.assert_allclose(m, [0.], atol=1e-8)
        np.testing.assert_allclose(S, [[s2 + a**2 / 2]], rtol=1e-8)

    def test_geometric_mvn_matches_frechet_dF(self):
        # Même minimiseur que frechet_mean avec dist2_dF (gradient par différences finies).
        means, covs = self.means[:4, :2], self.covs[:4, :2, :2]
        m, S = geometric_mean_mvn(means, covs, tol=1e-10)
        m_f, S_f = frechet_mean(means, covs, dist2_dF)
        np.testing.assert_allclose(m, m_f, atol=1e-5)
        np.testing.assert_allclose(S, S_f, atol=1e-5)


class TestTriangleFrechetMean(unittest.TestCase):
    DIVERGENCES = {'c': dist2_delta_c, 'perp': dist2_delta_perp}

    def setUp(self):
        rng = np.random.default_rng(3)
        n, N = 4, 12
        self.means = rng.normal(size=(N, n))
        X = rng.normal(size=(N, n, n))
        self.covs = X @ X.transpose(0, 2, 1) / n + 0.3 * np.eye(n)
        lam, U = np.linalg.eigh(self.covs)
        self.whiteners = (U * lam[:, None, :]**-0.5) @ U.transpose(0, 2, 1)
        self.logdets = np.sum(np.log(lam), axis=1)
        G = rng.normal(size=(n, n))
        self.params = _pack(rng.normal(size=n), G @ G.T / n + np.eye(n))

    def objective(self, params, kind):
        return _triangle_objective(params, self.means, self.whiteners, self.logdets, kind)

    def test_objective_matches_pairwise_divergences(self):
        # Batched objective = (1/2N) sum_i delta^2(C, P_i) with the scalar formulas of fisher_rao.distance.
        m, S = _unpack(self.params, 4)
        for kind, dist2 in self.DIVERGENCES.items():
            expected = np.mean([dist2(m, S, mu, C) for mu, C in zip(self.means, self.covs)]) / 2
            self.assertAlmostEqual(self.objective(self.params, kind)[0] / expected, 1.0, places=12)

    def test_gradient_matches_finite_differences(self):
        eps = 1e-6
        for kind in self.DIVERGENCES:
            grad = self.objective(self.params, kind)[1]
            numerical = np.array([(self.objective(self.params + eps * e, kind)[0]
                                   - self.objective(self.params - eps * e, kind)[0]) / (2 * eps)
                                  for e in np.eye(self.params.size)])
            np.testing.assert_allclose(grad, numerical, rtol=1e-6, atol=1e-8)

    def test_single_observation_is_its_own_center(self):
        for kind in self.DIVERGENCES:
            m, S, _ = triangle_frechet_mean(self.means[:1], self.covs[:1], kind)
            np.testing.assert_allclose(m, self.means[0], atol=1e-7)
            np.testing.assert_allclose(S, self.covs[0], atol=1e-7)

    def test_equal_means_give_spd_geometric_mean(self):
        # Both divergences reduce to d_SPD^2 / 2 when the means are equal.
        same = np.repeat(self.means[:1], len(self.covs), axis=0)
        G = geometric_mean(self.covs, max_iter=500, tol=1e-13)
        for kind in self.DIVERGENCES:
            m, S, info = triangle_frechet_mean(same, self.covs, kind)
            np.testing.assert_allclose(m, self.means[0], atol=1e-7)
            np.testing.assert_allclose(S, G, atol=1e-7)
            self.assertLess(info['grad_norm'], 1e-7)

    def test_univariate_delta_c_matches_fisher_rao_mean(self):
        # For n = 1, delta_c = d_F, so the center is the Fisher-Rao (Karcher) mean.
        rng = np.random.default_rng(4)
        means = rng.normal(size=(6, 1))
        covs = np.exp(rng.normal(size=(6, 1, 1)))
        m, S, _ = triangle_frechet_mean(means, covs, 'c', tol=1e-10)
        m_F, S_F = geometric_mean_mvn(means, covs, tol=1e-12)
        np.testing.assert_allclose(m, m_F, atol=1e-7)
        np.testing.assert_allclose(S, S_F, atol=1e-7)

    def test_affine_equivariance(self):
        A = np.array([[1.2, .3, 0., .1], [-.2, .8, .5, 0.], [.1, 0., 1.5, -.3], [0., .4, 0., .9]])
        b = np.array([1., -2., .5, 3.])
        for kind in self.DIVERGENCES:
            m, S, _ = triangle_frechet_mean(self.means, self.covs, kind)
            m_t, S_t, _ = triangle_frechet_mean(self.means @ A.T + b, A @ self.covs @ A.T, kind)
            np.testing.assert_allclose(m_t, A @ m + b, atol=1e-6)
            np.testing.assert_allclose(S_t, A @ S @ A.T, atol=1e-6)

    def test_stationarity_and_spd(self):
        for kind in self.DIVERGENCES:
            _, S, info = triangle_frechet_mean(self.means, self.covs, kind)
            self.assertLess(info['grad_norm'], 1e-7)
            self.assertTrue((np.linalg.eigvalsh(S) > 0).all())


class TestRiemannianFrechetMean(unittest.TestCase):
    DIVERGENCES = {'d0': dist2_d0, 'c': dist2_delta_c, 'perp': dist2_delta_perp}

    def setUp(self):
        rng = np.random.default_rng(5)
        n, N = 4, 12
        self.means = rng.normal(size=(N, n))
        X = rng.normal(size=(N, n, n))
        self.covs = X @ X.transpose(0, 2, 1) / n + 0.3 * np.eye(n)
        # Edge cases: an observation equal to the center (u = 0, C = I) and one with u = 0 and
        # C = 2 I (multiple spectrum), the center being N(m, S) below.
        G = rng.normal(size=(n, n))
        self.m, self.S = rng.normal(size=n), G @ G.T / n + np.eye(n)
        self.means[0], self.covs[0] = self.m, self.S
        self.means[1], self.covs[1] = self.m, 2 * self.S
        lam, U = np.linalg.eigh(self.covs)
        self.data = dict(means=self.means, covariances=self.covs,
                         whiteners=(U * lam[:, None, :]**-0.5) @ U.transpose(0, 2, 1),
                         logdets=np.sum(np.log(lam), axis=1))

    def objective(self, kind, m, S):
        return np.mean([self.DIVERGENCES[kind](m, S, mu, C) for mu, C in zip(self.means, self.covs)]) / 2

    def test_objective_matches_pairwise_divergences(self):
        for kind in self.DIVERGENCES:
            value = _center_terms(kind, self.m, self.S, self.data)[0]
            self.assertAlmostEqual(value / self.objective(kind, self.m, self.S), 1.0, places=11)

    def test_relative_coordinates(self):
        L = np.linalg.cholesky(self.S)
        u, C = _relative(self.m, L, self.means, self.covs)
        iL = np.linalg.inv(L)
        np.testing.assert_allclose(u, (self.means - self.m) @ iL.T, atol=1e-12)
        np.testing.assert_allclose(C, iL @ self.covs @ iL.T, atol=1e-12)

    def test_riemannian_gradient_matches_directional_derivatives(self):
        # dF along the center variation (L x, L X L^T) equals g^T x + Tr(H X) / 2.
        rng = np.random.default_rng(6)
        eps = 1e-5
        for kind in self.DIVERGENCES:
            _, g, H, L = _center_terms(kind, self.m, self.S, self.data)
            for _ in range(5):
                x, Y = rng.normal(size=4), rng.normal(size=(4, 4))
                X = Y + Y.T
                plus = self.objective(kind, self.m + eps * L @ x, L @ (np.eye(4) + eps * X) @ L.T)
                minus = self.objective(kind, self.m - eps * L @ x, L @ (np.eye(4) - eps * X) @ L.T)
                self.assertAlmostEqual((plus - minus) / (2 * eps), g @ x + 0.5 * np.sum(H * X), places=6)

    def test_d0_gradient_vanishes_at_identical_data(self):
        # All observations equal to the center: u = 0, C = I, T = 0 (fully multiple spectrum).
        u, C = np.zeros((3, 4)), np.repeat(np.eye(4)[None], 3, axis=0)
        value, g, H = _d0_terms(u, C)
        self.assertEqual(value, 0.0)
        np.testing.assert_allclose(g, 0, atol=1e-15)
        np.testing.assert_allclose(H, 0, atol=1e-15)

    def test_single_observation_is_its_own_center(self):
        for kind in self.DIVERGENCES:
            m, S, info = riemannian_frechet_mean(self.means[2:3], self.covs[2:3], kind)
            self.assertTrue(info['converged'])
            np.testing.assert_allclose(m, self.means[2], atol=1e-10)
            np.testing.assert_allclose(S, self.covs[2], atol=1e-10)

    def test_triangle_centers_match_bfgs(self):
        for kind in ('c', 'perp'):
            m, S, info = riemannian_frechet_mean(self.means, self.covs, kind, max_iter=2000, tol=1e-9)
            m_ref, S_ref, _ = triangle_frechet_mean(self.means, self.covs, kind, tol=1e-10)
            self.assertTrue(info['converged'])
            np.testing.assert_allclose(m, m_ref, atol=1e-6)
            np.testing.assert_allclose(S, S_ref, atol=1e-6)

    def test_d0_center_matches_finite_difference_frechet_mean(self):
        # tol = 1e-8: the Armijo test on F = O(1) cannot resolve gradient norms below ~sqrt(eps).
        m, S, info = riemannian_frechet_mean(self.means, self.covs, 'd0', max_iter=2000, tol=1e-8)
        m_ref, S_ref = frechet_mean(self.means, self.covs, dist2_d0, init=(m, S))
        self.assertTrue(info['converged'])
        self.assertLessEqual(info['objective'], self.objective('d0', m_ref, S_ref) + 1e-12)
        np.testing.assert_allclose(m, m_ref, atol=1e-5)
        np.testing.assert_allclose(S, S_ref, atol=1e-5)

    def test_equal_means_give_spd_geometric_mean(self):
        # d_0 = d_F = d_SPD / sqrt(2) when the means are equal (all three divergences).
        same = np.repeat(self.means[2:3], len(self.covs), axis=0)
        G = geometric_mean(self.covs, max_iter=500, tol=1e-13)
        for kind in self.DIVERGENCES:
            m, S, _ = riemannian_frechet_mean(same, self.covs, kind, max_iter=2000, tol=1e-10)
            np.testing.assert_allclose(m, self.means[2], atol=1e-8)
            np.testing.assert_allclose(S, G, atol=1e-7)

    def test_affine_equivariance(self):
        A = np.array([[1.2, .3, 0., .1], [-.2, .8, .5, 0.], [.1, 0., 1.5, -.3], [0., .4, 0., .9]])
        b = np.array([1., -2., .5, 3.])
        for kind in self.DIVERGENCES:
            m, S, _ = riemannian_frechet_mean(self.means, self.covs, kind, max_iter=10)
            m_t, S_t, _ = riemannian_frechet_mean(self.means @ A.T + b, A @ self.covs @ A.T, kind, max_iter=10)
            np.testing.assert_allclose(m_t, A @ m + b, atol=1e-8)
            np.testing.assert_allclose(S_t, A @ S @ A.T, atol=1e-8)

    def test_max_iter_and_monotone_objective(self):
        log = []
        for kind in self.DIVERGENCES:
            _, S, info = riemannian_frechet_mean(self.means, self.covs, kind, max_iter=3,
                                                 tol=1e-14, callback=lambda *a: log.append(a))
            self.assertFalse(info['converged'])
            self.assertEqual(info['n_iter'], 3)
            self.assertTrue(np.all(np.diff(info['objectives']) < 0))
            self.assertTrue((np.linalg.eigvalsh(S) > 0).all())
        self.assertEqual(len(log), 3 * 4)


if __name__ == "__main__":
    unittest.main()
