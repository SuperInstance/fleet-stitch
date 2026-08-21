"""Tests for fleet-stitch constraint manifold projection."""
import numpy as np
import pytest
from fleet_stitch import ManifoldProjector, StitchRegistry


class TestManifoldProjector:
    def test_weight_dimensions(self):
        """Projector creates correct weight dimensions."""
        p = ManifoldProjector(input_dim=128)
        assert p.W.shape == (128, 2)
        assert p.b.shape == (2,)

    def test_fit_and_project_integers(self):
        """Fit + project produces integer Eisenstein coordinates."""
        np.random.seed(42)
        p = ManifoldProjector(input_dim=16)
        acts = np.random.randn(50, 16)
        states = np.random.randint(-10, 10, size=(50, 2)).astype(float)
        p.fit(acts, states)
        assert p.fitted
        result = p.project(acts)
        assert result.dtype == int
        assert result.shape == (50, 2)

    def test_fit_recovers_true_linear_map(self):
        """Fit must actually learn: when states are an exact affine function
        of the activations, project(acts) recovers round(states) exactly."""
        rng = np.random.default_rng(0)
        dim = 16
        true_W = rng.standard_normal((dim, 2))
        true_b = np.array([3.0, -2.0])
        acts = rng.standard_normal((200, dim))
        states = acts @ true_W + true_b  # exact linear map

        p = ManifoldProjector(input_dim=dim)
        p.fit(acts, states)
        proj = p.project(acts)

        # Fit recovered W, b closely, so projected integers match the
        # true (rounded) Eisenstein coordinates for every sample.
        expected = np.round(states).astype(int)
        np.testing.assert_array_equal(proj, expected)

    @pytest.mark.parametrize("pt", [(1, 0), (0, 1), (1, 1), (-1, 0), (0, -1)])
    def test_hexagonal_symmetry(self, pt):
        """Manifold distance respects hexagonal symmetry."""
        p = ManifoldProjector(input_dim=4)
        z1 = np.array([[0, 0]])
        # Verify Eisenstein norm: N(a,b) = a² - ab + b²
        # All six unit neighbours of the origin have distance 1.
        z2 = np.array([pt])
        d = p.manifold_distance(z1, z2)
        np.testing.assert_almost_equal(d[0], 1.0, decimal=10)

    def test_manifold_distance_returns_per_row_array(self):
        """Distance is computed row-wise for batches, not collapsed."""
        p = ManifoldProjector(input_dim=4)
        z1 = np.array([[0, 0], [1, 1]])
        z2 = np.array([[1, 0], [0, 1]])
        d = p.manifold_distance(z1, z2)
        assert d.shape == (2,)
        np.testing.assert_array_almost_equal(d, [1.0, 1.0])

    def test_constraint_margin(self):
        """Points inside disk = positive margin, outside = negative."""
        p = ManifoldProjector(input_dim=4)
        inside = np.array([[1, 0]])
        outside = np.array([[100, 0]])
        r2 = 10.0
        assert p.constraint_margin(inside, r2) > 0
        assert p.constraint_margin(outside, r2) < 0

    def test_constraint_margin_vectorized(self):
        """Margin is returned per-point for a batch."""
        p = ManifoldProjector(input_dim=4)
        pts = np.array([[1, 0], [2, 0], [100, 0]])
        margin = p.constraint_margin(pts, radius_sq=10.0)
        assert margin.shape == (3,)
        assert np.all(margin[:2] > 0)
        assert margin[2] < 0

    def test_round_trip(self):
        """Inverse projection approximately preserves structure."""
        np.random.seed(99)
        dim = 8
        p = ManifoldProjector(input_dim=dim)
        acts = np.random.randn(20, dim)
        states = np.random.randn(20, 2) * 3
        p.fit(acts, states)
        projected = p.project(acts)
        recovered = p.inverse_project(projected.astype(float))
        # Low-rank projection loses info, but structure should correlate
        corr = np.corrcoef(acts.flatten(), recovered.flatten())[0, 1]
        assert abs(corr) > 0.1  # some structure preserved

    def test_inverse_project_shape(self):
        """inverse_project maps (N, 2) points back to (N, input_dim)."""
        np.random.seed(5)
        dim = 12
        p = ManifoldProjector(input_dim=dim)
        p.fit(np.random.randn(30, dim), np.random.randn(30, 2))
        pts = np.array([[1, 0], [2, 3], [-1, -1]], dtype=float)
        out = p.inverse_project(pts)
        assert out.shape == (3, dim)

    def test_batch_projection(self):
        """N activations → N manifold points."""
        np.random.seed(7)
        p = ManifoldProjector(input_dim=32)
        acts = np.random.randn(100, 32)
        states = np.random.randn(100, 2)
        p.fit(acts, states)
        result = p.project(acts)
        assert result.shape == (100, 2)

    def test_project_empty_batch(self):
        """Empty input yields an empty (0, 2) integer result, not an error."""
        p = ManifoldProjector(input_dim=8)
        out = p.project(np.zeros((0, 8)))
        assert out.shape == (0, 2)
        assert out.dtype == int

    def test_project_dimension_mismatch_raises(self):
        """Activations with the wrong feature count must raise, not silently
        broadcast against the (input_dim, 2) weight matrix."""
        p = ManifoldProjector(input_dim=8)
        bad = np.zeros((3, 4))  # 4 != input_dim 8
        with pytest.raises(ValueError):
            p.project(bad)

    def test_manifold_radius_clamp(self):
        """Points outside manifold radius get clamped."""
        np.random.seed(11)
        p = ManifoldProjector(input_dim=4, manifold_radius=5)
        acts = np.random.randn(20, 4)
        states = np.random.randn(20, 2) * 2
        p.fit(acts, states)
        pts = p.project(acts)
        norms = pts[:, 0] ** 2 - pts[:, 0] * pts[:, 1] + pts[:, 1] ** 2
        # All norms should be ≤ manifold_radius^2
        assert np.all(norms <= p.manifold_radius ** 2)

    def test_clamp_holds_under_extreme_scaling(self):
        """Even with huge target magnitudes and a tiny radius, every projected
        point stays within the constraint disk (exercises the clamp branch)."""
        rng = np.random.default_rng(123)
        p = ManifoldProjector(input_dim=4, manifold_radius=3)
        acts = rng.standard_normal((500, 4)) * 5
        states = rng.standard_normal((500, 2)) * 1e3  # far outside radius
        p.fit(acts, states)
        pts = p.project(acts)
        # At least some points must have triggered the clamp, else the test
        # would not actually exercise that branch.
        unclamped_norms = (states ** 2).sum(axis=1)
        assert np.any(unclamped_norms > p.manifold_radius ** 2)
        norms = pts[:, 0] ** 2 - pts[:, 0] * pts[:, 1] + pts[:, 1] ** 2
        assert np.all(norms <= p.manifold_radius ** 2)

    def test_seed_makes_construction_reproducible(self):
        """Two projectors built with the same seed have identical weights,
        and unseeded projectors differ (documents the reproducibility knob).

        Note: seed only affects the pre-fit weights — fit() fully overwrites
        W/b via deterministic least squares, so the seed is irrelevant once
        fitted. Reproducibility matters for unfitted / pre-fit projection.
        """
        a = ManifoldProjector(input_dim=8, seed=2024)
        b = ManifoldProjector(input_dim=8, seed=2024)
        c = ManifoldProjector(input_dim=8)
        np.testing.assert_array_equal(a.W, b.W)
        assert not np.array_equal(a.W, c.W)


class TestStitchRegistry:
    def test_register_and_get(self):
        """Register and retrieve a stitching matrix."""
        reg = StitchRegistry()
        p = ManifoldProjector(input_dim=8)
        reg.register('model_a', 'model_b', p)
        assert reg.get('model_a', 'model_b') is p

    def test_get_missing_returns_none(self):
        """get on an unregistered pair returns None (documented)."""
        reg = StitchRegistry()
        assert reg.get('a', 'b') is None

    def test_can_stitch(self):
        """can_stitch returns True only for registered pairs."""
        reg = StitchRegistry()
        p = ManifoldProjector(input_dim=8)
        reg.register('model_a', 'model_b', p)
        assert reg.can_stitch('model_a', 'model_b')
        assert not reg.can_stitch('model_b', 'model_a')

    def test_stitch_pipeline(self):
        """Full stitch: source → manifold → target."""
        np.random.seed(33)
        dim = 8
        reg = StitchRegistry()
        src_to_m = ManifoldProjector(input_dim=dim)
        m_to_tgt = ManifoldProjector(input_dim=dim)

        acts = np.random.randn(30, dim)
        states = np.random.randn(30, 2) * 3
        src_to_m.fit(acts, states)
        m_to_tgt.fit(acts, states)

        reg.register('src', 'manifold', src_to_m)
        reg.register('manifold', 'tgt', m_to_tgt)

        result = reg.stitch('src', 'tgt', acts)
        assert result is not None
        assert result.shape == (30, dim)

    def test_stitch_uses_registered_projectors(self):
        """stitch() must actually route through the registered source->manifold
        and manifold->target projectors, not just return the right shape.
        Fitting the manifold->target projector on different data changes the
        stitched output (fit fully determines W/b, so we vary the data)."""
        rng = np.random.default_rng(8)
        dim = 6
        acts = rng.standard_normal((20, dim))
        states = rng.standard_normal((20, 2))
        src_to_m = ManifoldProjector(input_dim=dim)
        src_to_m.fit(acts, states)

        # Two target projectors fit on *different* target states.
        m_to_tgt_a = ManifoldProjector(input_dim=dim)
        m_to_tgt_a.fit(acts, states)
        m_to_tgt_b = ManifoldProjector(input_dim=dim)
        m_to_tgt_b.fit(acts, states * 2.0 + 1.0)
        assert not np.allclose(m_to_tgt_a.W, m_to_tgt_b.W)

        reg_a = StitchRegistry()
        reg_a.register('src', 'manifold', src_to_m)
        reg_a.register('manifold', 'tgt', m_to_tgt_a)
        reg_b = StitchRegistry()
        reg_b.register('src', 'manifold', src_to_m)
        reg_b.register('manifold', 'tgt', m_to_tgt_b)

        out_a = reg_a.stitch('src', 'tgt', acts)
        out_b = reg_b.stitch('src', 'tgt', acts)
        assert out_a.shape == out_b.shape == (20, dim)
        assert not np.allclose(out_a, out_b)

    def test_stitch_missing_returns_none(self):
        """Stitch with missing matrices returns None."""
        reg = StitchRegistry()
        result = reg.stitch('a', 'b', np.random.randn(5, 8))
        assert result is None

    def test_stitch_missing_one_leg_returns_none(self):
        """Even if source->manifold exists, a missing manifold->target leg
        yields None (covers the half-registered branch)."""
        reg = StitchRegistry()
        reg.register('src', 'manifold', ManifoldProjector(input_dim=8))
        assert reg.stitch('src', 'tgt', np.random.randn(5, 8)) is None
