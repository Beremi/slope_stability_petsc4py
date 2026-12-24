"""Shape-function derivatives against finite differences."""

from __future__ import annotations

import numpy as np
import pytest

from petsc_ssr.fem.basis import local_basis_volume_2d, local_basis_volume_3d


@pytest.mark.parametrize("elem_type", ["P1", "P2", "P4"])
@pytest.mark.parametrize(
    ("dim", "basis"), [(2, local_basis_volume_2d), (3, local_basis_volume_3d)]
)
def test_derivatives_match_finite_differences(dim, basis, elem_type) -> None:
    points = np.random.default_rng(0).random((dim, 6)) / dim
    _, *derivatives = basis(elem_type, points)
    step = 1.0e-6
    for axis, derivative in enumerate(derivatives):
        shift = np.zeros((dim, 1))
        shift[axis] = step
        difference = (
            basis(elem_type, points + shift)[0] - basis(elem_type, points - shift)[0]
        ) / (2.0 * step)
        np.testing.assert_allclose(
            np.broadcast_to(derivative, difference.shape),
            difference,
            rtol=0.0,
            atol=1.0e-7,
        )
