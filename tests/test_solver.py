import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import lineax as lx
import numpy as np

from reactix.solver import Banded, extract_band


def _banded_matrix():
    return jnp.array(
        [
            [5.0, 1.0, 0.0, 0.0, 0.0],
            [2.0, 6.0, 3.0, 0.0, 0.0],
            [4.0, 1.0, 7.0, 2.0, 0.0],
            [0.0, 5.0, 1.0, 8.0, 3.0],
            [0.0, 0.0, 6.0, 2.0, 9.0],
        ],
        dtype=jnp.float64,
    )


def test_extract_band_returns_diagonal_ordered_storage():
    matrix = _banded_matrix()
    lower, upper = 2, 1

    actual = extract_band(
        lx.MatrixLinearOperator(matrix),
        lower,
        upper,
        flatten=lambda value: value,
        unflatten=lambda value: value,
    )

    expected = np.zeros((lower + upper + 1, matrix.shape[0]))
    matrix_np = np.asarray(matrix)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            if row - column <= lower and column - row <= upper:
                expected[upper + row - column, column] = matrix_np[row, column]

    np.testing.assert_allclose(actual, expected)


def test_banded_solver_solves_nonsymmetric_matrix():
    matrix = _banded_matrix()
    expected = jnp.array([1.0, -2.0, 0.5, 3.0, -1.0], dtype=jnp.float64)
    rhs = matrix @ expected
    solver = Banded(
        lower=2,
        upper=1,
        flatten=lambda value: value,
        unflatten=lambda value: value,
    )

    solution = lx.linear_solve(lx.MatrixLinearOperator(matrix), rhs, solver=solver)

    assert solution.result == lx.RESULTS.successful
    np.testing.assert_allclose(solution.value, expected, rtol=1e-12, atol=1e-12)