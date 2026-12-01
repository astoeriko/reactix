"""A banded linear solver for Lineax, backed by LAPACK's dgbtrf/dgbtrs.

Usage with Diffrax:

    root_finder = diffrax.with_stepsize_controller_tols(diffrax.VeryChord)(
        linear_solver=Banded(lower=2, upper=2)
    )
    solver = diffrax.Kvaerno5(root_finder=root_finder)
    diffrax.diffeqsolve(term, solver, ..., stepsize_controller=diffrax.PIDController(...))

Assumes float64 (jax.config.update("jax_enable_x64", True)).
"""

import functools
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from scipy.linalg import lapack


# --------------------------------------------------------------- host side
def _gbtrf(ab, lower, upper):
    lu, ipiv, info = lapack.dgbtrf(ab, lower, upper)
    return lu, ipiv.astype(np.int32), np.int32(info)


def _gbtrs(lu, ipiv, rhs, trans, lower, upper):
    x, info = lapack.dgbtrs(lu, lower, upper, rhs, ipiv, trans=int(trans))
    return x


# ------------------------------------------------------- band extraction
def extract_band(
    operator: lx.AbstractLinearOperator, lower: int, upper: int, flatten: Callable, unflatten: Callable
) -> jax.Array:
    """
    Extract banded matrix from a linear operator, returning a 2D array in diagonal-ordered form.

    The basic idea for extracting the band is to multiply the operator by a set of unit vectors
    (one for each column). Since the matrix is banded, the unit vectors can be stacked to extract
    several bands at once without any overlaps. This is the same compression trick as used in
    Lineax's tridiagonal path: colour column j by j % (l + u + 1). Within any row only l + u + 1
    consecutive columns are nonzero, so no two of them collide, and A[i, j] == compressed[j % p, i].

    The result is stored in diagonal-ordered form, that is, the main diagonal is placed
    in the center row, with the upper diagonals above and the lower diagonals below
    (for an example, see the SciPy documentation for `scipy.linalg.solve_banded`).

    Parameters
    ----------
    operator : lx.AbstractLinearOperator
        The linear operator to extract the band from.
    lower : int
        The number of lower diagonals to extract.
    upper : int
        The number of upper diagonals to extract.
    flatten : Callable
        A function that flattens the input to a 1D array.
    unflatten : Callable
        A function that unflattens a 1D array to the original input shape.

    Returns
    -------
    jax.Array
        A 2D array of shape (lower + upper + 1, n) containing the banded matrix in diagonal-ordered form
    """

    def operator_mv(x):
        return flatten(operator.mv(unflatten(x)))

    n = operator.in_size()
    # distance between entries entries in unit vectors to avoid collisions
    p = lower + upper + 1
    cols = jnp.arange(n)
    # Create stacked unit vectors
    basis = (cols[None, :] % p == jnp.arange(p)[:, None]).astype(jnp.float64)
    # Multiply matrix by the stacked unit vectors to get the compressed band
    compressed = jax.vmap(operator_mv)(basis)  # (p, n)

    # Unpack the result and store it in diagonal-ordered form.
    rows = []
    for r in range(p):
        i = cols + r - upper  # ab[r, j] == A[j + r - u, j]
        valid = (i >= 0) & (i < n)
        rows.append(jnp.where(valid, compressed[cols % p, jnp.clip(i, 0, n - 1)], 0.0))
    return jnp.stack(rows)


# ------------------------------------------------------------- the solver
class Banded(lx.AbstractLinearSolver):
    """Banded LU with partial pivoting, via LAPACK.

    `lower` and `upper` are the half-bandwidths. These are a promise, not a
    check: declaring them too small silently gives wrong answers, so validate
    against a dense Jacobian once while developing.
    """

    lower: int = eqx.field(static=True)
    upper: int = eqx.field(static=True)
    flatten: Callable[[Any], jax.Array] = eqx.field(static=True)
    unflatten: Callable[[jax.Array], Any] = eqx.field(static=True)

    def init(self, operator, options: dict[str, Any]):
        del options
        n = operator.in_size()
        if n != operator.out_size():
            raise ValueError('`Banded` requires a square operator.')
        lower_bandwidth, upper_bandwidth = self.lower, self.upper
        ab = extract_band(operator, lower_bandwidth, upper_bandwidth, self.flatten, self.unflatten)
        ab = jnp.concatenate([jnp.zeros((lower_bandwidth, n)), ab])  # LAPACK workspace rows
        lu, ipiv, info = jax.pure_callback(
            functools.partial(_gbtrf, lower=lower_bandwidth, upper=upper_bandwidth),
            (
                jax.ShapeDtypeStruct((2 * lower_bandwidth + upper_bandwidth + 1, n), jnp.float64),
                jax.ShapeDtypeStruct((n,), jnp.int32),
                jax.ShapeDtypeStruct((), jnp.int32),
            ),
            ab,
        )
        # trans: 0 -> solve A x = b, 1 -> solve A^T x = b
        return lu, ipiv, info, jnp.array(0, jnp.int32)

    def compute(self, state, vector, options: dict[str, Any]):
        del options
        lu, ipiv, info, trans = state
        vector = self.flatten(vector)
        (n,) = vector.shape
        solution = jax.pure_callback(
            functools.partial(_gbtrs, lower=self.lower, upper=self.upper),
            jax.ShapeDtypeStruct((n,), jnp.float64),
            lu,
            ipiv,
            vector,
            trans,
        )
        result = lx.RESULTS.where(info == 0, lx.RESULTS.successful, lx.RESULTS.singular)
        solution = self.unflatten(solution)
        return solution, result, {}

    def transpose(self, state, options: dict[str, Any]):
        # Free: dgbtrs takes a trans flag, so the factorisation is reused as-is.
        # This is what keeps reverse-mode AD working through the solve.
        lu, ipiv, info, trans = state
        return (lu, ipiv, info, 1 - trans), options

    def conj(self, state, options: dict[str, Any]):
        return state, options  # real matrices only

    def assume_full_rank(self):
        return True
