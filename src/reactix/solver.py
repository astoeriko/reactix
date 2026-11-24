"""A banded linear solver for Lineax, backed by LAPACK's dgbtrf/dgbtrs.

Usage with Diffrax:

    root_finder = diffrax.with_stepsize_controller_tols(diffrax.VeryChord)(
        linear_solver=Banded(lower=2, upper=2)
    )
    solver = diffrax.Kvaerno5(root_finder=root_finder)
    diffrax.diffeqsolve(term, solver, ..., stepsize_controller=diffrax.PIDController(...))

Assumes float64 (jax.config.update("jax_enable_x64", True)) and a flat array state.
"""

import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from scipy.linalg import lapack


# --------------------------------------------------------------- host side
def _gbtrf(ab, l, u):
    lu, ipiv, info = lapack.dgbtrf(ab, l, u)
    return lu, ipiv.astype(np.int32), np.int32(info)


def _gbtrs(lu, ipiv, rhs, trans, l, u):
    x, info = lapack.dgbtrs(lu, l, u, rhs, ipiv, trans=int(trans))
    return x


# ------------------------------------------------------- band extraction
def extract_band(operator, l, u):
    """Diagonal-ordered band, shape (l + u + 1, n), via l + u + 1 mat-vecs.

    Uses the same compression trick as Lineax's tridiagonal path: colour column j
    by j % (l + u + 1). Within any row only l + u + 1 consecutive columns are
    nonzero, so no two of them collide, and A[i, j] == compressed[j % p, i].
    """
    n = operator.in_size()
    p = l + u + 1
    cols = jnp.arange(n)
    basis = (cols[None, :] % p == jnp.arange(p)[:, None]).astype(jnp.float64)
    compressed = jax.vmap(operator.mv)(basis)  # (p, n)
    rows = []
    for r in range(p):
        i = cols + r - u  # ab[r, j] == A[j + r - u, j]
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

    def init(self, operator, options: dict[str, Any]):
        del options
        n = operator.in_size()
        if n != operator.out_size():
            raise ValueError("`Banded` requires a square operator.")
        l, u = self.lower, self.upper
        ab = extract_band(operator, l, u)
        ab = jnp.concatenate([jnp.zeros((l, n)), ab])  # LAPACK workspace rows
        lu, ipiv, info = jax.pure_callback(
            functools.partial(_gbtrf, l=l, u=u),
            (
                jax.ShapeDtypeStruct((2 * l + u + 1, n), jnp.float64),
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
        (n,) = vector.shape
        solution = jax.pure_callback(
            functools.partial(_gbtrs, l=self.lower, u=self.upper),
            jax.ShapeDtypeStruct((n,), jnp.float64),
            lu,
            ipiv,
            vector,
            trans,
        )
        result = lx.RESULTS.where(info == 0, lx.RESULTS.successful, lx.RESULTS.singular)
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
