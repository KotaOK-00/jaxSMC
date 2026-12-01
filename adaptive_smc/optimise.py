from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from adaptive_smc.smc_types import OptimisingProcedure
from adaptive_smc.utils import apply_vmap_batch


def make_optimize_within_a_fixed_grid(grid: ArrayLike, batch_size=jnp.inf) -> OptimisingProcedure:
    """
    Constructing a maximisation procedure of a function over a grid.
    We use apply_vmap_batch to apply the function to the grid in batches of fixed sizes (by default inf)
    """

    def optimize_within_a_grid(func: Callable[[ArrayLike], ArrayLike], x: ArrayLike) -> ArrayLike:
        output_shape = func(grid.at[0].get()).shape
        fun_applied_to_grid = apply_vmap_batch(jax.vmap(func), grid, batch_size, output_shape)
        best = grid.at[jnp.argmax(fun_applied_to_grid, keepdims=True).at[0].get()].get()
        # If every grid point is masked (-inf, e.g. by the ESS guard), keep the previous parameter.
        return jnp.where(jnp.any(jnp.isfinite(fun_applied_to_grid)), best, x)

    # Exposed so that the SMC samplers can detect when this grid coincides with their
    # criteria grid and reuse the already-computed criteria values instead of
    # evaluating the objective on the grid a second time.
    optimize_within_a_grid.grid = grid

    return optimize_within_a_grid


def make_optimize_within_a_grid(minmax: Tuple[float, float], interval: Tuple[float, float],
                                n_steps: int) -> OptimisingProcedure:
    """
    Constructing a maximisation procedure of a function over a unidimensional grid.
    The grid is centered around the initialisation point of the maximisation procedure, is made of
    n_steps regularly distributed points. All the points outside the interval defined by the minmax tuple are flattened.
    """
    my_min, my_max = minmax
    a, b = interval

    def optimize_within_a_grid(func: Callable[[ArrayLike], ArrayLike], x: ArrayLike) -> ArrayLike:
        grid = x + jnp.linspace(a, b, n_steps)
        grid = jnp.minimum(jnp.maximum(grid, my_min), my_max)
        fun_applied_to_grid = jax.vmap(func)(grid)
        best = grid.at[jnp.argmax(fun_applied_to_grid, keepdims=True).at[0].get()].get()
        # If every grid point is masked (-inf, e.g. by the ESS guard), keep the previous parameter.
        return jnp.where(jnp.any(jnp.isfinite(fun_applied_to_grid)), best, x)

    return optimize_within_a_grid


def make_constant() -> OptimisingProcedure:
    def solve(_, x):
        """
        Trivial optimisation procedure returning the input
        """
        return x

    return solve


def make_optimize_with_gradient_ascent(n_steps: int = 50,
                                       learning_rate: float = 0.05,
                                       optimizer: str = "adam",
                                       minibatch_size: Optional[int] = None,
                                       minmax: Optional[Tuple[ArrayLike, ArrayLike]] = (1e-3, 1e3),
                                       log_scale: bool = True,
                                       decay: float = 0.,
                                       tail_averaging: bool = False,
                                       b1: float = 0.9,
                                       b2: float = 0.999,
                                       eps: float = 1e-8,
                                       momentum: float = 0.,
                                       n_backtracking: int = 10) -> OptimisingProcedure:
    r"""
    Constructing a maximisation procedure of a (differentiable) function by (stochastic) gradient ascent,
    warm-started at the previous parameter x.

    The iterates live in u-space, u = log(x) if log_scale (for positive parameters such as RW scales) else u = x,
    and are projected onto the box minmax (given in x-space, None to disable) after each step.

    optimizer:
        "adam": u_{k+1} = u_k + lr_k * \hat m_k / (\sqrt{\hat v_k} + eps), with bias-corrected moments (b1, b2).
        "sgd":  u_{k+1} = u_k + lr_k * m_k, m_k = momentum * m_{k-1} + \nabla f(u_k).
    with lr_k = learning_rate / (1 + k)^decay (decay in (1/2, 1] gives Robbins--Monro step sizes).

    minibatch_size:
        None: full-batch gradient of the criteria estimate (the estimate itself is random, being a
              particle approximation, but it is fixed during the inner optimisation).
        int:  stochastic gradients, each step uses an independent subsample (with replacement) of `minibatch_size`
              couples (z, z'). Requires the objective to expose `func.minibatch(param, key, size)` (the SMC criteria
              estimates do), and a PRNG key (passed by the SMC sampler).

    tail_averaging: return the average of the iterates (in u-space) over the second half of the run, which reduces
        the variance of the output when using stochastic gradients.

    A step landing where the objective or its gradient is not finite (e.g. masked by the ESS guard) is rejected: the
    iterate goes back to the last valid point and (full-batch only) the step size is halved. The output is the largest
    step x -> u0 + alpha (u_final - u0), alpha in {1, 1/2, ..., 2^(1 - n_backtracking)}, at which the full-batch
    objective is finite, and x itself if there is none.
    """
    if optimizer not in ("adam", "sgd"):
        raise ValueError(f"Unknown optimizer {optimizer}, expected 'adam' or 'sgd'.")

    if minmax is not None:
        lo, hi = jnp.asarray(minmax[0]), jnp.asarray(minmax[1])
        u_lo, u_hi = (jnp.log(lo), jnp.log(hi)) if log_scale else (lo, hi)

    def to_x(u):
        return jnp.exp(u) if log_scale else u

    def to_u(x):
        return jnp.log(x) if log_scale else x

    def project(u):
        return u if minmax is None else jnp.clip(u, u_lo, u_hi)

    def optimize_with_gradient_ascent(func: Callable[[ArrayLike], ArrayLike], x: ArrayLike,
                                      key: Optional[ArrayLike] = None) -> ArrayLike:
        x = jnp.asarray(x, dtype=jnp.result_type(float))
        u0 = project(to_u(x))

        if minibatch_size is None:
            def objective(u, _):
                return func(to_x(u))
        else:
            if key is None:
                raise ValueError("Stochastic gradient ascent with minibatches requires a PRNG key.")

            def objective(u, k):
                return func.minibatch(to_x(u), jax.random.fold_in(key, k), minibatch_size)

        value_and_grad = jax.value_and_grad(objective)
        start_averaging = n_steps // 2

        def step(k, carry):
            u, u_prev, m, v, scale, u_sum, n_sum = carry
            value, grad = value_and_grad(u, k)
            ok = jnp.isfinite(value) & jnp.all(jnp.isfinite(grad))
            # Rejected step (e.g. the iterate left the region allowed by the ESS guard): go back to the last valid
            # iterate and, with full-batch gradients, halve the step size. With minibatches, a rejection may only be
            # due to the subsample (noisy ESS), so the step size is kept and the next minibatch is tried.
            u = jnp.where(ok, u, u_prev)
            if minibatch_size is None:
                scale = jnp.where(ok, scale, 0.5 * scale)
            grad = jnp.where(ok, grad, jnp.zeros_like(grad))
            lr = scale * learning_rate / (1. + k) ** decay
            if optimizer == "adam":
                new_m = b1 * m + (1. - b1) * grad
                new_v = b2 * v + (1. - b2) * jnp.square(grad)
                m_hat = new_m / (1. - b1 ** (k + 1.))
                v_hat = new_v / (1. - b2 ** (k + 1.))
                update = m_hat / (jnp.sqrt(v_hat) + eps)
            else:
                new_m = momentum * m + grad
                new_v = v
                update = new_m
            m = jnp.where(ok, new_m, m)
            v = jnp.where(ok, new_v, v)
            average = ok & (k >= start_averaging)
            u_sum = u_sum + jnp.where(average, u, jnp.zeros_like(u))
            n_sum = n_sum + average
            return jnp.where(ok, project(u + lr * update), u), u, m, v, scale, u_sum, n_sum

        zeros = jnp.zeros_like(u0)
        u, _, _, _, _, u_sum, n_sum = jax.lax.fori_loop(0, n_steps, step,
                                                             (u0, u0, zeros, zeros, 1., zeros, 0))
        if tail_averaging:
            u = jnp.where(n_sum > 0, u_sum / jnp.maximum(n_sum, 1), u)
        # Full-batch backtracking along the segment [u0, u]: return the largest step u0 + alpha (u - u0),
        # alpha in {1, 1/2, ..., 2^-(n_backtracking-1)}, at which the objective is finite; else the previous x.
        alphas = 0.5 ** jnp.arange(n_backtracking)
        finite = jax.lax.map(lambda a: jnp.isfinite(func(to_x(project(u0 + a * (u - u0))))), alphas)
        alpha = alphas.at[jnp.argmax(finite)].get()
        return jnp.where(jnp.any(finite), to_x(project(u0 + alpha * (u - u0))), x)

    optimize_with_gradient_ascent.is_stochastic = minibatch_size is not None
    return optimize_with_gradient_ascent
