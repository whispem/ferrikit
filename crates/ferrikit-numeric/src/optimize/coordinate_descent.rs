//! Coordinate descent for the elastic net, a port of
//! `enet_coordinate_descent` of `sklearn/linear_model/_cd_fast.pyx` in
//! scikit-learn 1.9.1, for dense features.
//!
//! The port follows the Cython code step by step: the same residual
//! updates, duality gap, Gap Safe screening rules and stopping tests, in
//! the precision of the data, so that it takes the same iterations. The
//! BLAS calls of the Cython code are written as plain loops; they sum in
//! another order than an optimized BLAS, so results can differ in the last
//! bits. Its licence is in `THIRD_PARTY_LICENSES`.
//!
//! The function minimizes
//!
//! `P(w) = 1/2 ||y - X w||_2^2 + alpha ||w||_1 + beta/2 ||w||_2^2`.

use ferrikit_core::pyfmt::format_exp;
use ferrikit_core::{Float, Warning, warn};
use ndarray::ArrayView2;

/// `RAND_R_MAX` of `sklearn.utils._random`: the exclusive upper bound of
/// the seed that the caller draws with `rng.randint(0, RAND_R_MAX)`.
pub const RAND_R_MAX: u32 = 2_147_483_647;

/// `DEFAULT_SEED` of `sklearn.utils._random`, used when a seed is zero.
const DEFAULT_SEED: u32 = 1;

/// `our_rand_r` of `sklearn.utils._random`: a xorshift generator.
fn our_rand_r(seed: &mut u32) -> u32 {
    if *seed == 0 {
        *seed = DEFAULT_SEED;
    }
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed % (RAND_R_MAX + 1)
}

const MESSAGE_CONV: &str = "Objective did not converge. You might want to increase the number \
                            of iterations, check the scale of the features or consider \
                            increasing regularisation.";

const MESSAGE_RIDGE: &str = "Linear regression models with a zero l1 penalization strength are \
                             more efficiently fitted using one of the solvers implemented in \
                             sklearn.linear_model.Ridge/RidgeCV instead.";

/// The result of [`enet_coordinate_descent`], as the tuple that the Cython
/// function returns besides `w`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnetResult<F> {
    /// Duality gap at the last check.
    pub gap: F,
    /// Tolerance on the duality gap: `tol` times `y @ y`.
    pub tol: F,
    /// Number of iterations run, counting the last one.
    pub n_iter: usize,
}

/// Options of [`enet_coordinate_descent`].
#[derive(Debug, Clone, Copy)]
pub struct EnetOptions {
    /// `max_iter`: maximum number of passes over the coordinates.
    pub max_iter: usize,
    /// `random`: visit the coordinates in random order.
    pub random: bool,
    /// `positive`: constrain the coefficients to be non-negative.
    pub positive: bool,
    /// `do_screening`: apply the Gap Safe screening rules.
    pub do_screening: bool,
    /// The seed of the coordinate order, as the caller draws it with
    /// `rng.randint(0, RAND_R_MAX)`; it is drawn even for cyclic order.
    pub seed: u32,
}

fn dot<F: Float>(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::zero(), |sum, (x, y)| sum + *x * *y)
}

fn axpy<F: Float>(a: F, x: &[F], y: &mut [F]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = *y + a * *x;
    }
}

fn fsign<F: Float>(f: F) -> F {
    if f == F::zero() {
        F::zero()
    } else if f > F::zero() {
        F::one()
    } else {
        -F::one()
    }
}

fn fmax<F: Float>(x: F, y: F) -> F {
    if x > y { x } else { y }
}

/// `gap_enet`: the duality gap and the dual norm of `X.T @ R - beta * w`,
/// which it stores in `xta`.
#[allow(clippy::too_many_arguments)]
fn gap_enet<F: Float>(
    columns: &[Vec<F>],
    w: &[F],
    alpha: F,
    beta: F,
    y: &[F],
    r: &[F],
    xta: &mut [F],
    positive: bool,
) -> (F, F) {
    let zero = F::zero();
    let half = F::from_f64(0.5);
    let w_l2_norm2 = if beta > zero { dot(w, w) } else { zero };
    let r_norm2 = dot(r, r);
    let ry = if !(alpha == zero && beta == zero) {
        dot(r, y)
    } else {
        zero
    };
    if alpha == zero {
        for (xta, column) in xta.iter_mut().zip(columns) {
            *xta = dot(column, r);
        }
        let dual_norm_xta = dot(xta, xta);
        if beta == zero {
            return (dual_norm_xta, dual_norm_xta);
        }
        let mut gap = r_norm2 + half * beta * w_l2_norm2 - ry;
        gap = gap + F::one() / (F::from_f64(2.0) * beta) * dual_norm_xta;
        return (gap, dual_norm_xta);
    }
    for ((xta, column), w) in xta.iter_mut().zip(columns).zip(w) {
        // gemv with beta: XtA = 1.0 * X.T @ R + (-beta) * w.
        *xta = dot(column, r) + (-beta) * *w;
    }
    let dual_norm_xta = if positive {
        xta[1..]
            .iter()
            .fold(xta[0], |m, d| if *d > m { *d } else { m })
    } else {
        xta[1..]
            .iter()
            .fold(xta[0].abs(), |m, d| if d.abs() > m { d.abs() } else { m })
    };
    let w_l1_norm = w.iter().fold(zero, |sum, w| sum + w.abs());
    // dual_gap_formulation_A
    let primal = half * (r_norm2 + beta * w_l2_norm2) + alpha * w_l1_norm;
    let scale = if dual_norm_xta > alpha {
        alpha / dual_norm_xta
    } else {
        F::one()
    };
    let dual = -half * (scale * scale) * (r_norm2 + beta * w_l2_norm2) + scale * ry;
    (primal - dual, dual_norm_xta)
}

/// The Gap Safe screening rules: keeps in `active` the features that may
/// be nonzero at the optimum, and sets the others to zero.
#[allow(clippy::too_many_arguments)]
fn screen<F: Float>(
    columns: &[Vec<F>],
    norm2_cols: &[F],
    w: &mut [F],
    r: &mut [F],
    xta: &[F],
    alpha: F,
    beta: F,
    gap: F,
    dual_norm_xta: F,
    active: &mut Vec<usize>,
    excluded: &mut [bool],
    first: bool,
) {
    active.clear();
    let bound = (F::from_f64(2.0) * gap).sqrt() / alpha;
    for j in 0..columns.len() {
        if first {
            if norm2_cols[j] == F::zero() {
                w[j] = F::zero();
                excluded[j] = true;
                continue;
            }
        } else if excluded[j] {
            continue;
        }
        let xj_theta = xta[j] / fmax(alpha, dual_norm_xta);
        let d_j = (F::one() - xj_theta.abs()) / (norm2_cols[j] + beta).sqrt();
        if d_j <= bound {
            active.push(j);
            excluded[j] = false;
        } else {
            if w[j] != F::zero() {
                axpy(w[j], &columns[j], r);
                w[j] = F::zero();
            }
            excluded[j] = true;
        }
    }
}

/// `enet_coordinate_descent(w, alpha, beta, X, y, max_iter, tol, rng,
/// random, positive, do_screening)`: updates `w` in place and returns the
/// duality gap, the scaled tolerance and the number of iterations.
///
/// Warns with a [`Warning::Convergence`] when `max_iter` iterations do not
/// reach the tolerance, with the message of scikit-learn.
///
/// # Panics
///
/// When `w` does not have one value per column of `x` or `y` one value per
/// row.
pub fn enet_coordinate_descent<F: Float>(
    w: &mut [F],
    alpha: F,
    beta: F,
    x: ArrayView2<'_, F>,
    y: &[F],
    tol: F,
    options: &EnetOptions,
) -> EnetResult<F> {
    let (n_samples, n_features) = x.dim();
    assert_eq!(w.len(), n_features, "one coefficient per feature");
    assert_eq!(y.len(), n_samples, "one target per sample");
    let zero = F::zero();
    let columns: Vec<Vec<F>> = x.columns().into_iter().map(|c| c.to_vec()).collect();
    // norm2_cols_X = np.einsum("ij,ij->j", X, X)
    let norm2_cols: Vec<F> = columns.iter().map(|c| dot(c, c)).collect();
    let mut seed = options.seed;
    let do_screening = options.do_screening && alpha != zero;
    let d_w_tol = tol;

    // R = y - X @ w
    let mut r: Vec<F> = y.to_vec();
    for i in 0..n_samples {
        let xw = columns
            .iter()
            .zip(w.iter())
            .fold(zero, |sum, (c, w)| sum + c[i] * *w);
        r[i] = r[i] + (-F::one()) * xw;
    }
    let tol = tol * dot(y, y);
    let mut xta = vec![zero; n_features];
    let (mut gap, mut dual_norm_xta) =
        gap_enet(&columns, w, alpha, beta, y, &r, &mut xta, options.positive);
    if gap <= tol {
        return EnetResult {
            gap,
            tol,
            n_iter: 0,
        };
    }

    let mut active: Vec<usize> = (0..n_features).collect();
    let mut excluded = vec![false; n_features];
    if do_screening {
        screen(
            &columns,
            &norm2_cols,
            w,
            &mut r,
            &xta,
            alpha,
            beta,
            gap,
            dual_norm_xta,
            &mut active,
            &mut excluded,
            true,
        );
    }

    let mut converged = false;
    let mut n_iter = 0;
    while n_iter < options.max_iter {
        let mut w_max = zero;
        let mut d_w_max = zero;
        let n_active = active.len();
        for f_iter in 0..n_active {
            let mut j = if options.random {
                (our_rand_r(&mut seed) % n_active as u32) as usize
            } else {
                f_iter
            };
            if do_screening {
                j = active[j];
            }
            if norm2_cols[j] == zero {
                continue;
            }
            let w_j = w[j];
            let tmp = dot(&columns[j], &r) + w_j * norm2_cols[j];
            w[j] = if options.positive && tmp < zero {
                zero
            } else {
                fsign(tmp) * fmax(tmp.abs() - alpha, zero) / (norm2_cols[j] + beta)
            };
            if w[j] != w_j {
                axpy(w_j - w[j], &columns[j], &mut r);
            }
            let d_w_j = (w[j] - w_j).abs();
            d_w_max = fmax(d_w_max, d_w_j);
            w_max = fmax(w_max, w[j].abs());
        }
        if w_max == zero || d_w_max / w_max <= d_w_tol || n_iter == options.max_iter - 1 {
            (gap, dual_norm_xta) =
                gap_enet(&columns, w, alpha, beta, y, &r, &mut xta, options.positive);
            if gap <= tol {
                converged = true;
                break;
            }
            if do_screening {
                screen(
                    &columns,
                    &norm2_cols,
                    w,
                    &mut r,
                    &xta,
                    alpha,
                    beta,
                    gap,
                    dual_norm_xta,
                    &mut active,
                    &mut excluded,
                    false,
                );
            }
        }
        n_iter += 1;
    }
    if !converged {
        // The for loop of Cython ends with n_iter == max_iter - 1.
        n_iter = options.max_iter.saturating_sub(1);
        let mut message = format!(
            "{MESSAGE_CONV} Duality gap: {}, tolerance: {}",
            format_exp(gap.as_f64(), 6),
            format_exp(tol.as_f64(), 3)
        );
        if alpha.as_f64() < f64::EPSILON {
            message.push('\n');
            message.push_str(MESSAGE_RIDGE);
        }
        warn(Warning::Convergence { message });
    }
    EnetResult {
        gap,
        tol,
        n_iter: n_iter + 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rand_r_follows_scikit_learn() {
        // our_rand_r from seed 1, computed by hand with the xorshift steps.
        let mut seed = 1;
        let first = our_rand_r(&mut seed);
        let mut expected: u32 = 1;
        expected ^= expected << 13;
        expected ^= expected >> 17;
        expected ^= expected << 5;
        assert_eq!(first, expected % (RAND_R_MAX + 1));
        let mut zero = 0;
        assert_eq!(our_rand_r(&mut zero), first);
    }

    #[test]
    fn signs_and_maxima() {
        assert_eq!(fsign(0.0_f64), 0.0);
        assert_eq!(fsign(-3.0_f64), -1.0);
        assert_eq!(fsign(2.0_f32), 1.0);
        assert_eq!(fmax(1.0, 2.0), 2.0);
        assert_eq!(fmax(f64::NAN, 2.0), 2.0);
    }
}
