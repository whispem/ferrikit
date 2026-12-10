//! Dense linear algebra: singular value decomposition and least squares.
//!
//! Decompositions come from `faer`, a pure Rust library. Least squares
//! solutions are the minimum-norm solutions of `scipy.linalg.lstsq` with the
//! default `gelsd` driver; values agree with LAPACK within rounding, not bit
//! for bit.

use faer::Side;
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer_ext::{IntoFaer, IntoNdarray};
use ferrikit_core::{Error, Result, Warning, pyfmt, warn};
use ndarray::{Array1, Array2, ArrayView2, Axis};

/// Thin singular value decomposition `a = u * diag(s) * vt`.
#[derive(Debug, Clone, PartialEq)]
pub struct Svd {
    /// Left singular vectors, of shape `(m, k)` with `k = min(m, n)`.
    pub u: Array2<f64>,
    /// Singular values in decreasing order, of length `k`.
    pub s: Array1<f64>,
    /// Right singular vectors, of shape `(k, n)`.
    pub vt: Array2<f64>,
}

/// Thin singular value decomposition of `a`, as
/// `scipy.linalg.svd(a, full_matrices=False)`.
///
/// Singular vectors are defined up to a sign, and up to a rotation for
/// repeated singular values.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] when `a` has a non-finite value and
/// [`Error::LinAlg`] when the decomposition does not converge.
pub fn svd(a: ArrayView2<'_, f64>) -> Result<Svd> {
    thin_svd(a, "SVD did not converge")
}

/// Thin decomposition, with the message of the SciPy function that fails
/// to converge.
fn thin_svd(a: ArrayView2<'_, f64>, failure: &str) -> Result<Svd> {
    check_finite(a)?;
    let decomposition = a
        .into_faer()
        .thin_svd()
        .map_err(|_| Error::lin_alg(failure))?;
    let u = decomposition.U().into_ndarray().to_owned();
    let s = Array1::from_iter(decomposition.S().column_vector().iter().copied());
    let vt = decomposition.V().into_ndarray().t().to_owned();
    Ok(Svd { u, s, vt })
}

fn check_finite(a: ArrayView2<'_, f64>) -> Result<()> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid_input("array must not contain infs or NaNs"));
    }
    Ok(())
}

/// Result of [`lstsq`].
#[derive(Debug, Clone, PartialEq)]
pub struct Lstsq {
    /// Minimum-norm solution, of shape `(n, n_rhs)`.
    pub solution: Array2<f64>,
    /// Effective rank of `a`.
    pub rank: usize,
    /// Singular values of `a` in decreasing order.
    pub singular_values: Array1<f64>,
}

/// Minimum-norm least squares solution of `a x = b`, as
/// `scipy.linalg.lstsq(a, b, cond=cond)` with the `gelsd` driver.
///
/// Singular values at most `cond` times the largest one are treated as zero.
/// `None` uses the machine precision, as SciPy does.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] when the numbers of rows differ or when an
/// input has a non-finite value, and [`Error::LinAlg`] when the
/// decomposition does not converge.
pub fn lstsq(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>, cond: Option<f64>) -> Result<Lstsq> {
    let (m, n) = a.dim();
    if b.nrows() != m {
        return Err(Error::invalid_input(format!(
            "Shape mismatch: a and b must have the same number of rows ({m} != {}).",
            b.nrows()
        )));
    }
    check_finite(b)?;
    let n_rhs = b.ncols();
    if m == 0 || n == 0 {
        return Ok(Lstsq {
            solution: Array2::zeros((n, n_rhs)),
            rank: 0,
            singular_values: Array1::zeros(m.min(n)),
        });
    }
    let Svd { u, s, vt } = thin_svd(a, "SVD did not converge in Linear Least Squares")?;
    let threshold = cond.unwrap_or(f64::EPSILON) * s[0];
    let rank = s.iter().take_while(|&&value| value > threshold).count();
    // x = V diag(1 / s) U^T b over the first `rank` singular triplets.
    let mut projected = u.t().dot(&b);
    for (i, mut row) in projected.axis_iter_mut(Axis(0)).enumerate() {
        if i < rank {
            row.mapv_inplace(|x| x / s[i]);
        } else {
            row.fill(0.0);
        }
    }
    let solution = vt.t().dot(&projected);
    Ok(Lstsq {
        solution,
        rank,
        singular_values: s,
    })
}

/// Solution of `a x = b` for a symmetric positive definite `a`, as
/// `scipy.linalg.solve(a, b, assume_a="pos")`.
///
/// Returns `Ok(None)` when the Cholesky factorization fails because `a` is
/// not positive definite, where SciPy raises `LinAlgError`: callers choose
/// their fallback. Only the lower triangle of `a` is read.
///
/// Emits a [`Warning::LinAlg`] when the reciprocal condition number in the
/// 1-norm is below the machine precision, as SciPy does. SciPy prints the
/// LAPACK `pocon` estimate of it; ferrikit prints the exact value, computed
/// from the inverse, so the number in the message may differ.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] when the shapes do not match or an input
/// has a non-finite value.
pub fn solve_positive_definite(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
) -> Result<Option<Array2<f64>>> {
    check_finite(a)?;
    check_finite(b)?;
    let n = a.nrows();
    if a.ncols() != n || b.nrows() != n {
        return Err(Error::invalid_input(format!(
            "incompatible shapes: a1.shape=({n}, {}) and b1.shape=({}, {})",
            a.ncols(),
            b.nrows(),
            b.ncols()
        )));
    }
    if n == 0 || b.ncols() == 0 {
        return Ok(Some(Array2::zeros(b.dim())));
    }
    let Ok(factor) = a.into_faer().llt(Side::Lower) else {
        return Ok(None);
    };
    let anorm = symmetric_norm1(a);
    let ainvnorm = symmetric_norm1(factor.inverse().as_ref().into_ndarray());
    let rcond = 1.0 / (anorm * ainvnorm);
    if rcond.is_nan() || rcond < f64::EPSILON {
        warn(Warning::LinAlg {
            message: format!(
                "An ill-conditioned matrix detected: slice 0 has rcond = {}.",
                pyfmt::format_float(rcond)
            ),
        });
    }
    let solution = factor.solve(b.into_faer());
    Ok(Some(solution.as_ref().into_ndarray().to_owned()))
}

/// 1-norm of the symmetric matrix whose lower triangle is stored in `a`.
fn symmetric_norm1(a: ArrayView2<'_, f64>) -> f64 {
    let n = a.nrows();
    (0..n)
        .map(|j| {
            (0..n)
                .map(|i| if i >= j { a[[i, j]] } else { a[[j, i]] }.abs())
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn assert_close(a: &Array2<f64>, b: &Array2<f64>, tol: f64) {
        assert_eq!(a.dim(), b.dim());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol, "{x} != {y}");
        }
    }

    #[test]
    fn decomposition_reconstructs_the_matrix() {
        for a in [
            array![[3.0, 1.0], [1.0, 3.0], [0.5, -2.0]],
            array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        ] {
            let Svd { u, s, vt } = svd(a.view()).unwrap();
            let rebuilt = (&u * &s).dot(&vt);
            assert_close(&rebuilt, &a, 1e-14);
            assert!(s.windows(2).into_iter().all(|w| w[0] >= w[1]));
            let k = s.len();
            assert_close(&u.t().dot(&u), &Array2::eye(k), 1e-14);
            assert_close(&vt.dot(&vt.t()), &Array2::eye(k), 1e-14);
        }
    }

    #[test]
    fn views_of_any_layout_are_decomposed() {
        let a = array![[3.0, 1.0, 0.5], [1.0, 3.0, -2.0]];
        let transposed = svd(a.t()).unwrap();
        let owned = svd(a.t().to_owned().view()).unwrap();
        assert_eq!(transposed.s, owned.s);
    }

    #[test]
    fn conversion_to_faer_does_not_copy() {
        let a = array![[3.0, 1.0, 0.5], [1.0, 3.0, -2.0]];
        // Standard layout, then Fortran layout through the transposed view.
        assert_eq!(a.view().into_faer().as_ptr(), a.as_ptr());
        assert_eq!(a.t().into_faer().as_ptr(), a.as_ptr());
    }

    #[test]
    fn rank_deficient_systems_have_the_minimum_norm_solution() {
        let a = array![[1.0, 1.0], [1.0, 1.0]];
        let b = array![[2.0], [2.0]];
        let result = lstsq(a.view(), b.view(), None).unwrap();
        assert_eq!(result.rank, 1);
        assert_close(&result.solution, &array![[1.0], [1.0]], 1e-15);
    }

    #[test]
    fn zero_matrix_has_rank_zero() {
        let a = Array2::<f64>::zeros((3, 2));
        let b = array![[1.0], [2.0], [3.0]];
        let result = lstsq(a.view(), b.view(), Some(1e-6)).unwrap();
        assert_eq!(result.rank, 0);
        assert_eq!(result.solution, Array2::zeros((2, 1)));
        assert_eq!(result.singular_values, Array1::zeros(2));
    }

    #[test]
    fn positive_definite_systems_are_solved() {
        let a = array![[4.0, 1.0], [1.0, 3.0]];
        let b = array![[1.0], [2.0]];
        let x = solve_positive_definite(a.view(), b.view())
            .unwrap()
            .unwrap();
        assert_close(&a.dot(&x), &b, 1e-15);
    }

    #[test]
    fn indefinite_systems_report_the_failure() {
        let a = array![[1.0, 2.0], [2.0, 1.0]];
        let b = array![[1.0], [2.0]];
        assert_eq!(solve_positive_definite(a.view(), b.view()), Ok(None));
    }

    #[test]
    fn ill_conditioned_systems_warn() {
        let a = array![[1.0, 0.0], [0.0, 1e-20]];
        let b = array![[1.0], [1.0]];
        let (result, warnings) =
            ferrikit_core::capture_warnings(|| solve_positive_definite(a.view(), b.view()));
        assert!(result.unwrap().is_some());
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].to_string(),
            "An ill-conditioned matrix detected: slice 0 has rcond = 1e-20."
        );
    }

    #[test]
    fn non_finite_input_is_rejected() {
        let a = array![[f64::NAN]];
        assert!(svd(a.view()).is_err());
        let b = array![[f64::INFINITY]];
        assert!(lstsq(array![[1.0]].view(), b.view(), None).is_err());
    }
}
