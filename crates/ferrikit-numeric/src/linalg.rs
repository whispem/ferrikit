//! Dense linear algebra: singular value decomposition and least squares.
//!
//! Decompositions come from `faer`, a pure Rust library. Least squares
//! solutions are the minimum-norm solutions of `scipy.linalg.lstsq` with the
//! default `gelsd` driver; values agree with LAPACK within rounding, not bit
//! for bit.

use faer_ext::{IntoFaer, IntoNdarray};
use ferrikit_core::{Error, Result};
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
/// Returns [`Error::InvalidInput`] when `a` has a non-finite value or when
/// the decomposition does not converge.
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
        .map_err(|_| Error::invalid_input(failure))?;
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
/// Returns [`Error::InvalidInput`] when the numbers of rows differ, when an
/// input has a non-finite value or when the decomposition does not converge.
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
    fn non_finite_input_is_rejected() {
        let a = array![[f64::NAN]];
        assert!(svd(a.view()).is_err());
        let b = array![[f64::INFINITY]];
        assert!(lstsq(array![[1.0]].view(), b.view(), None).is_err());
    }
}
