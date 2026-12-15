//! Non-negative least squares, as `scipy.optimize.nnls`.
//!
//! [`nnls`] ports the Lawson-Hanson active set algorithm of SciPy 1.18.1
//! (`scipy/optimize/src/nnls.c`), with the LAPACK routines it calls
//! (`dlarfgp`, `dlarf` and `dlartgp`) written after the reference LAPACK.
//! The active set follows the same path as SciPy; values agree within
//! rounding, not bit for bit, because BLAS kernels sum in a CPU-dependent
//! order.
//!
//! The licenses of SciPy and LAPACK are reproduced in
//! `THIRD_PARTY_LICENSES` at the root of the repository.

use ferrikit_core::{Error, Result};
use ndarray::{Array1, ArrayView1, ArrayView2};

/// Result of [`nnls`].
#[derive(Debug, Clone, PartialEq)]
pub struct Nnls {
    /// Solution, with non-negative values.
    pub x: Array1<f64>,
    /// Euclidean norm of the residual `a x - b`.
    pub rnorm: f64,
}

/// Non-negative least squares: `argmin ||a x - b||` subject to `x >= 0`, as
/// `scipy.optimize.nnls(a, b, maxiter=maxiter)`.
///
/// `None` or zero for `maxiter` means `3 * n`, as SciPy.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] when an input has a non-finite value or
/// the dimensions differ, and [`Error::Runtime`] when the iteration limit
/// is reached.
pub fn nnls(
    a: ArrayView2<'_, f64>,
    b: ArrayView1<'_, f64>,
    maxiter: Option<usize>,
) -> Result<Nnls> {
    if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Err(Error::invalid_input("array must not contain infs or NaNs"));
    }
    let (m, n) = a.dim();
    if m != b.len() {
        return Err(Error::invalid_input(format!(
            "Incompatible dimensions. The first dimension of A is {m}, while the shape \
             of b is ({},)",
            b.len()
        )));
    }
    if n == 0 {
        return Ok(Nnls {
            x: Array1::zeros(0),
            rnorm: dnrm2(&b.to_vec()),
        });
    }
    let maxiter = match maxiter {
        None | Some(0) => 3 * n,
        Some(maxiter) => maxiter,
    };
    // Column-major copies, as the C code works in place on Fortran arrays.
    let mut columns = vec![0.0; m * n];
    for ((i, j), value) in a.indexed_iter() {
        columns[i + j * m] = *value;
    }
    let mut rhs = b.to_vec();
    let mut x = vec![0.0; n];
    let outcome = lawson_hanson(m, n, &mut columns, &mut rhs, &mut x, maxiter);
    match outcome {
        Outcome::IterationLimit => Err(Error::runtime("Maximum number of iterations reached.")),
        Outcome::Solved { rnorm } => Ok(Nnls {
            x: Array1::from(x),
            rnorm,
        }),
    }
}

enum Outcome {
    Solved { rnorm: f64 },
    IterationLimit,
}

/// `__nnls` of SciPy, on a column-major `a` of shape `(m, n)`, both
/// overwritten.
fn lawson_hanson(
    m: usize,
    n: usize,
    a: &mut [f64],
    b: &mut [f64],
    x: &mut [f64],
    maxiter: usize,
) -> Outcome {
    if m == 0 {
        return Outcome::Solved { rnorm: 0.0 };
    }
    let mut w = vec![0.0; n];
    let mut zz = vec![0.0; m];
    let mut indices: Vec<usize> = (0..n).collect();
    let mut indz = 0;
    let mut iteration = 0;
    let mut jj = 0;
    let mut pivot;
    let mut tau = 0.0;

    'outer: while indz < m.min(n) {
        // Dual vector of the columns in set Z.
        for &j in &indices[indz..] {
            w[j] = ddot(&a[indz + j * m..(j + 1) * m], &b[indz..m]);
        }

        // Next linearly independent column with the largest dual value.
        let (iz, j) = loop {
            let mut wmax = 0.0;
            let mut izmax = 0;
            for (k, &j) in indices.iter().enumerate().skip(indz) {
                if w[j] > wmax {
                    wmax = w[j];
                    izmax = k;
                }
            }
            if wmax <= 0.0 {
                break 'outer;
            }
            let iz = izmax;
            let j = indices[iz];

            pivot = a[indz + j * m];
            dlarfgp(&mut pivot, &mut a[indz + 1 + j * m..(j + 1) * m], &mut tau);
            let unorm = dnrm2(&a[j * m..j * m + indz]);
            let spacing = if unorm > 0.0 {
                unorm.next_up() - unorm
            } else {
                0.0
            };
            if pivot.abs() > 100.0 * spacing {
                zz.copy_from_slice(b);
                let pivot2 = a[indz + j * m];
                a[indz + j * m] = 1.0;
                dlarf(&a[indz + j * m..(j + 1) * m], tau, &mut zz[indz..m]);
                let ztest = zz[indz] / pivot;
                if ztest > 0.0 {
                    break (iz, j);
                }
                a[indz + j * m] = pivot2;
            }
            w[j] = 0.0;
        };

        // Move j from set Z to set P.
        b.copy_from_slice(&zz);
        indices[iz] = indices[indz];
        indices[indz] = j;
        indz += 1;
        for &column in &indices[indz..n] {
            let (v, c) = two_columns(a, m, j, column, indz - 1);
            dlarf(v, tau, c);
        }
        a[indz - 1 + j * m] = pivot;
        for value in &mut a[j * m + indz..(j + 1) * m] {
            *value = 0.0;
        }
        w[j] = 0.0;

        solve_triangular(a, m, &indices, indz, &mut zz, &mut jj);

        // Inner loop.
        loop {
            iteration += 1;
            if iteration >= maxiter {
                return Outcome::IterationLimit;
            }
            let mut alpha = 2.0;
            for ip in 0..indz {
                let k = indices[ip];
                if zz[ip] <= 0.0 {
                    let t = -x[k] / (zz[ip] - x[k]);
                    if alpha > t {
                        alpha = t;
                        jj = ip;
                    }
                }
            }
            if alpha == 2.0 {
                break;
            }
            for ip in 0..indz {
                let k = indices[ip];
                x[k] += alpha * (zz[ip] - x[k]);
            }

            // Move coefficient i from set P to set Z.
            let mut i = indices[jj];
            loop {
                x[i] = 0.0;
                if jj != indz - 1 {
                    jj += 1;
                    for j in jj..indz {
                        let ii = indices[j];
                        indices[j - 1] = ii;
                        let (cc, ss, r) = dlartgp(a[j - 1 + ii * m], a[j + ii * m]);
                        a[j - 1 + ii * m] = r;
                        a[j + ii * m] = 0.0;
                        for k in 0..n {
                            if k != ii {
                                let tmp = a[j - 1 + k * m];
                                a[j - 1 + k * m] = cc * tmp + ss * a[j + k * m];
                                a[j + k * m] = -ss * tmp + cc * a[j + k * m];
                            }
                        }
                        let tmp = b[j - 1];
                        b[j - 1] = cc * tmp + ss * b[j];
                        b[j] = -ss * tmp + cc * b[j];
                    }
                }
                indz -= 1;
                indices[indz] = i;

                // Coefficients of set P made non-positive by rounding move to
                // set Z too. The C code emulates a Python for-else here; an
                // empty set P counts as feasible, as the for-else does.
                match (0..indz).find(|&p| x[indices[p]] <= 0.0) {
                    None => break,
                    Some(p) => {
                        jj = p;
                        i = indices[p];
                    }
                }
            }

            zz.copy_from_slice(b);
            solve_triangular(a, m, &indices, indz, &mut zz, &mut jj);
        }

        for k in 0..indz {
            x[indices[k]] = zz[k];
        }
    }

    let rnorm = if indz < m { dnrm2(&b[indz..m]) } else { 0.0 };
    Outcome::Solved { rnorm }
}

/// Back substitution of the permuted triangular system into `zz`. `jj`
/// carries over between iterations, as in the C code.
fn solve_triangular(
    a: &[f64],
    m: usize,
    indices: &[usize],
    indz: usize,
    zz: &mut [f64],
    jj: &mut usize,
) {
    for k in 0..indz {
        let ip = indz - 1 - k;
        if k != 0 {
            for i in 0..=ip {
                zz[i] -= a[i + *jj * m] * zz[ip + 1];
            }
        }
        *jj = indices[ip];
        zz[ip] /= a[ip + *jj * m];
    }
}

/// The reflector vector `a[start.., v_column]` and the target
/// `a[start.., c_column]`, borrowed together.
fn two_columns(
    a: &mut [f64],
    m: usize,
    v_column: usize,
    c_column: usize,
    start: usize,
) -> (&[f64], &mut [f64]) {
    debug_assert_ne!(v_column, c_column);
    if v_column < c_column {
        let (left, right) = a.split_at_mut(c_column * m);
        (
            &left[v_column * m + start..(v_column + 1) * m],
            &mut right[start..m],
        )
    } else {
        let (left, right) = a.split_at_mut(v_column * m);
        (
            &right[start..m],
            &mut left[c_column * m + start..(c_column + 1) * m],
        )
    }
}

fn ddot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// Euclidean norm, scaled when squares could overflow or underflow.
fn dnrm2(x: &[f64]) -> f64 {
    let scale = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    if (1e-150..=1e150).contains(&scale) {
        return x.iter().map(|v| v * v).sum::<f64>().sqrt();
    }
    scale
        * x.iter()
            .map(|v| (v / scale) * (v / scale))
            .sum::<f64>()
            .sqrt()
}

/// `dlapy2`: `sqrt(x^2 + y^2)` without destructive overflow.
fn dlapy2(x: f64, y: f64) -> f64 {
    let (xabs, yabs) = (x.abs(), y.abs());
    let w = xabs.max(yabs);
    let z = xabs.min(yabs);
    if z == 0.0 || w > f64::MAX {
        w
    } else {
        w * (1.0 + (z / w) * (z / w)).sqrt()
    }
}

/// Machine precision `dlamch('P')`: epsilon times the base.
const PRECISION: f64 = f64::EPSILON;
/// `dlamch('S') / dlamch('E')`.
const SMLNUM: f64 = f64::MIN_POSITIVE / (f64::EPSILON * 0.5);

fn scale(x: &mut [f64], factor: f64) {
    for value in x {
        *value *= factor;
    }
}

/// `dlarfgp`: elementary reflector `H` with `H (alpha, x) = (beta, 0)` and
/// `beta >= 0`. `alpha` becomes `beta`, `x` becomes the reflector vector.
fn dlarfgp(alpha: &mut f64, x: &mut [f64], tau: &mut f64) {
    let mut xnorm = dnrm2(x);
    if xnorm <= PRECISION * alpha.abs() {
        if *alpha >= 0.0 {
            *tau = 0.0;
        } else {
            *tau = 2.0;
            x.fill(0.0);
            *alpha = -*alpha;
        }
        return;
    }
    let mut beta = dlapy2(*alpha, xnorm).copysign(*alpha);
    let mut knt: i32 = 0;
    let bignum = 1.0 / SMLNUM;
    if beta.abs() < SMLNUM {
        loop {
            knt += 1;
            scale(x, bignum);
            beta *= bignum;
            *alpha *= bignum;
            if !(beta.abs() < SMLNUM && knt < 20) {
                break;
            }
        }
        xnorm = dnrm2(x);
        beta = dlapy2(*alpha, xnorm).copysign(*alpha);
    } else if beta.abs() > 0.5 * f64::MAX {
        knt = -1;
        scale(x, SMLNUM);
        *alpha *= SMLNUM;
        xnorm = dnrm2(x);
        beta = dlapy2(*alpha, xnorm).copysign(*alpha);
    }
    let savealpha = *alpha;
    *alpha += beta;
    if beta < 0.0 {
        beta = -beta;
        *tau = -*alpha / beta;
    } else {
        *alpha = xnorm * (xnorm / *alpha);
        *tau = *alpha / beta;
        *alpha = -*alpha;
    }
    if tau.abs() <= SMLNUM {
        if savealpha >= 0.0 {
            *tau = 0.0;
        } else {
            *tau = 2.0;
            x.fill(0.0);
            beta = -savealpha;
        }
    } else if alpha.abs() < SMLNUM {
        scale(x, 1.0 / SMLNUM);
        scale(x, SMLNUM / *alpha);
    } else {
        scale(x, 1.0 / *alpha);
    }
    for _ in 0..knt.max(0) {
        beta *= SMLNUM;
    }
    if knt < 0 {
        beta *= bignum;
    }
    *alpha = beta;
}

/// `dlarf` from the left on one column: `c = (I - tau v v^T) c`.
fn dlarf(v: &[f64], tau: f64, c: &mut [f64]) {
    if tau == 0.0 {
        return;
    }
    let lastv = v
        .iter()
        .rposition(|&value| value != 0.0)
        .map_or(0, |i| i + 1);
    if lastv == 0 || c[..lastv].iter().all(|&value| value == 0.0) {
        return;
    }
    let work = ddot(&c[..lastv], &v[..lastv]);
    let temp = -tau * work;
    for (ci, vi) in c[..lastv].iter_mut().zip(&v[..lastv]) {
        *ci += vi * temp;
    }
}

/// `base ** int(log(safmin / eps) / log(base) / 2)` of `dlartgp`: 2^-484,
/// with `safmin = 2^-1022` and `eps = 2^-53`.
const SAFMN2: f64 = f64::from_bits(539 << 52);
const SAFMX2: f64 = 1.0 / SAFMN2;

/// `dlartgp`: plane rotation with a non-negative `r`. Returns `(cs, sn, r)`.
fn dlartgp(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        return (1.0_f64.copysign(f), 0.0, f.abs());
    }
    if f == 0.0 {
        return (0.0, 1.0_f64.copysign(g), g.abs());
    }
    let (mut f1, mut g1) = (f, g);
    let mut scale = f1.abs().max(g1.abs());
    let (mut cs, mut sn, mut r);
    if scale >= SAFMX2 {
        let mut count = 0;
        loop {
            count += 1;
            f1 *= SAFMN2;
            g1 *= SAFMN2;
            scale = f1.abs().max(g1.abs());
            if !(scale >= SAFMX2 && count < 20) {
                break;
            }
        }
        r = (f1 * f1 + g1 * g1).sqrt();
        cs = f1 / r;
        sn = g1 / r;
        for _ in 0..count {
            r *= SAFMX2;
        }
    } else if scale <= SAFMN2 {
        let mut count = 0;
        loop {
            count += 1;
            f1 *= SAFMX2;
            g1 *= SAFMX2;
            scale = f1.abs().max(g1.abs());
            if scale > SAFMN2 {
                break;
            }
        }
        r = (f1 * f1 + g1 * g1).sqrt();
        cs = f1 / r;
        sn = g1 / r;
        for _ in 0..count {
            r *= SAFMN2;
        }
    } else {
        r = (f1 * f1 + g1 * g1).sqrt();
        cs = f1 / r;
        sn = g1 / r;
    }
    if r < 0.0 {
        cs = -cs;
        sn = -sn;
        r = -r;
    }
    (cs, sn, r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn unconstrained_optimum_is_returned_when_feasible() {
        let a = array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let b = array![1.0, 2.0, 3.0];
        let result = nnls(a.view(), b.view(), None).unwrap();
        assert!((result.x[0] - 1.0).abs() < 1e-14 && (result.x[1] - 2.0).abs() < 1e-14);
        assert!(result.rnorm < 1e-14);
    }

    #[test]
    fn negative_directions_are_clamped_to_zero() {
        let a = array![[1.0, 0.0], [0.0, 1.0]];
        let b = array![-1.0, 2.0];
        let result = nnls(a.view(), b.view(), None).unwrap();
        assert_eq!(result.x[0], 0.0);
        assert!((result.x[1] - 2.0).abs() < 1e-15);
        assert!((result.rnorm - 1.0).abs() < 1e-15);
    }

    #[test]
    fn reflector_maps_onto_the_first_axis() {
        let mut alpha = -3.0;
        let mut x = [4.0];
        let mut tau = 0.0;
        let original = [-3.0, 4.0];
        dlarfgp(&mut alpha, &mut x, &mut tau);
        assert!((alpha - 5.0).abs() < 1e-15);
        // H (alpha, x) with v = (1, x).
        let v = [1.0, x[0]];
        let mut c = original;
        dlarf(&v, tau, &mut c);
        assert!((c[0] - 5.0).abs() < 1e-14 && c[1].abs() < 1e-14);
    }

    #[test]
    fn rotation_has_a_non_negative_radius() {
        let (cs, sn, r) = dlartgp(-3.0, -4.0);
        assert!((r - 5.0).abs() < 1e-15);
        assert!((cs * -3.0 + sn * -4.0 - r).abs() < 1e-15);
        assert_eq!(dlartgp(-2.0, 0.0), (-1.0, 0.0, 2.0));
    }

    #[test]
    fn constants_follow_dlamch() {
        assert_eq!(SMLNUM, 2.0_f64.powi(-969));
        assert_eq!(SAFMN2, 2.0_f64.powi(-484));
    }

    #[test]
    fn errors_follow_scipy() {
        let a = array![[1.0], [2.0]];
        assert_eq!(
            nnls(a.view(), array![1.0].view(), None)
                .unwrap_err()
                .to_string(),
            "Incompatible dimensions. The first dimension of A is 2, while the shape of b \
             is (1,)"
        );
        let error = nnls(a.view(), array![f64::NAN, 1.0].view(), None).unwrap_err();
        assert_eq!(error.to_string(), "array must not contain infs or NaNs");
    }
}
