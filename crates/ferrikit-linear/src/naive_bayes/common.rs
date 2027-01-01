//! Computations shared by the naive Bayes classifiers.

use ferrikit_core::Float;
use ferrikit_numeric::reduce::pairwise_sum;
use ndarray::Array2;

/// Sums of the columns of a C-ordered matrix, as `numpy.sum(axis=0)`:
/// sequential down each column, or pairwise for a single column, which
/// NumPy reads as one contiguous run.
pub(crate) fn column_sums<F: Float>(a: &Array2<F>) -> Vec<F> {
    if a.ncols() == 1 {
        let column: Vec<F> = a.column(0).to_vec();
        return vec![pairwise_sum(&column)];
    }
    let mut sums = vec![F::zero(); a.ncols()];
    for row in a.rows() {
        for (sum, value) in sums.iter_mut().zip(row) {
            *sum = *sum + *value;
        }
    }
    sums
}

/// `jll - _logsumexp(jll, axis=1)`, row by row.
pub(crate) fn log_proba<G: Float>(jll: &Array2<G>) -> Array2<G> {
    let mut out = jll.clone();
    for mut row in out.rows_mut() {
        let max = row
            .iter()
            .copied()
            .fold(G::neg_infinity(), |a: G, b| if b > a { b } else { a });
        let m = G::from_f64(row.iter().filter(|v| **v == max).count() as f64);
        let shift = if max.is_finite() { max } else { G::zero() };
        let exps: Vec<G> = row
            .iter()
            .map(|v| {
                if *v == max {
                    G::zero()
                } else {
                    (*v - shift).exp()
                }
            })
            .collect();
        let mut s = pairwise_sum(&exps);
        if s != G::zero() {
            s = s / m;
        }
        let lse = s.ln_1p() + m.ln() + max;
        row.mapv_inplace(|v| v - lse);
    }
    out
}

/// `numpy.argmax` of each row: the first largest value, or the first NaN.
pub(crate) fn argmax_rows(values: &Array2<f64>) -> Vec<usize> {
    values
        .rows()
        .into_iter()
        .map(|row| {
            let mut best = 0;
            for (j, v) in row.iter().enumerate() {
                if v.is_nan() {
                    return j;
                }
                if *v > row[best] {
                    best = j;
                }
            }
            best
        })
        .collect()
}
