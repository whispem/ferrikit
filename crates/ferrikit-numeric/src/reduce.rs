//! Reductions in the order NumPy computes them.
//!
//! The license of NumPy is reproduced in `THIRD_PARTY_LICENSES` at the root
//! of the repository.

use ferrikit_core::Float;

/// Number of values below which NumPy sums sequentially.
const UNROLL: usize = 8;
/// Largest block NumPy sums without splitting, `PW_BLOCKSIZE`.
const BLOCK: usize = 128;

/// Sum of `values` in their own precision, as `numpy.sum` of a contiguous
/// array: pairwise summation over blocks of 128 values, each summed with
/// eight accumulators.
pub fn pairwise_sum<F: Float>(values: &[F]) -> F {
    let n = values.len();
    if n < UNROLL {
        let mut sum = F::zero();
        for &value in values {
            sum = sum + value;
        }
        sum
    } else if n <= BLOCK {
        let mut r = [F::zero(); UNROLL];
        r.copy_from_slice(&values[..UNROLL]);
        let end = n - n % UNROLL;
        let mut i = UNROLL;
        while i < end {
            for (j, accumulator) in r.iter_mut().enumerate() {
                *accumulator = *accumulator + values[i + j];
            }
            i += UNROLL;
        }
        let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &value in &values[end..] {
            sum = sum + value;
        }
        sum
    } else {
        let mut half = n / 2;
        half -= half % UNROLL;
        pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_sums_are_sequential() {
        assert_eq!(pairwise_sum::<f64>(&[]), 0.0);
        assert_eq!(pairwise_sum(&[1e16, 1.0, -1e16]), 0.0);
    }

    #[test]
    fn blocks_use_eight_accumulators() {
        // Sequentially, each 1e16 + 1.0 rounds back to 1e16 and the sum is 0.
        let mut values = vec![0.0; 16];
        values[0] = 1e16;
        values[8] = -1e16;
        for value in &mut values[1..8] {
            *value = 1.0;
        }
        assert_eq!(pairwise_sum(&values), 7.0);
    }
}
