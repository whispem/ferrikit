//! NumPy-compatible random numbers.
//!
//! scikit-learn draws random numbers with the legacy `numpy.random.RandomState`
//! class. Its stream is frozen by NumPy (NEP 19), so ferrikit reproduces it:
//! with the same seed and the same sequence of calls, [`RandomState`] returns
//! the same values as NumPy. The algorithms follow `numpy/random/mtrand.pyx`,
//! `numpy/random/src/mt19937` and `numpy/random/src/legacy` of NumPy 2.5.5.
//! The licenses of NumPy, `numpy.random` and its MT19937 are reproduced in
//! `THIRD_PARTY_LICENSES` at the root of the repository.

use std::sync::{Arc, Mutex, OnceLock};

use ndarray::{ArrayD, IxDyn};

use crate::error::{Error, Result};
use crate::params::ParamValue;

const STATE_LEN: usize = 624;
const SHIFT: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;
const MAX_SEED: i64 = 0xffff_ffff;

/// Mersenne Twister MT19937 with the seeding of NumPy's legacy
/// `RandomState`.
#[derive(Clone, PartialEq, Eq)]
struct Mt19937 {
    key: [u32; STATE_LEN],
    pos: usize,
}

impl Mt19937 {
    /// `mt19937_seed`: Knuth's initialisation from one 32-bit seed.
    fn from_seed(seed: u32) -> Self {
        let mut key = [0_u32; STATE_LEN];
        key[0] = seed;
        for i in 1..STATE_LEN {
            let previous = key[i - 1];
            key[i] = 1_812_433_253_u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            key,
            pos: STATE_LEN,
        }
    }

    /// `mt19937_init_by_array`.
    fn from_key(init_key: &[u32]) -> Self {
        let mut state = Self::from_seed(19_650_218);
        let mt = &mut state.key;
        let (mut i, mut j) = (1_usize, 0_usize);
        for _ in 0..STATE_LEN.max(init_key.len()) {
            let previous = mt[i - 1];
            mt[i] = (mt[i] ^ (previous ^ (previous >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(init_key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= STATE_LEN {
                mt[0] = mt[STATE_LEN - 1];
                i = 1;
            }
            if j >= init_key.len() {
                j = 0;
            }
        }
        for _ in 0..STATE_LEN - 1 {
            let previous = mt[i - 1];
            mt[i] = (mt[i] ^ (previous ^ (previous >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= STATE_LEN {
                mt[0] = mt[STATE_LEN - 1];
                i = 1;
            }
        }
        mt[0] = 0x8000_0000;
        state
    }

    fn generate(&mut self) {
        let twist = |upper: u32, lower: u32, far: u32| {
            let y = (upper & UPPER_MASK) | (lower & LOWER_MASK);
            far ^ (y >> 1) ^ (0_u32.wrapping_sub(y & 1) & MATRIX_A)
        };
        for i in 0..STATE_LEN {
            let next = self.key[(i + 1) % STATE_LEN];
            let far = self.key[(i + SHIFT) % STATE_LEN];
            self.key[i] = twist(self.key[i], next, far);
        }
        self.pos = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.pos == STATE_LEN {
            self.generate();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn next_u64(&mut self) -> u64 {
        let high = u64::from(self.next_u32());
        (high << 32) | u64::from(self.next_u32())
    }

    fn next_double(&mut self) -> f64 {
        let a = self.next_u32() >> 5;
        let b = self.next_u32() >> 6;
        (f64::from(a) * 67_108_864.0 + f64::from(b)) / 9_007_199_254_740_992.0
    }
}

/// The legacy NumPy random generator, as `numpy.random.RandomState`.
///
/// Every method consumes the underlying stream exactly as NumPy does, so a
/// sequence of calls with a given seed reproduces NumPy's values. Methods
/// that return arrays fill them in row-major order, as NumPy does.
#[derive(Clone, PartialEq)]
pub struct RandomState {
    mt: Mt19937,
    gauss: Option<f64>,
}

impl std::fmt::Debug for RandomState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RandomState(MT19937)")
    }
}

fn seed_error() -> Error {
    Error::invalid_input("Seed must be between 0 and 2**32 - 1")
}

fn shape_size(shape: &[usize]) -> usize {
    shape.iter().product()
}

impl RandomState {
    /// Seeds with an integer, as `RandomState(seed)`. The seed must be in
    /// `[0, 2**32 - 1]`.
    pub fn new(seed: i64) -> Result<Self> {
        if !(0..=MAX_SEED).contains(&seed) {
            return Err(seed_error());
        }
        Ok(Self {
            mt: Mt19937::from_seed(seed as u32),
            gauss: None,
        })
    }

    /// Seeds with an array of integers, as `RandomState([...])`.
    pub fn from_seed_array(seed: &[i64]) -> Result<Self> {
        if seed.is_empty() {
            return Err(Error::invalid_input("Seed must be non-empty"));
        }
        if seed.iter().any(|value| !(0..=MAX_SEED).contains(value)) {
            return Err(seed_error());
        }
        let key: Vec<u32> = seed.iter().map(|value| *value as u32).collect();
        Ok(Self {
            mt: Mt19937::from_key(&key),
            gauss: None,
        })
    }

    /// Seeds from operating system entropy, as `RandomState()`. The result
    /// is not reproducible.
    pub fn from_entropy() -> Result<Self> {
        let mut bytes = [0_u8; 4 * STATE_LEN];
        getrandom::fill(&mut bytes).map_err(|error| {
            Error::invalid_input(format!("cannot read operating system entropy: {error}"))
        })?;
        let mut key = [0_u32; STATE_LEN];
        for (word, chunk) in key.iter_mut().zip(bytes.chunks_exact(4)) {
            *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        // NumPy sets the most significant bit of the first word, which
        // guarantees a non-zero state.
        key[0] = 0x8000_0000;
        Ok(Self {
            mt: Mt19937 {
                key,
                pos: STATE_LEN,
            },
            gauss: None,
        })
    }

    /// Next raw 32-bit output of MT19937.
    pub fn next_u32(&mut self) -> u32 {
        self.mt.next_u32()
    }

    /// One float in `[0, 1)`, as `random_sample()`, `random()` and
    /// `rand()`.
    pub fn random_sample(&mut self) -> f64 {
        self.mt.next_double()
    }

    /// Floats in `[0, 1)`, as `random_sample(size=shape)` and
    /// `rand(*shape)`.
    pub fn random_sample_array(&mut self, shape: &[usize]) -> ArrayD<f64> {
        self.fill(shape, Self::random_sample)
    }

    /// One standard normal value, as `standard_normal()` and `randn()`,
    /// with the polar method of NumPy's `legacy_gauss`, which produces two
    /// values per draw and keeps the second for the next call.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(value) = self.gauss.take() {
            return value;
        }
        loop {
            let x1 = 2.0 * self.mt.next_double() - 1.0;
            let x2 = 2.0 * self.mt.next_double() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                self.gauss = Some(f * x1);
                return f * x2;
            }
        }
    }

    /// Standard normal values, as `standard_normal(size=shape)` and
    /// `randn(*shape)`.
    pub fn standard_normal_array(&mut self, shape: &[usize]) -> ArrayD<f64> {
        self.fill(shape, Self::standard_normal)
    }

    fn check_scale(scale: f64) -> Result<()> {
        // NumPy rejects any value with the sign bit set, including -0.0.
        if !scale.is_nan() && scale.is_sign_negative() {
            return Err(Error::invalid_input("scale < 0"));
        }
        Ok(())
    }

    /// One normal value, as `normal(loc, scale)`.
    pub fn normal(&mut self, loc: f64, scale: f64) -> Result<f64> {
        Self::check_scale(scale)?;
        Ok(loc + scale * self.standard_normal())
    }

    /// Normal values, as `normal(loc, scale, size=shape)`.
    pub fn normal_array(&mut self, loc: f64, scale: f64, shape: &[usize]) -> Result<ArrayD<f64>> {
        Self::check_scale(scale)?;
        Ok(self.fill(shape, |rs| loc + scale * rs.standard_normal()))
    }

    fn uniform_range(low: f64, high: f64) -> Result<f64> {
        let range = high - low;
        if !range.is_finite() {
            return Err(Error::overflow("Range exceeds valid bounds"));
        }
        Ok(range)
    }

    /// One uniform value in `[low, high)`, as `uniform(low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> Result<f64> {
        let range = Self::uniform_range(low, high)?;
        Ok(low + range * self.mt.next_double())
    }

    /// Uniform values in `[low, high)`, as `uniform(low, high, size=shape)`.
    pub fn uniform_array(&mut self, low: f64, high: f64, shape: &[usize]) -> Result<ArrayD<f64>> {
        let range = Self::uniform_range(low, high)?;
        Ok(self.fill(shape, |rs| low + range * rs.mt.next_double()))
    }

    fn bounds(low: i64, high: i64) -> Result<(u64, u64)> {
        let inclusive_high = i128::from(high) - 1;
        if i128::from(low) > inclusive_high {
            return Err(Error::invalid_input(if low == 0 {
                "high <= 0"
            } else {
                "low >= high"
            }));
        }
        let range = (inclusive_high - i128::from(low)) as u64;
        Ok((low as u64, range))
    }

    /// NumPy's `random_bounded_uint64_fill` with masked rejection, the
    /// method of the legacy `randint`.
    fn bounded(&mut self, offset: u64, range: u64) -> u64 {
        if range == 0 {
            offset
        } else if range <= u64::from(u32::MAX) {
            if range == u64::from(u32::MAX) {
                return offset.wrapping_add(u64::from(self.mt.next_u32()));
            }
            let mask = mask_for(range) as u32;
            loop {
                let value = self.mt.next_u32() & mask;
                if u64::from(value) <= range {
                    return offset.wrapping_add(u64::from(value));
                }
            }
        } else if range == u64::MAX {
            offset.wrapping_add(self.mt.next_u64())
        } else {
            let mask = mask_for(range);
            loop {
                let value = self.mt.next_u64() & mask;
                if value <= range {
                    return offset.wrapping_add(value);
                }
            }
        }
    }

    /// One integer in `[low, high)`, as `randint(low, high)` with the default
    /// `int64` dtype.
    pub fn randint(&mut self, low: i64, high: i64) -> Result<i64> {
        let (offset, range) = Self::bounds(low, high)?;
        Ok(self.bounded(offset, range) as i64)
    }

    /// Integers in `[low, high)`, as `randint(low, high, size=shape)`.
    ///
    /// As in NumPy, an empty shape returns an empty array without checking
    /// the bounds.
    pub fn randint_array(&mut self, low: i64, high: i64, shape: &[usize]) -> Result<ArrayD<i64>> {
        if shape_size(shape) == 0 {
            return Ok(ArrayD::zeros(IxDyn(shape)));
        }
        let (offset, range) = Self::bounds(low, high)?;
        Ok(self.fill(shape, |rs| rs.bounded(offset, range) as i64))
    }

    /// NumPy's `random_interval`: an integer in `[0, max]`.
    fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mask = mask_for(max);
        if max <= u64::from(u32::MAX) {
            loop {
                let value = u64::from(self.mt.next_u32()) & mask;
                if value <= max {
                    return value;
                }
            }
        } else {
            loop {
                let value = self.mt.next_u64() & mask;
                if value <= max {
                    return value;
                }
            }
        }
    }

    /// Shuffles a sequence in place, as `shuffle(x)` on a one-dimensional
    /// array.
    ///
    /// Shuffling the rows of a two-dimensional array in NumPy consumes the
    /// same draws: `x.select(Axis(0), &permutation(n))` gives the same rows.
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.interval(i as u64) as usize;
            values.swap(i, j);
        }
    }

    /// A shuffled `0..n`, as `permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut values: Vec<usize> = (0..n).collect();
        self.shuffle(&mut values);
        values
    }

    /// Random indices into a population of `a` elements, as
    /// `choice(a, size, replace, p)`.
    ///
    /// For an array population, use the indices to select its elements, as
    /// NumPy does internally. `size` of `None` returns a zero-dimensional
    /// array, the scalar of NumPy.
    pub fn choice(
        &mut self,
        a: i64,
        size: Option<&[usize]>,
        replace: bool,
        p: Option<&[f64]>,
    ) -> Result<ArrayD<i64>> {
        let shape: Vec<usize> = size.map(<[usize]>::to_vec).unwrap_or_default();
        let n_samples = shape_size(&shape);
        if a <= 0 && n_samples != 0 {
            return Err(Error::invalid_input(
                "a must be greater than 0 unless no samples are taken",
            ));
        }
        let population = a.max(0) as usize;
        if let Some(p) = p {
            check_probabilities(p, population)?;
        }
        let indices: Vec<i64> = if replace {
            match p {
                Some(p) => {
                    let cdf = normalized_cdf(p);
                    (0..n_samples)
                        .map(|_| {
                            let u = self.random_sample();
                            search_sorted_right(&cdf, u) as i64
                        })
                        .collect()
                }
                None => {
                    if n_samples == 0 {
                        Vec::new()
                    } else {
                        let (offset, range) = Self::bounds(0, a)?;
                        (0..n_samples)
                            .map(|_| self.bounded(offset, range) as i64)
                            .collect()
                    }
                }
            }
        } else {
            if n_samples > population {
                return Err(Error::invalid_input(
                    "Cannot take a larger sample than population when 'replace=False'",
                ));
            }
            match p {
                Some(p) => self.choice_without_replacement(p, n_samples)?,
                None => self.permutation(population)[..n_samples]
                    .iter()
                    .map(|i| *i as i64)
                    .collect(),
            }
        };
        Ok(ArrayD::from_shape_vec(IxDyn(&shape), indices).expect("one index per sample"))
    }

    fn choice_without_replacement(&mut self, p: &[f64], n_samples: usize) -> Result<Vec<i64>> {
        if p.iter().filter(|value| **value > 0.0).count() < n_samples {
            return Err(Error::invalid_input(
                "Fewer non-zero entries in p than size",
            ));
        }
        let mut p = p.to_vec();
        let mut found: Vec<i64> = Vec::with_capacity(n_samples);
        while found.len() < n_samples {
            let draws: Vec<f64> = (0..n_samples - found.len())
                .map(|_| self.random_sample())
                .collect();
            for index in &found {
                p[*index as usize] = 0.0;
            }
            let cdf = normalized_cdf(&p);
            let mut new: Vec<i64> = Vec::new();
            for u in draws {
                let index = search_sorted_right(&cdf, u) as i64;
                // numpy.unique with return_index, then sorted first
                // occurrences: distinct values in order of first appearance.
                if !new.contains(&index) {
                    new.push(index);
                }
            }
            found.extend(new);
        }
        Ok(found)
    }

    /// One binomial value, as `binomial(n, p)`, with the inversion and BTPE
    /// algorithms of NumPy's legacy `RandomState`.
    pub fn binomial(&mut self, n: i64, p: f64) -> Result<i64> {
        check_binomial(n, p)?;
        Ok(self.legacy_binomial(n, p))
    }

    /// Binomial values, as `binomial(n, p, size=shape)`.
    pub fn binomial_array(&mut self, n: i64, p: f64, shape: &[usize]) -> Result<ArrayD<i64>> {
        check_binomial(n, p)?;
        Ok(self.fill(shape, |rs| rs.legacy_binomial(n, p)))
    }

    /// Multinomial counts, as `multinomial(n, pvals, size=shape)`. The
    /// result has shape `shape + [pvals.len()]`; `size` of `None` gives one
    /// draw of shape `[pvals.len()]`.
    pub fn multinomial(
        &mut self,
        n: i64,
        pvals: &[f64],
        size: Option<&[usize]>,
    ) -> Result<ArrayD<i64>> {
        if pvals.iter().any(|p| !(0.0..=1.0).contains(p)) {
            return Err(Error::invalid_input(
                "pvals < 0, pvals > 1 or pvals contains NaNs",
            ));
        }
        let d = pvals.len();
        if d > 0 && kahan_sum(&pvals[..d - 1]) > 1.0 + 1e-12 {
            return Err(Error::invalid_input("sum(pvals[:-1]) > 1.0"));
        }
        let mut shape: Vec<usize> = size.map(<[usize]>::to_vec).unwrap_or_default();
        shape.push(d);
        if n < 0 {
            return Err(Error::invalid_input("n < 0"));
        }
        let draws = shape_size(&shape).checked_div(d).unwrap_or(0);
        let mut counts = vec![0_i64; shape_size(&shape)];
        for draw in 0..draws {
            let out = &mut counts[draw * d..(draw + 1) * d];
            let mut remaining_p = 1.0;
            let mut remaining_n = n;
            for j in 0..d - 1 {
                out[j] = self.legacy_binomial(remaining_n, pvals[j] / remaining_p);
                remaining_n -= out[j];
                if remaining_n <= 0 {
                    break;
                }
                remaining_p -= pvals[j];
            }
            if remaining_n > 0 {
                out[d - 1] = remaining_n;
            }
        }
        Ok(ArrayD::from_shape_vec(IxDyn(&shape), counts).expect("counts fill the shape"))
    }

    /// `legacy_random_binomial_original`, without argument checks.
    fn legacy_binomial(&mut self, n: i64, p: f64) -> i64 {
        if p <= 0.5 {
            if p * n as f64 <= 30.0 {
                self.binomial_inversion(n, p)
            } else {
                self.binomial_btpe(n, p)
            }
        } else {
            let q = 1.0 - p;
            if q * n as f64 <= 30.0 {
                n - self.binomial_inversion(n, q)
            } else {
                n - self.binomial_btpe(n, q)
            }
        }
    }

    /// `legacy_random_binomial_inversion`.
    fn binomial_inversion(&mut self, n: i64, p: f64) -> i64 {
        let q = 1.0 - p;
        let qn = (n as f64 * q.ln()).exp();
        let np = n as f64 * p;
        let bound = (n as f64).min(np + 10.0 * (np * q + 1.0).sqrt()) as i64;
        let mut x: i64 = 0;
        let mut px = qn;
        let mut u = self.mt.next_double();
        while u > px {
            x += 1;
            if x > bound {
                x = 0;
                px = qn;
                u = self.mt.next_double();
            } else {
                u -= px;
                px = ((n - x + 1) as f64 * p * px) / (x as f64 * q);
            }
        }
        x
    }

    /// `legacy_random_binomial_btpe`, including the error terms that NumPy
    /// keeps for stream compatibility.
    #[allow(clippy::many_single_char_names)]
    fn binomial_btpe(&mut self, n: i64, p: f64) -> i64 {
        let r = p.min(1.0 - p);
        let q = 1.0 - r;
        let fm = n as f64 * r + r;
        let m = fm.floor() as i64;
        let p1 = (2.195 * (n as f64 * r * q).sqrt() - 4.6 * q).floor() + 0.5;
        let xm = m as f64 + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + m as f64);
        let a = (fm - xl) / (fm - xl * r);
        let laml = a * (1.0 + a / 2.0);
        let a = (xr - fm) / (xr * q);
        let lamr = a * (1.0 + a / 2.0);
        let p2 = p1 * (1.0 + 2.0 * c);
        let p3 = p2 + c / laml;
        let p4 = p3 + c / lamr;
        let nrq = n as f64 * r * q;
        let stirling = |value: f64| {
            let squared = value * value;
            (13680. - (462. - (132. - (99. - 140. / squared) / squared) / squared) / squared)
                / value
                / 166320.
        };

        let y = loop {
            let u = self.mt.next_double() * p4;
            let mut v = self.mt.next_double();
            let y;
            if u <= p1 {
                break (xm - p1 * v + u).floor() as i64;
            } else if u <= p2 {
                let x = xl + (u - p1) / c;
                v = v * c + 1.0 - (m as f64 - x + 0.5).abs() / p1;
                if v > 1.0 {
                    continue;
                }
                y = x.floor() as i64;
            } else if u <= p3 {
                let candidate = (xl + v.ln() / laml).floor();
                if candidate < 0.0 || v == 0.0 {
                    continue;
                }
                y = candidate as i64;
                v *= (u - p2) * laml;
            } else {
                let candidate = (xr - v.ln() / lamr).floor();
                if v == 0.0 || candidate > n as f64 {
                    continue;
                }
                y = candidate as i64;
                v *= (u - p3) * lamr;
            }

            let k = (y - m).abs();
            if !(k > 20 && (k as f64) < nrq / 2.0 - 1.0) {
                let s = r / q;
                let a = s * (n + 1) as f64;
                let mut f = 1.0;
                if m < y {
                    for i in m + 1..=y {
                        f *= a / i as f64 - s;
                    }
                } else if m > y {
                    for i in y + 1..=m {
                        f /= a / i as f64 - s;
                    }
                }
                if v > f {
                    continue;
                }
                break y;
            }

            let k = k as f64;
            let rho = (k / nrq) * ((k * (k / 3.0 + 0.625) + 0.166_666_666_666_666_66) / nrq + 0.5);
            let t = -(k * k) / (2.0 * nrq);
            let log_v = v.ln();
            if log_v < t - rho {
                break y;
            }
            if log_v > t + rho {
                continue;
            }
            let x1 = y as f64 + 1.0;
            let f1 = m as f64 + 1.0;
            let z = n as f64 + 1.0 - m as f64;
            let w = n as f64 - y as f64 + 1.0;
            let bound = xm * (f1 / x1).ln()
                + ((n - m) as f64 + 0.5) * (z / w).ln()
                + (y - m) as f64 * (w * r / (x1 * q)).ln()
                + stirling(f1)
                + stirling(z)
                + stirling(x1)
                + stirling(w);
            if log_v > bound {
                continue;
            }
            break y;
        };
        if p > 0.5 { n - y } else { y }
    }

    fn fill<T>(&mut self, shape: &[usize], mut draw: impl FnMut(&mut Self) -> T) -> ArrayD<T> {
        let values: Vec<T> = (0..shape_size(shape)).map(|_| draw(self)).collect();
        ArrayD::from_shape_vec(IxDyn(shape), values).expect("one value per element")
    }
}

/// Smallest bit mask `2^k - 1` that is greater than or equal to `max`.
fn mask_for(max: u64) -> u64 {
    let mut mask = max;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask | (mask >> 32)
}

fn check_binomial(n: i64, p: f64) -> Result<()> {
    if !(0.0..=1.0).contains(&p) {
        return Err(Error::invalid_input("p < 0, p > 1 or p is NaN"));
    }
    if n < 0 {
        return Err(Error::invalid_input("n < 0"));
    }
    Ok(())
}

fn kahan_sum(values: &[f64]) -> f64 {
    let Some((first, rest)) = values.split_first() else {
        return 0.0;
    };
    let (mut sum, mut compensation) = (*first, 0.0);
    for value in rest {
        let y = value - compensation;
        let t = sum + y;
        compensation = (t - sum) - y;
        sum = t;
    }
    sum
}

fn check_probabilities(p: &[f64], population: usize) -> Result<()> {
    if p.len() != population {
        return Err(Error::invalid_input("'a' and 'p' must have same size"));
    }
    let total = kahan_sum(p);
    if total.is_nan() {
        return Err(Error::invalid_input("probabilities contain NaN"));
    }
    if p.iter().any(|value| *value < 0.0) {
        return Err(Error::invalid_input("probabilities are not non-negative"));
    }
    if (total - 1.0).abs() > f64::EPSILON.sqrt() {
        return Err(Error::invalid_input("probabilities do not sum to 1"));
    }
    Ok(())
}

fn normalized_cdf(p: &[f64]) -> Vec<f64> {
    let mut cdf: Vec<f64> = p
        .iter()
        .scan(0.0, |sum, value| {
            *sum += value;
            Some(*sum)
        })
        .collect();
    if let Some(&last) = cdf.last() {
        for value in &mut cdf {
            *value /= last;
        }
    }
    cdf
}

/// Index of the first element greater than `value`, as
/// `searchsorted(value, side="right")`.
fn search_sorted_right(sorted: &[f64], value: f64) -> usize {
    sorted.partition_point(|element| *element <= value)
}

/// A `RandomState` shared between its users, as a `RandomState` instance
/// passed to several estimators in scikit-learn.
pub type SharedRandomState = Arc<Mutex<RandomState>>;

/// Value of a `random_state` parameter.
#[derive(Debug, Clone, Default)]
pub enum Seed {
    /// `None`: the process-wide generator, seeded from entropy.
    #[default]
    None,
    /// An integer seed for a new generator.
    Int(i64),
    /// An existing generator, shared with the caller.
    Shared(SharedRandomState),
}

impl Seed {
    /// The seed as a parameter value.
    pub fn to_param(&self) -> ParamValue {
        match self {
            Self::None => ParamValue::None,
            Self::Int(seed) => ParamValue::Int(*seed),
            Self::Shared(state) => ParamValue::RandomState(Arc::clone(state)),
        }
    }

    /// Reads a `random_state` parameter of `estimator`, with the type check
    /// of scikit-learn parameter validation.
    pub fn from_param(value: &ParamValue, estimator: &str) -> Result<Self> {
        match value {
            ParamValue::None => Ok(Self::None),
            ParamValue::Int(seed) if (0..=MAX_SEED).contains(seed) => Ok(Self::Int(*seed)),
            ParamValue::RandomState(state) => Ok(Self::Shared(Arc::clone(state))),
            other => Err(other.type_error(
                estimator,
                "random_state",
                "an int in the range [0, 4294967295], an instance of \
                 'numpy.random.mtrand.RandomState' or None",
            )),
        }
    }
}

/// The process-wide generator used for `random_state=None`, as
/// `numpy.random.mtrand._rand`.
pub fn global_random_state() -> Result<SharedRandomState> {
    static GLOBAL: OnceLock<SharedRandomState> = OnceLock::new();
    if let Some(state) = GLOBAL.get() {
        return Ok(Arc::clone(state));
    }
    let state = Arc::new(Mutex::new(RandomState::from_entropy()?));
    Ok(Arc::clone(GLOBAL.get_or_init(|| state)))
}

/// Turns a `random_state` parameter into a generator, as
/// `sklearn.utils.check_random_state`.
///
/// `None` returns the process-wide generator, an integer a new generator
/// seeded with it, and a shared generator itself.
pub fn check_random_state(seed: &Seed) -> Result<SharedRandomState> {
    match seed {
        Seed::None => global_random_state(),
        Seed::Int(value) => Ok(Arc::new(Mutex::new(RandomState::new(*value)?))),
        Seed::Shared(state) => Ok(Arc::clone(state)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_mt19937_output() {
        // First outputs of the reference implementation seeded with
        // init_by_array({0x123, 0x234, 0x345, 0x456}), from mt19937ar.out.
        let mut mt = Mt19937::from_key(&[0x123, 0x234, 0x345, 0x456]);
        let first: Vec<u32> = (0..5).map(|_| mt.next_u32()).collect();
        assert_eq!(
            first,
            [
                1_067_595_299,
                955_945_823,
                477_289_528,
                4_107_218_783,
                4_228_976_476
            ]
        );
    }

    #[test]
    fn seeds_outside_32_bits_are_rejected() {
        assert_eq!(
            RandomState::new(-1).unwrap_err().to_string(),
            "Seed must be between 0 and 2**32 - 1"
        );
        assert!(RandomState::new(1 << 32).is_err());
        assert!(RandomState::new(MAX_SEED).is_ok());
    }

    #[test]
    fn shared_state_is_the_same_generator() {
        let shared = Arc::new(Mutex::new(RandomState::new(0).unwrap()));
        let checked = check_random_state(&Seed::Shared(Arc::clone(&shared))).unwrap();
        assert!(Arc::ptr_eq(&shared, &checked));
        let global = check_random_state(&Seed::None).unwrap();
        assert!(Arc::ptr_eq(
            &global,
            &check_random_state(&Seed::None).unwrap()
        ));
    }

    #[test]
    fn masks() {
        assert_eq!(mask_for(1), 1);
        assert_eq!(mask_for(5), 7);
        assert_eq!(mask_for(8), 15);
    }
}
