//! Special functions, as `scipy.special`.
//!
//! [`ndtri`] ports the Cephes implementation that SciPy 1.18.1 uses through
//! the xsf library (`include/xsf/cephes/ndtri.h` at commit
//! f7b85f505a94fd398024478d2e747b01dd2d7a6d). Cephes is by Stephen L.
//! Moshier; the licenses of xsf and Cephes are reproduced in
//! `THIRD_PARTY_LICENSES` at the root of the repository.
//!
//! The constants are written exactly as in the C source, with more digits
//! than an `f64` holds, so that they can be compared with it.
#![allow(clippy::excessive_precision)]

/// `sqrt(2 pi)`.
const SQRT2PI: f64 = 2.506628274631000502415765284811045253007;

/// Approximation for `0 <= |y - 0.5| <= 3/8`.
const P0: [f64; 5] = [
    -5.99633501014107895267E1,
    9.80010754185999661536E1,
    -5.66762857469070293439E1,
    1.39312609387279679503E1,
    -1.23916583867381258016E0,
];
const Q0: [f64; 8] = [
    1.95448858338141759834E0,
    4.67627912898881538453E0,
    8.63602421390890590575E1,
    -2.25462687854119370527E2,
    2.00260212380060660359E2,
    -8.20372256168333339912E1,
    1.59056225126211695515E1,
    -1.18331621121330003142E0,
];
/// Approximation for `z = sqrt(-2 log y)` between 2 and 8.
const P1: [f64; 9] = [
    4.05544892305962419923E0,
    3.15251094599893866154E1,
    5.71628192246421288162E1,
    4.40805073893200834700E1,
    1.46849561928858024014E1,
    2.18663306850790267539E0,
    -1.40256079171354495875E-1,
    -3.50424626827848203418E-2,
    -8.57456785154685413611E-4,
];
const Q1: [f64; 8] = [
    1.57799883256466749731E1,
    4.53907635128879210584E1,
    4.13172038254672030440E1,
    1.50425385692907503408E1,
    2.50464946208309415979E0,
    -1.42182922854787788574E-1,
    -3.80806407691578277194E-2,
    -9.33259480895457427372E-4,
];
/// Approximation for `z = sqrt(-2 log y)` between 8 and 64.
const P2: [f64; 9] = [
    3.23774891776946035970E0,
    6.91522889068984211695E0,
    3.93881025292474443415E0,
    1.33303460815807542389E0,
    2.01485389549179081538E-1,
    1.23716634817820021358E-2,
    3.01581553508235416007E-4,
    2.65806974686737550832E-6,
    6.23974539184983293730E-9,
];
const Q2: [f64; 8] = [
    6.02427039364742014255E0,
    3.67983563856160859403E0,
    1.37702099489081330271E0,
    2.16236993594496635890E-1,
    1.34204006088543189037E-2,
    3.28014464682127739104E-4,
    2.89247864745380683936E-6,
    6.79019408009981274425E-9,
];

/// Polynomial with the coefficients in decreasing order, as `polevl`.
fn polevl(x: f64, coefficients: &[f64]) -> f64 {
    coefficients[1..]
        .iter()
        .fold(coefficients[0], |acc, c| acc * x + c)
}

/// Polynomial with a leading coefficient of 1 that is not stored, as
/// `p1evl`.
fn p1evl(x: f64, coefficients: &[f64]) -> f64 {
    coefficients.iter().fold(1.0, |acc, c| acc * x + c)
}

/// Inverse of the standard normal cumulative distribution function, as
/// `scipy.special.ndtri` and `scipy.stats.norm.ppf`.
///
/// Returns negative infinity at 0, infinity at 1 and NaN outside `[0, 1]`
/// or for NaN, as SciPy does.
pub fn ndtri(y0: f64) -> f64 {
    if y0 == 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 == 1.0 {
        return f64::INFINITY;
    }
    if !(0.0..=1.0).contains(&y0) {
        return f64::NAN;
    }
    let exp_minus_two = 0.13533528323661269189;
    let mut negate = true;
    let mut y = y0;
    if y > 1.0 - exp_minus_two {
        y = 1.0 - y;
        negate = false;
    }
    if y > exp_minus_two {
        let y = y - 0.5;
        let y2 = y * y;
        let x = y + y * (y2 * polevl(y2, &P0) / p1evl(y2, &Q0));
        return x * SQRT2PI;
    }
    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &P1) / p1evl(z, &Q1)
    } else {
        z * polevl(z, &P2) / p1evl(z, &Q2)
    };
    let x = x0 - x1;
    if negate { -x } else { x }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_quantiles() {
        assert_eq!(ndtri(0.5), 0.0);
        assert!((ndtri(0.975) - 1.959_963_984_540_054).abs() < 1e-15);
        assert!((ndtri(0.25) + 0.674_489_750_196_081_7).abs() < 1e-15);
        assert!((ndtri(1e-20) + 9.262_340_089_798_408).abs() < 1e-13);
    }

    #[test]
    fn bounds_and_domain() {
        assert_eq!(ndtri(0.0), f64::NEG_INFINITY);
        assert_eq!(ndtri(1.0), f64::INFINITY);
        assert!(ndtri(-0.1).is_nan());
        assert!(ndtri(1.5).is_nan());
        assert!(ndtri(f64::NAN).is_nan());
    }
}
