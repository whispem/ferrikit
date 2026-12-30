//! Python `repr` formatting of scalar values.
//!
//! scikit-learn messages and estimator representations embed values formatted
//! with Python `repr`. These functions reproduce that formatting so that
//! ferrikit messages match the reference.

/// Formats a float as Python `format(value, f".{precision}e")` does: one
/// digit before the point, `precision` after it, and an exponent with a sign
/// and at least two digits, as in `1.234560e-05`.
pub fn format_exp(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    let formatted = format!("{value:.precision$e}");
    let (mantissa, exponent) = formatted
        .split_once('e')
        .expect("scientific notation always contains an exponent");
    let exponent: i32 = exponent.parse().expect("exponent is an integer");
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// Formats a float as Python `repr(float)` does.
///
/// The shortest digit string that round-trips is used. Fixed notation is
/// used for decimal exponents from -4 to 15, scientific notation otherwise.
pub fn format_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("scientific notation always contains an exponent");
    let exponent: i32 = exponent.parse().expect("exponent is an integer");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();

    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let body = if point <= 0 {
            format!("0.{}{digits}", "0".repeat(point.unsigned_abs() as usize))
        } else {
            let point = point as usize;
            if digits.len() > point {
                format!("{}.{}", &digits[..point], &digits[point..])
            } else {
                format!("{digits}{}.0", "0".repeat(point - digits.len()))
            }
        };
        format!("{sign}{body}")
    } else {
        let mantissa = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{sign}{mantissa}e{exponent_sign}{:02}",
            exponent.unsigned_abs()
        )
    }
}

/// Formats a string as Python `repr(str)` does.
///
/// Single quotes are used unless the string contains a single quote and no
/// double quote. Control characters are escaped. Other characters are kept
/// as they are; Python also escapes a few non-control characters that it
/// considers non-printable, such as format characters, which this function
/// does not.
pub fn format_str(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() => {
                let code = u32::from(c);
                if code <= 0xff {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xffff {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Formats a boolean as Python `repr(bool)` does.
pub fn format_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// Formats an array shape as the Python tuple `array.shape`.
pub fn format_shape(shape: &[usize]) -> String {
    match shape {
        [single] => format!("({single},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_use_fixed_notation_between_the_thresholds() {
        assert_eq!(format_float(1.0), "1.0");
        assert_eq!(format_float(-2.5), "-2.5");
        assert_eq!(format_float(0.0001), "0.0001");
        assert_eq!(format_float(1e15), "1000000000000000.0");
        assert_eq!(format_float(-0.0), "-0.0");
    }

    #[test]
    fn floats_use_scientific_notation_outside_the_thresholds() {
        assert_eq!(format_float(1e-5), "1e-05");
        assert_eq!(format_float(1e16), "1e+16");
        assert_eq!(format_float(1.5e-7), "1.5e-07");
        assert_eq!(format_float(1e100), "1e+100");
    }

    #[test]
    fn special_floats() {
        assert_eq!(format_float(f64::NAN), "nan");
        assert_eq!(format_float(f64::INFINITY), "inf");
        assert_eq!(format_float(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn strings_choose_quotes_like_python() {
        assert_eq!(format_str("auto"), "'auto'");
        assert_eq!(format_str("it's"), "\"it's\"");
        assert_eq!(format_str("both ' and \""), "'both \\' and \"'");
    }

    #[test]
    fn strings_escape_control_characters() {
        assert_eq!(format_str("a\tb\nc\\"), "'a\\tb\\nc\\\\'");
        assert_eq!(format_str("\u{1}"), "'\\x01'");
    }

    #[test]
    fn shapes_are_python_tuples() {
        assert_eq!(format_shape(&[]), "()");
        assert_eq!(format_shape(&[3]), "(3,)");
        assert_eq!(format_shape(&[3, 2]), "(3, 2)");
    }

    #[test]
    fn booleans() {
        assert_eq!(format_bool(true), "True");
        assert_eq!(format_bool(false), "False");
    }

    #[test]
    fn formats_exponents_as_python() {
        assert_eq!(format_exp(1.23456e-5, 6), "1.234560e-05");
        assert_eq!(format_exp(0.0, 3), "0.000e+00");
        assert_eq!(format_exp(-2.5e123, 3), "-2.500e+123");
        assert_eq!(format_exp(9.9996, 3), "1.000e+01");
        assert_eq!(format_exp(f64::NAN, 6), "nan");
        assert_eq!(format_exp(f64::NEG_INFINITY, 6), "-inf");
    }
}
