//! Test helpers shared by the ferrikit crates.
//!
//! Fixtures written by `tools/oracle` encode arrays as objects with a
//! `shape` and their values in row-major order under `data`. Floats that
//! JSON cannot represent are the strings `"nan"`, `"inf"` and `"-inf"`.

use ndarray::{ArrayD, ArrayViewD, IxDyn};
use serde_json::Value;

/// Parses a fixture float.
pub fn float(value: &Value) -> f64 {
    match value {
        Value::String(s) if s == "nan" => f64::NAN,
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        other => other
            .as_f64()
            .unwrap_or_else(|| panic!("expected a float, got {other}")),
    }
}

/// Parses a fixture array of floats.
pub fn float_array(value: &Value) -> ArrayD<f64> {
    let shape: Vec<usize> = value["shape"]
        .as_array()
        .unwrap_or_else(|| panic!("expected an array object, got {value}"))
        .iter()
        .map(|n| n.as_u64().expect("dimension") as usize)
        .collect();
    let data = value["data"]
        .as_array()
        .expect("array data")
        .iter()
        .map(float)
        .collect();
    ArrayD::from_shape_vec(IxDyn(&shape), data).expect("data matches the shape")
}

/// Asserts that two arrays have the same shape and that every pair of
/// values satisfies `|a - b| <= atol + rtol * |b|`, as `numpy.allclose`.
/// NaN matches NaN and infinities must be equal.
pub fn assert_allclose(
    actual: ArrayViewD<'_, f64>,
    expected: ArrayViewD<'_, f64>,
    rtol: f64,
    atol: f64,
    context: &str,
) {
    assert_eq!(actual.shape(), expected.shape(), "{context}: shape");
    for (index, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        let close = if a.is_nan() || b.is_nan() {
            a.is_nan() && b.is_nan()
        } else if a.is_infinite() || b.is_infinite() {
            a == b
        } else {
            (a - b).abs() <= atol + rtol * b.abs()
        };
        assert!(close, "{context}: element {index}: {a} != {b}");
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use serde_json::json;

    use super::*;

    #[test]
    fn decodes_special_floats_and_shapes() {
        let value = json!({"shape": [2], "data": [1.5, "nan"]});
        let decoded = float_array(&value);
        assert_eq!(decoded.shape(), &[2]);
        assert_eq!(decoded[0], 1.5);
        assert!(decoded[1].is_nan());
    }

    #[test]
    fn allclose_accepts_matching_nan() {
        let a = array![1.0, f64::NAN].into_dyn();
        let b = array![1.0 + 1e-12, f64::NAN].into_dyn();
        assert_allclose(a.view(), b.view(), 1e-9, 0.0, "close");
    }

    #[test]
    #[should_panic(expected = "element 0")]
    fn allclose_rejects_distant_values() {
        let a = array![1.0].into_dyn();
        let b = array![1.1].into_dyn();
        assert_allclose(a.view(), b.view(), 1e-9, 0.0, "far");
    }
}
