//! Element types of input arrays.
//!
//! Features are floating-point values of type [`Float`]: `f32` or `f64`, the
//! two dtypes that scikit-learn estimators compute with. Targets and class
//! labels are values of type [`Label`]: booleans, integers, floats or
//! strings, as NumPy arrays of these dtypes are accepted by scikit-learn.

use std::cmp::Ordering;
use std::fmt;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Floating-point type of features: `f32` or `f64`.
pub trait Float:
    num_traits::Float
    + ndarray::ScalarOperand
    + Label
    + fmt::Debug
    + fmt::Display
    + Default
    + Send
    + Sync
    + 'static
    + sealed::Sealed
{
    /// Converts from `f64`, rounding to the nearest value for `f32`.
    fn from_f64(value: f64) -> Self;

    /// Converts to `f64` without loss.
    fn as_f64(self) -> f64;
}

impl Float for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn as_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Float for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }

    fn as_f64(self) -> f64 {
        self
    }
}

/// Kind of a label type, as the kind of a NumPy dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelKind {
    /// Boolean.
    Bool,
    /// Signed or unsigned integer.
    Integer,
    /// Floating point.
    Float,
    /// String.
    Str,
}

/// Type of a target value or class label.
///
/// Labels are compared with [`Label::label_cmp`], a total order that matches
/// the sorting of `numpy.unique`: floats compare numerically, `-0.0` equals
/// `0.0`, and NaN is equal to itself and greater than every other value.
pub trait Label: Clone + fmt::Debug + Send + Sync + 'static {
    /// Kind of the type.
    const KIND: LabelKind;

    /// Name of the corresponding NumPy dtype, used in messages.
    const DTYPE: &'static str;

    /// Total order of labels.
    fn label_cmp(&self, other: &Self) -> Ordering;

    /// Value as `f64` for floating-point labels, `None` otherwise.
    fn float_value(&self) -> Option<f64> {
        None
    }
}

fn float_cmp(a: f64, b: f64) -> Ordering {
    match a.partial_cmp(&b) {
        Some(ordering) => ordering,
        None => a.is_nan().cmp(&b.is_nan()),
    }
}

macro_rules! float_label {
    ($($ty:ty => $dtype:literal),*) => {$(
        impl Label for $ty {
            const KIND: LabelKind = LabelKind::Float;
            const DTYPE: &'static str = $dtype;

            fn label_cmp(&self, other: &Self) -> Ordering {
                float_cmp(f64::from(*self), f64::from(*other))
            }

            fn float_value(&self) -> Option<f64> {
                Some(f64::from(*self))
            }
        }
    )*};
}

macro_rules! ord_label {
    ($kind:expr; $($ty:ty => $dtype:literal),*) => {$(
        impl Label for $ty {
            const KIND: LabelKind = $kind;
            const DTYPE: &'static str = $dtype;

            fn label_cmp(&self, other: &Self) -> Ordering {
                self.cmp(other)
            }
        }
    )*};
}

float_label!(f32 => "float32", f64 => "float64");
ord_label!(LabelKind::Integer;
    i8 => "int8", i16 => "int16", i32 => "int32", i64 => "int64",
    u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64", usize => "uint64");
ord_label!(LabelKind::Bool; bool => "bool");
ord_label!(LabelKind::Str; String => "str");

/// Sorted distinct labels, as `numpy.unique`.
pub fn unique_sorted<'a, T: Label>(values: impl IntoIterator<Item = &'a T>) -> Vec<T> {
    let mut sorted: Vec<T> = values.into_iter().cloned().collect();
    sorted.sort_by(T::label_cmp);
    sorted.dedup_by(|a, b| a.label_cmp(b) == Ordering::Equal);
    sorted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_labels_sort_like_numpy_unique() {
        let values = [3.0, f64::NAN, -0.0, 1.0, 0.0, f64::NAN, 1.0];
        let unique = unique_sorted(values.iter());
        assert_eq!(unique.len(), 4);
        assert_eq!(&unique[..3], &[-0.0, 1.0, 3.0]);
        assert!(unique[3].is_nan());
    }

    #[test]
    fn string_and_integer_labels_sort_naturally() {
        let strings = ["b", "a", "b"].map(String::from);
        assert_eq!(unique_sorted(strings.iter()), ["a", "b"].map(String::from));
        assert_eq!(unique_sorted([2_i64, -1, 2].iter()), vec![-1, 2]);
    }

    #[test]
    fn float_conversions() {
        assert_eq!(<f32 as Float>::from_f64(0.5), 0.5_f32);
        assert_eq!(0.25_f32.as_f64(), 0.25);
        assert_eq!(f32::DTYPE, "float32");
        assert_eq!(<String as Label>::KIND, LabelKind::Str);
    }
}
