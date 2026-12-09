//! Differential tests against `numpy.random.RandomState` of NumPy 2.5.5, as
//! used by scikit-learn 1.9.1.
//!
//! The fixture is written by `tools/oracle/random_state.py`. Values must be
//! identical, not only close: the stream of `RandomState` is frozen.

use ferrikit_core::{RandomState, Result, Seed, check_random_state};
use ndarray::ArrayD;
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/random_state.json")).expect("valid fixture")
}

fn shape(kwargs: &Value) -> Option<Vec<usize>> {
    kwargs.get("size").map(|size| {
        size.as_array()
            .expect("size list")
            .iter()
            .map(|n| n.as_u64().expect("dimension") as usize)
            .collect()
    })
}

fn float(kwargs: &Value, key: &str, default: f64) -> f64 {
    kwargs
        .get(key)
        .map_or(default, |v| v.as_f64().expect("float"))
}

fn int(kwargs: &Value, key: &str) -> Option<i64> {
    kwargs.get(key).map(|v| {
        v.as_i64()
            .or_else(|| v.as_u64().map(|u| u as i64))
            .expect("integer")
    })
}

/// Result of one call, as floats or integers with a shape.
#[derive(Debug, PartialEq)]
enum Output {
    Floats(Vec<usize>, Vec<f64>),
    Ints(Vec<usize>, Vec<i64>),
}

fn floats(array: ArrayD<f64>) -> Output {
    Output::Floats(array.shape().to_vec(), array.iter().copied().collect())
}

fn ints(array: ArrayD<i64>) -> Output {
    Output::Ints(array.shape().to_vec(), array.iter().copied().collect())
}

fn scalar_float(value: f64) -> Output {
    Output::Floats(vec![], vec![value])
}

fn call(rng: &mut RandomState, method: &str, kwargs: &Value) -> Result<Output> {
    let size = shape(kwargs);
    Ok(match method {
        "random_sample" => match size {
            Some(shape) => floats(rng.random_sample_array(&shape)),
            None => scalar_float(rng.random_sample()),
        },
        "standard_normal" => match size {
            Some(shape) => floats(rng.standard_normal_array(&shape)),
            None => scalar_float(rng.standard_normal()),
        },
        "normal" => {
            let (loc, scale) = (float(kwargs, "loc", 0.0), float(kwargs, "scale", 1.0));
            match size {
                Some(shape) => floats(rng.normal_array(loc, scale, &shape)?),
                None => scalar_float(rng.normal(loc, scale)?),
            }
        }
        "uniform" => {
            let (low, high) = (float(kwargs, "low", 0.0), float(kwargs, "high", 1.0));
            match size {
                Some(shape) => floats(rng.uniform_array(low, high, &shape)?),
                None => scalar_float(rng.uniform(low, high)?),
            }
        }
        "randint" => {
            let first = int(kwargs, "low").expect("low");
            let (low, high) = match int(kwargs, "high") {
                Some(high) => (first, high),
                None => (0, first),
            };
            match size {
                Some(shape) => ints(rng.randint_array(low, high, &shape)?),
                None => Output::Ints(vec![], vec![rng.randint(low, high)?]),
            }
        }
        "permutation" => {
            let n = int(kwargs, "x").expect("x") as usize;
            let values: Vec<i64> = rng.permutation(n).into_iter().map(|i| i as i64).collect();
            Output::Ints(vec![values.len()], values)
        }
        "shuffle" => {
            let n = int(kwargs, "n").expect("n");
            let mut values: Vec<i64> = (0..n).collect();
            rng.shuffle(&mut values);
            Output::Ints(vec![values.len()], values)
        }
        "choice" => {
            let a = int(kwargs, "a").expect("a");
            let replace = kwargs
                .get("replace")
                .is_none_or(|v| v.as_bool().expect("bool"));
            let p: Option<Vec<f64>> = kwargs.get("p").map(|p| {
                p.as_array()
                    .expect("p list")
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(f64::NAN))
                    .collect()
            });
            ints(rng.choice(a, size.as_deref(), replace, p.as_deref())?)
        }
        "binomial" => {
            let n = int(kwargs, "n").expect("n");
            let p = kwargs["p"].as_f64().unwrap_or(f64::NAN);
            match size {
                Some(shape) => ints(rng.binomial_array(n, p, &shape)?),
                None => Output::Ints(vec![], vec![rng.binomial(n, p)?]),
            }
        }
        "multinomial" => {
            let n = int(kwargs, "n").expect("n");
            let pvals: Vec<f64> = kwargs["pvals"]
                .as_array()
                .expect("pvals")
                .iter()
                .map(|v| v.as_f64().unwrap_or(f64::NAN))
                .collect();
            ints(rng.multinomial(n, &pvals, size.as_deref())?)
        }
        other => panic!("unknown method {other}"),
    })
}

fn expected_output(result: &Value) -> Output {
    let (shape, data) = match result {
        Value::Object(_) => (
            result["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect(),
            result["data"].as_array().unwrap().clone(),
        ),
        scalar => (vec![], vec![scalar.clone()]),
    };
    if data.iter().all(|v| v.is_i64() || v.is_u64()) && !data.is_empty() {
        Output::Ints(
            shape,
            data.iter()
                .map(|v| v.as_i64().unwrap_or_else(|| v.as_u64().unwrap() as i64))
                .collect(),
        )
    } else if data.is_empty() {
        Output::Ints(shape, vec![])
    } else {
        Output::Floats(shape, data.iter().map(|v| v.as_f64().unwrap()).collect())
    }
}

fn check_calls(rng: &mut RandomState, calls: &Value, context: &str) {
    for (index, entry) in calls.as_array().expect("calls").iter().enumerate() {
        let method = entry["method"].as_str().unwrap();
        let context = format!("{context} call {index} {method} {}", entry["kwargs"]);
        let result = call(rng, method, &entry["kwargs"]);
        match (&entry["error"], result) {
            (Value::Null, Ok(output)) => {
                let expected = expected_output(&entry["result"]);
                let output = match (output, &expected) {
                    // An empty float array compares as an empty integer array.
                    (Output::Floats(shape, data), Output::Ints(_, _)) if data.is_empty() => {
                        Output::Ints(shape, vec![])
                    }
                    (output, _) => output,
                };
                assert_eq!(output, expected, "{context}");
            }
            (Value::Null, Err(error)) => panic!("{context}: unexpected error {error}"),
            (expected, Ok(output)) => panic!("{context}: expected {expected}, got {output:?}"),
            (expected, Err(error)) => {
                assert_eq!(
                    error.sklearn_exception(),
                    expected["class"].as_str(),
                    "{context}"
                );
                assert_eq!(
                    error.to_string(),
                    expected["message"].as_str().unwrap(),
                    "{context}"
                );
            }
        }
    }
}

#[test]
fn fixture_comes_from_the_reference_version() {
    assert_eq!(
        fixture()["sklearn_version"],
        ferrikit_core::SKLEARN_REFERENCE_VERSION
    );
}

#[test]
fn seeded_streams_match_numpy() {
    let fixture = fixture();
    let scenarios = fixture["scenarios"].as_array().expect("scenarios");
    assert_eq!(scenarios.len(), 8);
    for scenario in scenarios {
        let seed = &scenario["seed"];
        let mut rng = match seed {
            Value::Number(n) => RandomState::new(n.as_i64().unwrap()).unwrap(),
            Value::Array(values) => RandomState::from_seed_array(
                &values
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
            other => panic!("unexpected seed {other}"),
        };
        let label = if seed.is_array() {
            format!("seed array of {}", seed.as_array().unwrap().len())
        } else {
            format!("seed {seed}")
        };
        check_calls(&mut rng, &scenario["calls"], &label);
    }
}

#[test]
fn errors_match_numpy_and_do_not_consume_the_stream() {
    let fixture = fixture();
    let mut rng = RandomState::new(7).unwrap();
    check_calls(&mut rng, &fixture["error_calls"], "errors");
}

#[test]
fn seed_errors_match_numpy() {
    let fixture = fixture();
    let errors = &fixture["seed_errors"];
    let cases = [
        ("negative", RandomState::new(-1)),
        ("too_large", RandomState::new(1 << 32)),
        ("empty_array", RandomState::from_seed_array(&[])),
        ("array_out_of_range", RandomState::from_seed_array(&[1, -1])),
    ];
    for (name, result) in cases {
        let error = result.expect_err(name);
        assert_eq!(
            error.to_string(),
            errors[name]["message"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            error.sklearn_exception(),
            errors[name]["class"].as_str(),
            "{name}"
        );
    }
    let error = check_random_state(&Seed::Int(-1)).unwrap_err();
    assert_eq!(
        error.to_string(),
        errors["check_random_state_negative"]["message"]
            .as_str()
            .unwrap()
    );
}

#[test]
fn check_random_state_with_an_integer_matches_scikit_learn() {
    let fixture = fixture();
    let rng = check_random_state(&Seed::Int(3)).unwrap();
    let values = rng.lock().unwrap().random_sample_array(&[4]);
    assert_eq!(
        floats(values),
        expected_output(&fixture["check_random_state_int"])
    );
}
