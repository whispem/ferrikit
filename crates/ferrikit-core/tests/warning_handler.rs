//! Global warning handler. Kept in its own test binary because the handler is
//! process-wide state.

use std::sync::{Arc, Mutex};

use ferrikit_core::{Warning, capture_warnings, set_warning_handler, warn};

#[test]
fn handler_receives_uncaptured_warnings_only() {
    let received = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&received);
    set_warning_handler(Some(Arc::new(move |warning: &Warning| {
        sink.lock().unwrap().push(warning.clone());
    })));

    let uncaptured = Warning::Efficiency {
        message: "slow path".to_owned(),
    };
    let captured = Warning::Convergence {
        message: "max_iter reached".to_owned(),
    };
    warn(uncaptured.clone());
    let (_, recorded) = capture_warnings(|| warn(captured.clone()));
    set_warning_handler(None);
    warn(Warning::User {
        message: "after reset".to_owned(),
    });

    assert_eq!(*received.lock().unwrap(), vec![uncaptured]);
    assert_eq!(recorded, vec![captured]);
}
