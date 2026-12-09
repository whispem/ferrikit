//! Consistency between the declared reference version and the inventory.

use std::fs;
use std::path::Path;

use ferrikit_core::SKLEARN_REFERENCE_VERSION;

#[test]
fn reference_version_matches_the_committed_inventory() {
    let inventory_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/inventory")
        .join(format!("sklearn-{SKLEARN_REFERENCE_VERSION}.json"));
    let inventory = fs::read_to_string(&inventory_path)
        .unwrap_or_else(|err| panic!("cannot read {}: {err}", inventory_path.display()));
    let expected = format!("\"version\": \"{SKLEARN_REFERENCE_VERSION}\"");
    assert!(
        inventory.contains(&expected),
        "{} does not declare version {SKLEARN_REFERENCE_VERSION}",
        inventory_path.display()
    );
}
