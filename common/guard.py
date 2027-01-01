from pathlib import Path


def assert_split_allowed(split, allow_test=False,
                         frozen_path="configs/frozen.yaml"):
    """dev is always allowed. test needs BOTH an explicit allow_test flag
    AND a frozen config file (created in Phase 5 after eta is chosen on
    dev)."""
    if split == "dev":
        return
    if split != "test":
        raise ValueError(f"unknown split {split!r}")
    if not allow_test:
        raise PermissionError(
            "The test split is locked: Phase 3/4 use dev only.")
    if not Path(frozen_path).exists():
        raise PermissionError(
            f"{frozen_path} is missing: settings must be frozen on dev "
            "before the test split may be run.")
