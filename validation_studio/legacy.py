"""Explicit opt-in for reproducing the historical random-window analysis."""
import os
import warnings


def require_legacy_opt_in():
    message = (
        "This historical entry point uses random-window validation or test-set tuning. "
        "Its scores cannot support the revised independent-animal evaluation. "
        "Use 'python -m validation_studio --open' for the revised workflow. "
        "To reproduce the historical analysis explicitly, set CZU_ALLOW_LEGACY_RANDOM_SPLIT=1."
    )
    if os.environ.get("CZU_ALLOW_LEGACY_RANDOM_SPLIT") != "1":
        raise SystemExit(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)
