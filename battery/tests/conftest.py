"""Skip, rather than fail, tests whose inputs are not in this checkout.

Third-party datasets are fetched into DATA by scripts/fetch_*.sh and are never committed, and the public
repository leaves out some unused scripts. A test that hits a missing file under DATA or scripts/ is reported
as skipped with the missing path; any other FileNotFoundError still fails.
"""
from pathlib import Path

import pytest

from smbattery import DATA, ROOT

_OPTIONAL = [Path(DATA).resolve(), (ROOT / "scripts").resolve()]


def _optional_missing(exc: BaseException) -> str | None:
    name = getattr(exc, "filename", None)
    if not isinstance(exc, FileNotFoundError) or not name:
        return None
    p = Path(name).resolve()
    return str(p) if any(p == b or b in p.parents for b in _OPTIONAL) else None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    exc = outcome.excinfo[1] if outcome.excinfo else None
    missing = _optional_missing(exc) if exc is not None else None
    if missing:
        outcome.force_exception(pytest.skip.Exception(f"input not in this checkout: {missing}"))
