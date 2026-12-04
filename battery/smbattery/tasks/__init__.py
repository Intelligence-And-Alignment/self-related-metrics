"""Task registry: every module in this package with a `run(backend, **kw)` function is a task.

Task contract: run(backend, limit=None, **opts) -> (records: list[dict], summary: dict).
Accept and ignore unknown keyword args (**_), since the runner passes shared options to every task.
"""
import importlib
import pkgutil

TASKS = {}
for _m in pkgutil.iter_modules(__path__):
    if not _m.name.startswith("_"):
        _mod = importlib.import_module(f"{__name__}.{_m.name}")
        if callable(getattr(_mod, "run", None)):
            TASKS[_m.name] = _mod
