# Canonical spec: packaging/plugins/ValidationGradientWidgetLite.spec
from pathlib import Path

_canonical = None
for _candidate in (Path(SPECPATH).resolve(), *Path(SPECPATH).resolve().parents):
    _path = _candidate / "packaging" / "plugins" / "ValidationGradientWidgetLite.spec"
    if _path.is_file():
        _canonical = _path
        break
if _canonical is None:
    raise SystemExit("Canonical spec packaging/plugins/ValidationGradientWidgetLite.spec was not found")
exec(compile(_canonical.read_text(encoding="utf-8"), str(_canonical), "exec"))
