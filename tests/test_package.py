"""Packaging and documentation hygiene."""

from __future__ import annotations

import importlib
import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest

import submov

MODULES = [
    "min_jerk",
    "constraints",
    "objective",
    "engine",
    "decompose",
    "windows",
    "kinematics",
    "metrics",
    "io",
    "plotting",
    "compat",
]


def test_version_is_pep440():
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?", submov.__version__)


def test_installed_metadata_matches_the_module_version():
    from importlib.metadata import PackageNotFoundError, version

    try:
        assert version("submov") == submov.__version__
    except PackageNotFoundError:  # running from a source tree that was never installed
        pytest.skip("submov is not installed")


def test_everything_in_all_exists():
    for name in submov.__all__:
        assert hasattr(submov, name), name
    assert len(set(submov.__all__)) == len(submov.__all__)


@pytest.mark.parametrize("module_name", MODULES)
def test_module_all_is_consistent(module_name):
    module = importlib.import_module(f"submov.{module_name}")
    assert module.__doc__ and module.__doc__.strip()
    for name in module.__all__:
        assert hasattr(module, name), f"{module_name}.{name}"


def public_callables():
    seen = {}
    for module_name in MODULES:
        module = importlib.import_module(f"submov.{module_name}")
        for name in module.__all__:
            item = getattr(module, name)
            if callable(item) and getattr(item, "__module__", "").startswith("submov"):
                seen[f"{item.__module__}.{name}"] = item
    return sorted(seen.items())


@pytest.mark.parametrize("name, item", public_callables(), ids=[name for name, _ in public_callables()])
def test_every_public_function_is_documented(name, item):
    doc = inspect.getdoc(item)
    assert doc and len(doc.split()) >= 5, f"{name} has no real docstring"
    if name.startswith("submov.compat."):
        return  # thin aliases: one line pointing to the real function
    if inspect.isclass(item):
        signature = inspect.signature(item.__init__)
        parameters = [p for p in signature.parameters if p != "self"]
    else:
        parameters = list(inspect.signature(item).parameters)
    for parameter in parameters:
        assert re.search(rf"\b{re.escape(parameter)}\b", doc), f"{name}: parameter {parameter!r} is not documented"
    if not inspect.isclass(item):
        assert "Returns" in doc or "Return" in doc or len(doc.splitlines()) == 1, f"{name}: no Returns section"


def test_importing_the_package_does_not_import_matplotlib():
    code = "import sys, submov; sys.exit(int(any(m.startswith('matplotlib') for m in sys.modules)))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_type_marker_is_shipped():
    assert (Path(submov.__file__).parent / "py.typed").exists()
