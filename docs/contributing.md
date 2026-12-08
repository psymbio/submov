# Contributing

## Set up

```bash
git clone <your fork>
cd submov
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks

```bash
ruff check . && ruff format --check .     # style
pytest                                     # tests + doctests (about a minute)
pytest -m "not slow"                       # skip the statistical recovery tests
pytest --cov=submov --cov-report=term-missing
mkdocs build --strict                      # documentation
```

## Tests that depend on random starts

A fit starts from random points, and one start finds even a single submovement only about one
time in four. A test that asserts *which* submovements are found must therefore use enough
restarts (120 for one submovement, 200 for two separate ones; see the constants at the top of
`tests/test_decompose.py` and `tests/test_windows.py`), otherwise it passes on one machine and
fails on another, where rounding differs in the last digit. To check a new test, run the suite
with shifted seeds:

```bash
SUBMOV_TEST_SEED_OFFSET=1 pytest tests     # then 2, 3, ...
```

Continuous integration does this for three offsets.

## The frozen reference implementation

`tests/legacy_reference/` is a verbatim copy of the code as it was before the first release
(only its imports were touched). `tests/test_legacy_equivalence.py` and the scripts in
`benchmarks/` compare the package against it. Do not edit it. A change that makes those tests
fail changes the science and needs a changelog entry that says so.

## Benchmarks and validation figures

```bash
python benchmarks/run_equivalence.py     # cost function and single optimiser runs, old vs new
python benchmarks/run_speed.py           # timing, old vs new (about 15 minutes)
python benchmarks/run_recovery.py        # ground-truth recovery study (about 30 minutes)
python benchmarks/make_figures.py        # figures in docs/img from benchmarks/results/*.json
```

## Releasing

1. Update `__version__` in `src/submov/__init__.py` and `CHANGELOG.md`.
2. `python -m build && twine check dist/*`
3. Tag `vX.Y.Z` and publish a GitHub release; the `publish` workflow uploads to PyPI through
   trusted publishing.
