# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/)
and the project uses [semantic versioning](https://semver.org/).

## 0.1.0 — unreleased

First packaged release. Compared with the collection of scripts it replaces
(`decompose.py`, `windows.py`, `movement_decompose_2d.py`, ...):

### Added
- Installable package with a single import (`import submov`), type hints and a `py.typed` marker.
- Exact gradient of the cost function, used by default: fits are 4–72× faster depending on the
  number of submovements and dimensions (40× on the benchmark set).
- `seed=` argument on every decomposition function for reproducible fits.
- `gradient="finite-difference"` to run the optimiser the way the scripts did.
- `MinimumJerkObjective`, `reconstruct_velocity`, `submovement_velocities`,
  `parameters_as_matrix` and `plotting.plot_decomposition`.
- `verbose=` on the windowed functions; progress also goes to the `submov.windows` logger.
- Test-suite (unit, ground-truth recovery, equivalence with the old code, reference errors for
  one half cycle fitted with one to four submovements), benchmarks, documentation site.
- Three runnable examples in `examples/`, each saving a figure.

### Changed
- One N-dimensional cost function replaces three near-identical copies; its value agrees with
  the old code to rounding error (largest relative difference 1.8e-15 over 5,000 random
  evaluations).
- Windowed functions are silent unless `verbose=True`.
- `plot_position` and `plot_velocity` return the figure and accept `show=False`;
  `plot_submovements_1d` and `plot_submovements_3d` return their axes.
- Input validation: wrong `vel` shapes, empty or non-increasing `time`, an empty
  `submovement_range` and a non-positive `window_size` raise `ValueError`.
- The optimiser no longer catches every exception raised during a restart.
- `load_tablet_csv_directory` gained `cutoff_hz` and `filter_order`, skips trials with fewer
  than 10 pen-down samples with a warning (they used to crash the filter) and requires digits
  after `block` and `trial` in file names.

### Fixed
- Modules mixed absolute and relative imports and could not be imported together.
- A one-element `submovement_range` crashed (NumPy 2) or silently found nothing (NumPy 1).
- A window too short for every candidate count (e.g. `submovement_range=(2, 3)` and less than
  0.334 s left at the end of the recording) raised "All-NaN slice encountered"; such a window
  is now skipped.
- `validate_refactor.py` called the model functions with the time vector in the onset
  position, so its first test checked nothing but an array shape; it is replaced by the
  test-suite.

### Not changed, on purpose
- Defaults (`numRestarts=20`, `y_rng=(0.1, 5.0)`, the 0.05 / 0.1 acceptance thresholds), the
  tangential-speed term of the 2D/3D cost and the window-advance rule are those of the old
  code. Their consequences are measured in the documentation ("Validation" and "Known
  limitations").
