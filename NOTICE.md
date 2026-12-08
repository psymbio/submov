# Origin and licence

`submov` is a cleaned-up, tested and accelerated packaging of the Python submovement
decomposition code whose module layout (`decompose.py`, `windows.py`, `plotting.py`,
`metrics.py`, `experimental_data_loader.py`, `movement_decompose_2d.py`) matches the `python`
folder of

    https://github.com/JasonFriedman/submovements   (Jason Friedman; GPL-3.0)

which is itself a port of the MATLAB toolbox in the same repository.

Because that repository is distributed under the GNU General Public License version 3, this
package is distributed under the same licence (see `LICENSE`). If you hold the copyright of
all of the code, or have the upstream author's agreement, you are free to choose a different
licence: change `license` in `pyproject.toml`, replace `LICENSE` and edit this file.

`tests/legacy_reference/` contains the pre-release modules verbatim (imports aside) and is
covered by the same licence.

**Before publishing, the maintainer should confirm this origin statement.**
