# submov

Decompose movements into **minimum-jerk submovements** in one, two or three dimensions.

Given a velocity recording, `submov` finds the onset, duration and amplitude of the
bell-shaped submovements whose sum best reproduces it, either for a single movement or, with a
sliding window, for a long recording.

![Example decomposition](img/example_fit.png)

```python
import numpy as np
from submov import decompose_2d

error, parameters, fit = decompose_2d(time, velocity, num_submovements=2, seed=0)
parameters.reshape(-1, 4)       # one row per submovement: onset, duration, Ax, Ay
```

* [Getting started](quickstart.md) — install and first decomposition.
* [How it works](concepts.md) — the model, the cost and the search.
* [Validation and benchmarks](validation.md) — how well known submovements are recovered, how
  the package compares with the code it replaces, and how much faster it is.
* [Known limitations](limitations.md) — read this before interpreting results.
* [API reference](api/decompose.md).

## Where the method comes from

The decomposition follows the MATLAB/Python
[submovements toolbox](https://github.com/JasonFriedman/submovements) by Jason Friedman. See
`NOTICE.md` in the source distribution for the relation to that code and for the licence.
For background on why this kind of decomposition has local minima, see Rohrer & Hogan,
"Avoiding spurious submovement decompositions: a globally optimal algorithm" (2003).
