# Examples

Each script builds a synthetic movement with a known answer, decomposes it, prints the result
and saves a figure to `examples/figures/`.

```bash
pip install submov
python examples/01_single_movement.py     # one 2D movement, three submovements
python examples/02_long_recording.py      # a 10 s recording, sliding window
python examples/03_half_cycle.py          # one half cycle fitted with 1 to 4 submovements
```

Add `--no-show` to save the figure without opening a window, and `--output DIR` to save it
somewhere else. To use your own data, replace the lines that build `time` and `velocity`.
