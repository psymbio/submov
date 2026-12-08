"""Frozen copy of the pre-release implementation (December 2026 project snapshot).

These modules are the original code, byte-for-byte, except that the sibling
imports were made relative so the folder can be imported as a package
(the original mixed ``from decompose import ...`` and
``from .constraints import ...``, which cannot both work).

They exist only so the test-suite and the benchmarks can check that the
released package computes the same thing as the code it replaced.  Do not edit
them and do not ship them: they are excluded from the wheel.
"""
