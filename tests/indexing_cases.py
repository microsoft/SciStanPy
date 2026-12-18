# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Systematic enumeration of NumPy indexing patterns for the indexing tests.

Each pattern combines, for every indexed dimension, one of: a non-negative or
negative integer; a slice (full, open start or stop, negative bounds, stop equal
to or beyond the dimension size, length one, empty, or with a positive or
negative step); or a one-dimensional integer array (with negative and repeated
entries, or of length one). Patterns index leading or trailing dimensions (the
rest are covered by an ellipsis or left implicit) and are combined with new axes
(``None``) and ellipses at every position.
"""

import itertools
import warnings

import numpy as np

SHAPES = [(5,), (3, 4), (1, 4), (4, 1), (2, 3, 4), (3, 1, 4), (2, 1, 3, 1)]


def dim_options(size: int) -> list:
    """All kinds of index for one dimension of the given size."""
    options = [
        0,
        -1,
        slice(None),
        slice(0, size),
        slice(0, 100),
        slice(-100, None),
        slice(size, None),  # Empty
        slice(None, None, -1),
    ]
    if size > 1:
        options += [
            size - 1,
            -size,
            slice(1, None),
            slice(None, -1),
            slice(-2, None),
            slice(1, 2),
            slice(None, None, 2),
            slice(1, None, 3),
            np.array([size - 1, 0]),
            np.array([0, 0, -1]),
            np.array([1]),
        ]
    else:
        options += [np.array([0]), np.array([-1, 0])]
    return options


def _with_structure(index: tuple) -> list[tuple]:
    """The index plus variants with a new axis or an ellipsis inserted."""
    variants = [index]
    for position in range(len(index) + 1):
        variants.append(index[:position] + (None,) + index[position:])
        variants.append(index[:position] + (Ellipsis,) + index[position:])
    return variants


def all_patterns(shape: tuple) -> list[tuple]:
    """Index tuples combining every option for leading and for trailing dimensions."""
    patterns = []
    for n_indexed in range(len(shape) + 1):
        leading = itertools.product(*(dim_options(size) for size in shape[:n_indexed]))
        for index in leading:
            patterns.extend(_with_structure(tuple(index)))

        # Indices for trailing dimensions follow an ellipsis
        trailing = itertools.product(
            *(dim_options(size) for size in shape[len(shape) - n_indexed :])
        )
        for index in trailing:
            index = tuple(index)
            patterns.append((Ellipsis,) + index)
            for position in range(len(index) + 1):
                patterns.append(
                    (Ellipsis,) + index[:position] + (None,) + index[position:]
                )
    return patterns


def sample_patterns(shape: tuple, max_patterns: int = 110000) -> list[tuple]:
    """All patterns for the shape, or a reproducible random subset if there are
    more than ``max_patterns``."""
    patterns = all_patterns(shape)
    if len(patterns) <= max_patterns:
        return patterns
    keep = np.random.default_rng(0).choice(len(patterns), max_patterns, replace=False)
    return [patterns[i] for i in sorted(keep)]


def numpy_result(value: np.ndarray, index: tuple):
    """NumPy's result, or None if NumPy rejects the index."""
    try:
        with warnings.catch_warnings():
            # Out-of-bound arrays in empty results will become errors
            warnings.simplefilter("ignore", DeprecationWarning)
            return value[index]
    except IndexError:
        return None


def describe(index: tuple) -> str:
    """Readable representation of an index tuple."""

    def one(ind):
        if ind is None:
            return "None"
        if ind is Ellipsis:
            return "..."
        if isinstance(ind, slice):
            parts = ["" if v is None else str(v) for v in (ind.start, ind.stop)]
            text = ":".join(parts)
            return text + ("" if ind.step is None else f":{ind.step}")
        if isinstance(ind, np.ndarray):
            return f"[{','.join(map(str, ind.tolist()))}]"
        return str(ind)

    return "(" + ", ".join(one(ind) for ind in index) + ")"


def unsupported_reason(index: tuple, shape: tuple, result: np.ndarray) -> str | None:
    """Why IndexParameter rejects a pattern that NumPy accepts, or None."""
    if result.size == 0:
        return "empty"
    if any(isinstance(ind, slice) and (ind.step or 1) < 0 for ind in index):
        return "negative step"

    # Advanced indices (integer arrays and the integers combined with them)
    arrays = [i for i, ind in enumerate(index) if isinstance(ind, np.ndarray)]
    if len(arrays) > 1:
        return "multiple arrays"
    if arrays:
        advanced = [
            i for i, ind in enumerate(index) if isinstance(ind, (int, np.ndarray))
        ]
        if advanced != list(range(advanced[0], advanced[-1] + 1)):
            return "separated advanced indices"

        # Dimension of the parameter indexed by the array
        n_real = sum(1 for ind in index if ind is not None and ind is not Ellipsis)
        dim = 0
        for ind in index[: arrays[0]]:
            if ind is Ellipsis:
                dim += len(shape) - n_real
            elif ind is not None:
                dim += 1
        if shape[dim] == 1 and len(index[arrays[0]]) > 1:
            return "repeated singleton"
    return None
