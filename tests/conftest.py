# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared fixtures and configuration for SciStanPy test suite."""

import pytest

import scistanpy as ssp


@pytest.fixture(autouse=True)
def set_seed():
    """Set deterministic seeds before every test."""
    ssp.manual_seed(42)
    yield
