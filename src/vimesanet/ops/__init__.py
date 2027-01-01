# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Numerical operators: spatial scans, the affine scan, the conjugate-gradient solver, the Mesa recurrence and the
exact ridge solve."""
from .mesa import BACKENDS, mesa_sequence
from .ridge import cholesky_or_nan, ridge_solve
from .scan import COLUMN_PAIR, DIRECTIONS, ROW_PAIR, affine_scan, inverse_spatial_scan, spatial_scan
from .solvers import conjugate_gradient, conjugate_gradient_operator

__all__ = [
    "BACKENDS",
    "COLUMN_PAIR",
    "DIRECTIONS",
    "ROW_PAIR",
    "affine_scan",
    "cholesky_or_nan",
    "conjugate_gradient",
    "conjugate_gradient_operator",
    "inverse_spatial_scan",
    "mesa_sequence",
    "ridge_solve",
    "spatial_scan",
]
