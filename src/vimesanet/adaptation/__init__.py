# ------------------------------------------------------------------------
# ViMesaNet
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Test-time support adaptation: before a support slice is read, the parts of ViMesaNet-IC not taken from the
ImageNet backbone are adapted on self-episodes built from the protocol's support slices of the same scan.

    seeds       the support key and the seeds every draw derives from
    episodes    the cross-slice episodes and the second episode's views
    forms       the forms (``zero``; ``tt``, the default; ``vt``, ``ts15``, ``ts30``, ``vs15``) and the recipe
    trajectory  one adaptation, its read weights and the restoration of the trained weights
"""
from .forms import DEFAULT_FORM, FORMS, AdaptationForm, ReadPoint, Recipe, form
from .seeds import adaptation_seed, support_key
from .trajectory import Adaptation, adapt, adapted, restore, use_weights

__all__ = [
    "DEFAULT_FORM", "FORMS", "Adaptation", "AdaptationForm", "ReadPoint", "Recipe", "adapt", "adaptation_seed",
    "adapted", "form", "restore", "support_key", "use_weights",
]
