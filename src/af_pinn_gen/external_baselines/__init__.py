"""Adapters for independently published external ECG generators.

The model definitions are imported from their official repositories at run
time.  Nothing in this package reuses the CVAE-PINN generator or its losses.
"""

from .common import ExternalSignalDataset, load_dataset_metadata

__all__ = ["ExternalSignalDataset", "load_dataset_metadata"]

