"""Guided-TFM: Small-Model-Guided Tabular Foundation Models."""

from .backbones import get_device, sync_device, make_tfm_model

__all__ = ["get_device", "sync_device", "make_tfm_model"]
