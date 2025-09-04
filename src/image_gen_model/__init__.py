"""
Image Generation Model Package

A comprehensive package for creating and fine-tuning image generation models
using Stable Diffusion and other diffusion models.
"""

__version__ = "0.1.0"
__author__ = "Brian Elion"

from .generator import ImageGenerator
from .trainer import ModelTrainer
from .config import Config

__all__ = ["ImageGenerator", "ModelTrainer", "Config"]
