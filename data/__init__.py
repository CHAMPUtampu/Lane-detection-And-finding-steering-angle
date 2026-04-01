"""
WeatherLane-Net data pipeline.

Modules:
    download_dataset  - Download and load the Udacity self-driving dataset
    generate_weather  - Synthetic weather augmentation functions
    prepare_dataset   - Orchestrate full dataset preparation and tf.data pipeline
"""

from data.download_dataset import load_data
from data.generate_weather import (
    add_clear,
    add_shadow,
    add_rain,
    add_night,
    add_fog,
    generate_weather_dataset,
)

__all__ = [
    "load_data",
    "add_clear",
    "add_shadow",
    "add_rain",
    "add_night",
    "add_fog",
    "generate_weather_dataset",
]
