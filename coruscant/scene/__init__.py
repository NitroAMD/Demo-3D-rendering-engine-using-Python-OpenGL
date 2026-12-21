"""
Procedural 3D city geometry, spaceship meshes, and mathematical animation.
"""

from coruscant.scene.city import CityData, CityStats, generate_city
from coruscant.scene.primitives import build_spaceship_mesh
from coruscant.scene.animation import (
    CameraState,
    ShipState,
    TrafficSystem,
    evaluate_camera,
)

__all__ = [
    "CityData",
    "CityStats",
    "generate_city",
    "build_spaceship_mesh",
    "CameraState",
    "ShipState",
    "TrafficSystem",
    "evaluate_camera",
]
