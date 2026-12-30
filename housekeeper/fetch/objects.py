"""The three objects the person can ask for, and where they can be in the house.

Objects are NOT part of the MuJoCo model. They are only drawn (see visuals.py), because the LiDAR beams hit
any visible geom, even without collisions: a new geom could change what the navigation policy sees.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from housekeeper.envs.house_world import HOME_POSE, HouseWorld

LAYOUT_STREAM = 7001   # own random stream: the person and the obstacles of a seed do not change


class ObjectId(Enum):
    WATER = "WATER"
    REMOTE = "REMOTE"
    BOOK = "BOOK"


SPANISH = {ObjectId.WATER: "la botella de agua", ObjectId.REMOTE: "el mando de la tele", ObjectId.BOOK: "el libro"}


@dataclass(frozen=True)
class Site:
    """A place on a piece of furniture, and the floor point from which the robot reaches it."""

    name: str
    spanish: str
    position: tuple[float, float, float]
    stand: tuple[float, float]


SITES: tuple[Site, ...] = (
    Site("counter_right", "la encimera", (-3.75, -4.98, 0.90), (-3.75, -4.45)),
    Site("counter_left", "la encimera", (-4.75, -4.98, 0.90), (-4.75, -4.45)),
    Site("dining_table", "la mesa del comedor", (2.25, -3.20, 0.77), (1.65, -3.20)),
    Site("coffee_table", "la mesa del salón", (-3.40, 3.50, 0.44), (-3.40, 2.95)),
    Site("tv_stand", "el mueble de la tele", (-3.00, 1.57, 0.50), (-3.00, 2.05)),
    Site("nightstand", "la mesilla", (3.00, 5.08, 0.54), (2.45, 4.95)),   # not from the front: the person may be by the bed
)
DEFAULT_LAYOUT = {ObjectId.WATER: "counter_right", ObjectId.REMOTE: "tv_stand", ObjectId.BOOK: "nightstand"}


def site(name: str) -> Site:
    return next(s for s in SITES if s.name == name)


def reachable_sites(world: HouseWorld) -> list[Site]:
    """Sites the robot can get to with the obstacles of this episode."""
    grid = world.robot_grid
    return [s for s in SITES if grid.all_reachable(HOME_POSE[:2], [s.stand])]


def place_objects(world: HouseWorld, seed: int, randomize: bool = True) -> dict[ObjectId, Site]:
    """One different site per object. The same seed always gives the same places."""
    sites = reachable_sites(world)
    if len(sites) < len(ObjectId):
        raise RuntimeError(f"seed {seed}: only {len(sites)} reachable places for {len(ObjectId)} objects")
    if not randomize and all(site(n) in sites for n in DEFAULT_LAYOUT.values()):
        return {o: site(n) for o, n in DEFAULT_LAYOUT.items()}
    rng = np.random.default_rng([LAYOUT_STREAM, seed])
    return {o: sites[i] for o, i in zip(ObjectId, rng.permutation(len(sites)))}
