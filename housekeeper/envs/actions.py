"""The 7 high-level actions (kept in their own module to avoid circular imports)."""

from enum import IntEnum


class Action(IntEnum):
    APPROACH = 0
    FOLLOW = 1
    WAIT = 2
    OFFER_HELP = 3
    MOVE_AWAY = 4
    ALERT = 5
    RETURN_HOME = 6
