from enum import Enum


class ControlAction(str, Enum):
    """Actions available to the runtime controller."""

    CONTINUE = "continue"
    REDIRECT = "redirect"
    DOWNGRADE = "downgrade"
    STOP = "stop"
