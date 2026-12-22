from foxes.core import GroundModel


class NoGround(GroundModel):
    """Wake evaluation without ground effects.

    Attributes
    ----------
    preserves_wake_support : bool
        No images or displacement are introduced; the original wake
        support and threshold contours remain valid.
    """

    preserves_wake_support = True
