"""Transport a witnessed primitive's motion to a query pose in the same graph cell."""

import numpy as np


def transport_motion(origin, origin_yaw, start, start_yaw, end, end_yaw):
    """Apply the recorded body-relative displacement at the query pose."""
    angle = np.deg2rad(origin_yaw - start_yaw)
    dx, dy = (end - start).T
    c, s = np.cos(angle), np.sin(angle)
    moved = origin + np.column_stack((c * dx - s * dy, s * dx + c * dy))
    return moved, (origin_yaw + end_yaw - start_yaw) % 360
