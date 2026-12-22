"""Commands for ground, sea and air vehicles, limited by what sensors show.

``governor`` is the only way to a vehicle: it may slow or stop a command, never
add to it. Pure: no clock and no devices (enforced by tests/test_vehicle.py).
"""
