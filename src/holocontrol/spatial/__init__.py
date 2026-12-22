"""Distance and obstacles from any mix of sensors.

``readings`` turns each sensor's data into a ``RangeReading`` in the vehicle's
frame; ``obstacles`` fuses readings without knowing what produced them. To add
a sensor, write an adapter that yields readings (``sensors``) and list it in a
rig file (``rig``).

Pure: no clock, no OS, no camera, and nothing here may influence the mouse
(both enforced by tests/test_spatial_core.py).
"""
