"""VFX Studio 2.0 E2 - scene intelligence (camera motion, depth, segmentation, feasibility).

E2-A starts with the conventional camera-motion analyser (OpenCV only, no new dependencies); model-based capabilities
(depth, video segmentation, learned point tracking) are added only after their benchmark and an owner-approved,
isolated environment. Nothing here writes into the originals or any protected path."""
