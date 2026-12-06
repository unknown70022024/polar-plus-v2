"""ppv2 -- the polar-plus-v2 production pipeline.

Layers, kept apart on purpose:

    field.py     L1  six GCC variables -> one column field
    mosaic.py    L1  one granule -> whole-globe uint8 code planes, in bands
    operator.py  L2  column field -> reflectance (closed form, no pixels)
    pack.py      the transport encoding, and only that
    cube.py      the projection the renderer expects, both directions
    build.py     all of the above -> files + root.json + metrics.json

Nothing in L1 or L2 knows about 8-bit codes, cube faces or file formats; those
live in pack/cube/build.  That separation is what lets the operator move into
the renderer without the data changing shape.
"""
__all__ = ["build", "config", "cube", "fetch", "field", "health", "mosaic",
           "operator", "pack", "publish", "reader"]
