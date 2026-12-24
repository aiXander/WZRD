"""Run by h3.py: `on_wall.py SHOW MEDIA OUT [MEDIA OUT ...]` writes what the audience sees when MEDIA is sent as light.
The wall is the show's own (photos, regions, saved calibration, wall correction), whichever show the app has open."""
import asyncio
import sys

import wzrd_mcp.server  # noqa: F401  first: the tool modules import each other through it
from wzrd.wall_model import simulate
from wzrd_mcp import project
from wzrd_mcp.light_tools import show_wall

show, *files = sys.argv[1:]
project.call_project.set(show)
wall = asyncio.run(show_wall())
try:
    for media, out in zip(files[::2], files[1::2]):
        simulate(media, wall.model, out)
finally:
    wall.model.close()
