"""Vercel autodiscovery entrypoint for the MARS ASGI app.

Import does not invoke inference. Vercel Functions are stateless; do not
run background workers or treat in-process counters as durable data.
"""
from mars_api import app
