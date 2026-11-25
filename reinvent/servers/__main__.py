"""This package is a collection of servers, not a server itself."""

import sys

sys.exit(
    "reinvent.servers has no default server.\n"
    "Start the TCP sampling server with: python -m reinvent.servers.tcp config.json"
)
