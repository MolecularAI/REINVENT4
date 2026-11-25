"""Servers that keep a REINVENT process alive between requests.

Sampling itself lives in ``sampling_service``. Each transport is its own module
and is started on its own. The TCP server is ``reinvent.servers.tcp``.
"""
