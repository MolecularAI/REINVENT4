"""Servers that keep a REINVENT process alive between requests.

Sampling itself lives in ``sampling_service``. Each transport is a module in
this package. ``reinvent`` and ``reinvent_server --start`` load
``reinvent.servers.<type>`` (``<type>`` defaults to ``tcp``). ``parse_server``
reads the ``[server]`` table, and ``serve`` runs with the values it returns.
A module without ``parse_server`` receives the table as the third argument of
``serve``.

``python -m reinvent.servers`` and ``reinvent_server`` start, query, and stop
a server. ``--status`` and ``--stop`` load that same module. It adds its own
options through ``add_control_arguments`` and implements ``status`` and
``stop``. ``describe`` returns the address printed in those messages. The TCP
server is ``reinvent.servers.tcp``.
"""
