"""Start a long-running server from a REINVENT config."""

from __future__ import annotations

import importlib


def run_server(input_config: dict, device, tb_logdir: str = None, *args, **kwargs):
    """Load one server implementation and serve until it stops.

    ``input_config["server"]["type"]`` selects the module under
    ``reinvent.servers`` (default ``tcp``). ``parse_server`` reads the
    ``[server]`` table and ``serve`` is called with the values it returns.
    A module without ``parse_server`` receives the table as the third
    argument of ``serve``. The remaining sections are the sampling configuration.
    """

    server_cfg = dict(input_config.get("server") or {})
    kind = server_cfg.get("type") or "tcp"
    sampling = {key: value for key, value in input_config.items() if key != "server"}

    try:
        module = importlib.import_module(f"reinvent.servers.{kind}")
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"Unknown server type {kind!r}") from exc

    serve = getattr(module, "serve", None)
    if serve is None:
        raise RuntimeError(f"Server {kind!r} does not provide serve()")

    parse_server = getattr(module, "parse_server", None)
    if parse_server is None:
        serve(sampling, device, server_cfg)
        return

    serve(sampling, device, **parse_server(server_cfg))
