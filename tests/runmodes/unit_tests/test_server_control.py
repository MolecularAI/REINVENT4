"""The server command dispatches to the module named by the server type."""

import sys
import types

import pytest

from reinvent.runmodes.server import run_server
from reinvent.servers.control import main_script, _parse


def _install_demo():
    demo = types.ModuleType("reinvent.servers.demo")
    seen = {}

    def add_control_arguments(parser):
        parser.add_argument("--socket", required=True)

    def status(args):
        seen["status"] = args.socket
        return {"running": True, "location": args.socket, "error": None}

    def stop(args):
        seen["stop"] = args.socket

    def describe(args):
        return args.socket

    demo.add_control_arguments = add_control_arguments
    demo.status = status
    demo.stop = stop
    demo.describe = describe
    sys.modules[demo.__name__] = demo
    return seen


def test_status_uses_the_selected_server_options(capsys):
    seen = _install_demo()
    main_script(["--status", "--type", "demo", "--socket", "/tmp/reinvent.sock"])
    assert seen["status"] == "/tmp/reinvent.sock"
    assert "demo server accepting connections at /tmp/reinvent.sock" in capsys.readouterr().out


def test_stop_uses_the_selected_server_options(capsys):
    seen = _install_demo()
    main_script(["--stop", "--type", "demo", "--socket", "/tmp/reinvent.sock"])
    assert seen["stop"] == "/tmp/reinvent.sock"
    assert "Stop request sent to demo server at /tmp/reinvent.sock" in capsys.readouterr().out


def test_unknown_server_type_is_rejected():
    with pytest.raises(SystemExit, match="Unknown server type 'missing'"):
        main_script(["--status", "--type", "missing"])


def test_tcp_status_requires_its_own_port():
    with pytest.raises(SystemExit):
        main_script(["--status", "--type", "tcp"])


def test_package_main_checks_the_tcp_address(capsys):
    from reinvent.servers.__main__ import main

    with pytest.raises(SystemExit) as caught:
        main(["--status", "--type", "tcp", "--host", "127.0.0.1", "--port", "1"])
    assert caught.value.code == 1
    assert "127.0.0.1:1" in capsys.readouterr().err


def test_tcp_status_reports_the_socket_address(capsys):
    with pytest.raises(SystemExit) as caught:
        main_script(["--status", "--type", "tcp", "--host", "127.0.0.1", "--port", "1"])
    assert caught.value.code == 1
    assert "127.0.0.1:1" in capsys.readouterr().err


def test_start_accepts_a_config_without_status_options():
    args = _parse(["--start", "configs/server.toml", "--type", "demo"])
    assert args.type == "demo"
    assert args.start.name == "server.toml"


def test_run_server_passes_the_whole_server_section(monkeypatch):
    received = {}

    def serve(sections, device, server):
        received["sections"] = sections
        received["device"] = device
        received["server"] = server

    monkeypatch.setattr(
        "reinvent.runmodes.server.importlib.import_module",
        lambda name: types.SimpleNamespace(serve=serve),
    )
    run_server(
        {
            "run_type": "server",
            "parameters": {"num_smiles": 2},
            "server": {"type": "demo", "socket": "/tmp/reinvent.sock"},
        },
        "cpu",
    )
    assert received["device"] == "cpu"
    assert received["server"] == {"type": "demo", "socket": "/tmp/reinvent.sock"}
    assert received["sections"]["parameters"]["num_smiles"] == 2
    assert "server" not in received["sections"]


def test_run_server_calls_parse_server_before_serve(monkeypatch):
    received = {}

    def parse_server(server):
        return {"endpoint": server["socket"]}

    def serve(sections, device, endpoint):
        received["endpoint"] = endpoint
        received["num_smiles"] = sections["parameters"]["num_smiles"]

    monkeypatch.setattr(
        "reinvent.runmodes.server.importlib.import_module",
        lambda name: types.SimpleNamespace(serve=serve, parse_server=parse_server),
    )
    run_server(
        {
            "parameters": {"num_smiles": 2},
            "server": {"type": "demo", "socket": "/tmp/reinvent.sock"},
        },
        "cpu",
    )
    assert received == {"endpoint": "/tmp/reinvent.sock", "num_smiles": 2}


def test_tcp_parse_server_reads_host_and_port():
    from reinvent.servers.tcp import parse_server

    assert parse_server({"type": "tcp", "host": "127.0.0.1", "port": 8080}) == {
        "host": "127.0.0.1",
        "port": 8080,
    }
    assert parse_server(None) == {"host": "localhost", "port": 0}


def test_run_server_requires_serve(monkeypatch):
    monkeypatch.setattr(
        "reinvent.runmodes.server.importlib.import_module",
        lambda name: types.SimpleNamespace(),
    )
    with pytest.raises(RuntimeError, match="does not provide serve"):
        run_server({"server": {"type": "demo"}}, "cpu")
