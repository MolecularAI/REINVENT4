"""Start, query, or stop a REINVENT server.

``python -m reinvent.servers`` is the same command as ``reinvent_server``.
"""

from reinvent.servers.control import main_script


def main(argv=None):
    main_script(argv)


if __name__ == "__main__":
    main()
