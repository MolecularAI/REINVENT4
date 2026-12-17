TCP server
==========

Purpose
-------

This contributed TCP server runs REINVENT configurations in one long-lived
process, so repeated calls skip the lengthy import of large packages.  It
ships with the repository, outside the installed `reinvent` package, and
calls `reinvent.Reinvent.main`.  Run it from the repository root.

Each connection sends one JSON document with the same keys as a TOML run
file and receives one JSON response.  Connections are accepted concurrently,
and one configuration runs at a time.  The response is written only after the
run finishes, so the connection stays open for the whole job.

> [!WARNING]
> A long-lasting run may cause the client socket to time out before a
> response is sent.

For `run_type` `sampling`, `parameters.output_file` is set to null when the
request omits it.  The sampled molecules are then returned on the socket and
no CSV file is written.

Start, stop, and query the server from the repository root:

```shell
python -m contrib.server --server-start --host localhost --port 5000
python -m contrib.server --server-status --host localhost --port 5000
python -m contrib.server --server-stop --host localhost --port 5000
```

`example_request.json` in this directory is a sampling request.
`parameters.model_file` only gives an example of pathname: it's value must
be adjusted according to the actual location of the model's file.

```shell
cat contrib/server/example_request.json | nc localhost 5000
```

A successful sampling response has `"status": "SUCCESS"` and a `molecules`
list.  Other run types return `"status": "SUCCESS"` only.  A failed response
has `"status": "ERROR"`, plus `error_code` and `error_message`.


Tests
-----

The tests live in `contrib/tests/server`.  Run them from the repository root:

```shell
python -m pytest contrib/tests/server --device cpu
```

The unit tests need no model file.  The integration test loads
`example_request.json` and resolves `parameters.model_file` from the
repository root.  The integration test is skipped when the
model file is missing. 
