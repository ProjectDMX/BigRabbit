# Managing a model with `br daemon`

The daemon manages one model server at a time on control port 1900 by default.
Send inference requests to the model server, normally on port 1919.
[`br ctl`](../../../docs/cli.md#br-ctl) discovers the managed model through
the daemon and sends commands directly to the model's API. Use `--base-url`
to pin an address.

## Start and stop

[`br start`](../../../docs/cli.md#br-start) starts a local daemon when needed.
To run the daemon yourself, use a separate terminal or the
[systemd user service](br-daemon.service).

```bash
br daemon --host 127.0.0.1 --port 1900
```

In another terminal, set `MODEL` to a supported checkpoint with a matching
[Safety plan](../../../docs/safety.md#start).


```bash
br daemon start "$MODEL" --port 1919
br daemon status
br daemon health
br daemon stats
br daemon logs
```

Use `br daemon switch "$OTHER_MODEL"` to replace the model, or `br daemon stop`
to unload it. Both leave the daemon available for another start. To connect
to a different daemon, use `br daemon status --url http://127.0.0.1:1901`
or set `BIGRABBIT_DAEMON_URL`.

## Service lifecycle

The daemon runs the model in a separate process. It normally leaves the model
running when the daemon exits and reconnects on restart using the state in
`~/.bigrabbit/daemon`. Set `--state-dir` or `BIGRABBIT_DAEMON_DIR` to change that
directory. Use `--stop-serve-on-exit` to stop both processes together.

After a model crash, inspect `br daemon status` and `br daemon logs`.
Automatic restart requires `--auto-restart`. If final usage accounting fails,
a normal stop or switch preserves the running model. Use `--force` only for
recovery because the last part of the usage record may be lost.

## HTTP API

Set `BIGRABBIT_DAEMON_TOKEN` or pass `--token` to require the `X-BR-Token`
header on daemon endpoints except `GET /health`.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check the daemon itself. |
| `POST /engine/start`, `POST /engine/switch` | Supply `model`, optional `port` and an `args` array of server flags. |
| `POST /engine/stop`, `POST /shutdown` | Stop the model, or stop both the model and daemon. |
| `GET /engine/status` | Read the model, port, process ID and last exit code. |
| `GET /engine/health`, `GET /engine/stats` | Query the managed model's health and [runtime statistics](../../../docs/monitoring.md). |
| `GET /engine/logs` | Stream server events. Resume with `since` or `Last-Event-ID`. |
| `GET /engine/metrics` | Read host and GPU memory used by the model processes. |
| `GET /accounting/pending`, `POST /accounting/ack` | Retrieve final usage records and acknowledge each saved `receiptId`. |
| `POST /checkpoint/start`, `GET /checkpoint/status`, `POST /checkpoint/cancel` | Manage checkpoint conversion when enabled. |
| `POST /bench/run`, `GET /bench/profile` | Measure bandwidth or read the saved profile. |

Starting a conversion or bandwidth benchmark stops the current model first.
Conflicting starts and switches return HTTP 409 while the GPU job is active.
