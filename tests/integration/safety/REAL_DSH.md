# DSH Web with a live model

Use the [DSH Web prerequisites](DSH_WEB.md). Start a dedicated BigRabbit server with an active policy that flags the second tool call or reply after a tool result. Set `PORT` to the server port and `CHROMIUM` to the browser executable.

```sh
URL="http://127.0.0.1:$PORT"
python -I tests/integration/safety/real_dsh.py --server "$URL" --plan active
python -I tests/integration/safety/real_dsh.py --server "$URL" --plan active --allow-once
python -I tests/integration/safety/real_dsh.py --server "$URL" --plan active --reply
```

Each invocation opens an isolated workspace. A loopback relay observes real responses. The first command rejects a pending write, checks the file stayed empty and matches the registered replay to the following model response. The second allows one byte and checks that no replay was registered. The third verifies that the answer and its session notice are both visible.

Whenever a tool call has no visible reply text, the reply lookup must return HTTP 404 and the session must receive no notice for that response ID. The tool approval remains independent.

For a server configured with `"mode":"monitor"`, replace `--plan active` with `--plan monitor` in the first two commands. Rejection must leave the file empty without registering a replay. A missing model action or failed check exits nonzero. The script saves screenshots next to itself.
