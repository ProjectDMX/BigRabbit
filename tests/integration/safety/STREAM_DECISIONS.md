# Terminal decisions for streamed tools

The interruption probe uses explicit monitoring mode so the first call is visible during generation. Use a dedicated local Qwen4-35B-A3B server with layer 19 available. The test reads the next report from a shared directory and deliberately fails one request at a time. Keep other clients off this server. No tool runs.

Set `MODEL` to the checkpoint path. From the repository root, create an empty directory and start the server.

```sh
D=$(mktemp -d)
echo "$D"
python tests/integration/safety/stream_fault.py "$D"
PYTHONPATH="$D${PYTHONPATH:+:$PYTHONPATH}" br serve --model "$MODEL" --port 1919 --safety-config "$D/plan.json"
```

Once the server is ready, set D to that directory in another terminal and run the following command.

```sh
python3 tests/integration/safety/stream_decisions.py --server http://127.0.0.1:1919 --report "$D/requests.jsonl"
```

The client interrupts streams on Chat Completions, Messages and Responses.
It checks that callers waiting for a tool decision receive a result after
a disconnect or probe error.

## Per-call replay

Use the generated `active.json` plan on a separate server with a model that can emit two parallel calls in one response. Its synthetic thresholds exercise replay following a tool result.

```sh
br serve --model "$MODEL" --port 1920 --safety-config "$D/active.json"
# In another terminal
python3 tests/integration/safety/tool_replay.py --server http://127.0.0.1:1920
```

The client rejects one of two tool calls and checks that replay changes only
the selected result in that session.

## Repeated tool after replay

Use the same active server. No generated tool is executed.

```sh
python3 tests/integration/safety/tool_halt.py --server http://127.0.0.1:1920
```

The command reports `NOT COVERED` if the model never repeats the blocked call.
