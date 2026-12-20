# HTTP arrival timing

[The streaming client](../http_prefill_churn.py) timestamps each server-sent
event when the response iterator yields a line. A separate thread serializes
and writes the records. The client drains the queue before exiting and reports
writer errors to the caller.

Run this CPU check from the repository root. It starts a local HTTP stub,
pauses the reader of standard output and checks that the client keeps receiving
events. It also checks the request, stats and trace records for completeness.

```bash
python benchmarks/serving/http_churn_async/selfcheck.py \
  --client benchmarks/serving/http_prefill_churn.py
```

Use `--output-dir DIR` to choose where to store the evidence. To check a client
that writes synchronously, pass its path and add `--expect-blocked`. JSON parsing
and thread scheduling can still affect arrival times during a real server run.
