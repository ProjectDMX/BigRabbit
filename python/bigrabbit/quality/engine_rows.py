"""Teacher-forced logprob capture through the engine's DMI logits.

Heavy imports (torch, bigrabbit.llm, bigrabbit.dmi) happen inside the function
so the metric core, schema and mirror test stay importable without torch or a
GPU. This module is the "engine backend" of the gate: it prefills
prompt + continuation as one request and reads the logits row at every
continuation position, which is exactly teacher forcing.

The callback pattern follows docs/logit-readouts.md#observe-generation: the
worker lends one packed logits tensor; ``layout.token_ranges`` gives each
request's zero-based input positions ``[start, end)``, and the row at input
position ``p`` predicts token ``p + 1``.
"""
from __future__ import annotations

import torch


def capture_positions(model_path: str, requests: list[dict], topk: int,
                      max_seq_len: int) -> list[dict]:
    """One entry per request, in request order.

    Each request dict carries:
      ``text``        the full prompt + continuation text to prefill,
      ``targets``     {input_position: token_id} to read the logprob of,
      ``probes``      {input_position: [token_id, ...]} to read logprobs of.
    Each returned entry maps input position -> dict with ``argmax_id`` and
    ``argmax_logprob`` (full-vocabulary), plus ``topk_ids`` / ``topk_logprobs``
    (descending) when top-k was requested, and ``target_logprob`` /
    ``probe_logprobs`` when those positions were asked for.
    """
    from bigrabbit.core import SamplingParams
    from bigrabbit.dmi import observe_final_logits
    from bigrabbit.llm import LLM

    holder: dict = {}
    results: list[dict] = []

    def callback(layout, logits, *, verify):
        rows_out = {}
        for _uid, offset, (start, end) in zip(layout.uids, layout.dim0_offsets,
                                              layout.token_ranges, strict=True):
            for j in range(end - start):
                pos = start + j
                wanted = (pos in holder["targets"] or pos in holder["probes"]
                          or holder["want_topk"])
                if not wanted:
                    continue
                row = logits[offset + j]
                lp = torch.log_softmax(row, dim=-1, dtype=torch.float32)
                entry = {}
                best = int(lp.argmax())
                entry["argmax_id"] = best
                entry["argmax_logprob"] = float(lp[best])
                if holder["want_topk"]:
                    k = min(topk, lp.shape[-1])
                    vals, ids = torch.topk(lp, k, dim=-1)
                    entry["topk_ids"] = ids.tolist()
                    entry["topk_logprobs"] = vals.tolist()
                if pos in holder["targets"]:
                    entry["target_logprob"] = float(lp[holder["targets"][pos]])
                if pos in holder["probes"]:
                    entry["probe_logprobs"] = lp[holder["probes"][pos]].tolist()
                rows_out[pos] = entry
        holder["rows"] = rows_out

    llm = LLM(model_path=model_path, max_seq_len_override=max_seq_len,
              max_running_req=1, moe_cache_auto=True)
    try:
        with observe_final_logits(callback):
            for request in requests:
                holder["targets"] = request["targets"]
                holder["probes"] = request["probes"]
                holder["want_topk"] = request.get("want_topk", True)
                holder["rows"] = {}
                llm.generate([request["text"]], SamplingParams(max_tokens=0))
                results.append(holder["rows"])
    finally:
        llm.shutdown()
    return results