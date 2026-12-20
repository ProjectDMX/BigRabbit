"""Complete one model forward, including asynchronous expert work."""
from bigrabbit.core import get_global_ctx


def forward_model(model):
    logits = model.forward()
    ctx = get_global_ctx()
    if ctx.moe_offload_cache is not None:
        ctx.moe_offload_cache.join_admissions()
    batch = ctx.batch
    if ctx.mtp_runtime is not None and batch.draft_experts is None and not batch.is_speculative_verify:
        if batch.is_decode_only:
            ctx.mtp_runtime.advance_decode(batch, batch.draft_features)
        else:
            ctx.mtp_runtime.advance(batch, batch.draft_features)
    if ctx.draft_context is not None:
        ctx.draft_context.flush(ctx.batch)
    return logits
