"""Expand per-request speculative metadata into fixed graph buffers; the greedy draft tail and
the greedy commit (acceptance, EOS, retained tokens, the MTP history's input rows and tails)."""

import triton
import triton.language as tl


@triton.jit
def query_layout_kernel(Starts, Cu, Tables, Tokens, Pages, Positions, Inputs, Out, Requests,
                        TableRows, TOKEN_WIDTH: tl.constexpr, PAGE_WIDTH: tl.constexpr,
                        BLOCK: tl.constexpr):
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    first, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    row = first + j
    active = row < end
    position = tl.load(Starts + req) + j
    table = tl.load(Tables + req).to(tl.int64)
    token = tl.load(Tokens + table * TOKEN_WIDTH + position, active, other=0)
    location = tl.load(Pages + table * PAGE_WIDTH + position, active, other=0)
    tl.store(Positions + row, position, active)
    tl.store(Inputs + row, token, active)
    tl.store(Out + row, location, active)
    tl.store(Requests + row, req, active)
    tl.store(TableRows + row, table, active)


@triton.jit(do_not_specialize=["TOKEN_STRIDE"], do_not_specialize_on_alignment=["Tables", "Counts"])
def store_tokens_kernel(Pool, Tables, Firsts, Tokens, Counts, WIDTH: tl.constexpr,
                        TOKEN_STRIDE, BLOCK: tl.constexpr, INDIRECT: tl.constexpr = False):
    if INDIRECT:
        Pool = tl.load(Pool).to(tl.pointer_type(tl.int32))
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    active = j < tl.load(Counts + req)
    table = tl.load(Tables + req).to(tl.int64)
    position = tl.load(Firsts + req) + 1 + j
    token = tl.load(Tokens + req * TOKEN_STRIDE + j, active, other=0)
    tl.store(Pool + table * WIDTH + position, token, active)


def prepare_query_kernels(tokens, pages, steps: int) -> None:
    """The eager draft and verify metadata launches sit outside the captured model."""
    # Zero-length rows prepare the CUDA launchers too, without reading or writing a token.
    i32 = tokens.new_zeros(2)
    i64 = i32.long()
    for shift in range(steps.bit_length() + 1):
        block = 1 << shift
        query_layout_kernel[(1,)](
            i32, i32, i32, tokens, pages, i32, i32, i32, i64, i64,
            tokens.shape[1], pages.shape[1], block)
        for tables in (i32, i64):  # draft and commit
            store_tokens_kernel[(1,)](tokens, tables, i32, i32, i32, tokens.shape[1], block, block)


@triton.jit
def verify_layout_kernel(Cu, ScratchCu, Live, Scratch, Rows, Write, Dst, Start,
                         WIDTH: tl.constexpr, DUMMY_ROW: tl.constexpr,
                         DUMMY_SLOT: tl.constexpr, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    first, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    live = first + j < end
    at = req * WIDTH + j
    tl.store(Rows + at, tl.minimum(first + j, tl.maximum(first, end - 1)), j < WIDTH)
    tl.store(Write + at, tl.where(live, first + j, DUMMY_ROW), j < WIDTH)
    scratch_first = tl.load(ScratchCu + req)
    slot = tl.load(Scratch + scratch_first + j, (j < WIDTH) & live, other=DUMMY_SLOT)
    tl.store(Dst + at, slot, j < WIDTH)
    tl.store(Start + req, tl.load(Live + req))


@triton.jit(
    do_not_specialize=["scratch"],
    do_not_specialize_on_alignment=["Cu", "Tables", "Slots", "Firsts", "Req", "Positions", "Flat", "Cmp", "Ring"],
)
def history_layout_kernel(Cu, Tables, Slots, Firsts,
                          Req, Positions, Flat, Cmp, Ring,
                          TABLE_WIDTH: tl.constexpr, RATIO: tl.constexpr,
                          scratch, SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    first, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    row = first + j
    active = row < end
    kept = end - first
    position = tl.load(Firsts + req) + j
    table, slot = tl.load(Tables + req), tl.load(Slots + req)
    tl.store(Req + row, req, active)
    tl.store(Positions + row, position, active)
    tl.store(Flat + row, table * TABLE_WIDTH + position + SHIFT, active)
    cmp = tl.where(position % RATIO == RATIO - 1, -1, scratch + table)
    tl.store(Cmp + row, cmp, active)
    ring = slot * RATIO + position % RATIO
    tl.store(Ring + row, tl.where((j < kept) & (j >= kept - RATIO), ring, -1), active)


@triton.jit
def greedy_draft_kernel(Logits, Tokens, RoundTokens, RoundConfidence, V, LOGIT_STRIDE, ROUND_STRIDE,
                        BLOCK: tl.constexpr):
    """Row ``r`` of the logits: its argmax (the first index on ties, as torch's) to
    ``Tokens[r]`` and ``RoundTokens[r * ROUND_STRIDE]``, that token's softmax probability to
    ``RoundConfidence[r * ROUND_STRIDE]``. Reduced in fp32 without a logits copy."""
    row = tl.program_id(0)
    base = Logits + row.to(tl.int64) * LOGIT_STRIDE
    offs = tl.arange(0, BLOCK)
    best = tl.full((BLOCK,), float("-inf"), tl.float32)
    best_idx = tl.full((BLOCK,), 2147483647, tl.int32)
    for start in range(0, V, BLOCK):
        idx = start + offs
        x = tl.load(base + idx, mask=idx < V, other=float("-inf")).to(tl.float32)
        take = x > best
        best_idx = tl.where(take, idx, best_idx)
        best = tl.where(take, x, best)
    row_max = tl.max(best, axis=0)
    token = tl.min(tl.where(best == row_max, best_idx, 2147483647), axis=0)
    total = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, V, BLOCK):
        idx = start + offs
        x = tl.load(base + idx, mask=idx < V, other=float("-inf")).to(tl.float32)
        total += tl.exp(x - row_max)
    tl.store(Tokens + row, token)
    tl.store(RoundTokens + row * ROUND_STRIDE, token)
    tl.store(RoundConfidence + row * ROUND_STRIDE, 1.0 / tl.sum(total, axis=0))


@triton.jit
def greedy_commit_kernel(Target, Proposals, Counts, Cu, Firsts, Limits, IgnoreEos, Eos, Pool, Tables,
                         Packet, Retained, NextStarts, Terminal, PROPOSAL_STRIDE, PACKET_STRIDE,
                         POOL_WIDTH: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    """Request ``req``'s greedy commit, bit for bit what ``greedy_accept`` + the EOS lookup +
    ``retain_tokens`` + ``store_tokens_kernel`` compute: ``Target`` is each verify row's
    argmax. Writes the packet row (output tokens | accepted | count), ``Retained``,
    ``NextStarts``, ``Terminal`` and the retained tokens into the pool ``Pool`` points at."""
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    col = j < WIDTH
    first, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    count = tl.load(Counts + req)
    proposal = tl.load(Proposals + req * PROPOSAL_STRIDE + j, col, other=-1)
    target = tl.load(Target + first + j, col & (first + j < end), other=-1).to(tl.int32)
    live = (j < count - 1) & (j < WIDTH - 1)
    accepted = tl.minimum(tl.min(tl.where((proposal == target) & live | (j >= WIDTH - 1), BLOCK, j), 0), WIDTH - 1)
    token = tl.sum(tl.where(j == accepted, target, 0), 0)
    output = tl.where(j == accepted, token, proposal)
    output = tl.where((j > accepted) | (count == 0), -1, output)
    accepted = tl.maximum(tl.sum(((output >= 0) & col).to(tl.int32), 0) - 1, 0)
    eos = tl.load(Eos + tl.maximum(output, 0), col, other=0) != 0
    eos = eos & (output >= 0) & (tl.load(IgnoreEos + req) == 0)
    eos_end = tl.min(tl.where(eos, j + 1, WIDTH + 1), 0)
    start = tl.load(Firsts + req)
    remain = tl.maximum(tl.load(Limits + req) - start - 1, 0)
    retained = tl.minimum(tl.minimum(accepted + 1, remain), eos_end)
    retained = tl.where(count > 0, retained, 0).to(tl.int32)
    output = tl.where(j >= retained, -1, output)
    terminal = (count == 0) | (retained >= remain) | (retained >= eos_end)
    packet = Packet + req * PACKET_STRIDE
    tl.store(packet + j, output, col)
    tl.store(packet + WIDTH, accepted)
    tl.store(packet + WIDTH + 1, count)
    tl.store(Retained + req, retained)
    tl.store(NextStarts + req, start + retained)
    tl.store(Terminal + req, terminal.to(tl.int8))
    pool = tl.load(Pool).to(tl.pointer_type(tl.int32))
    table = tl.load(Tables + req).to(tl.int64)
    tl.store(pool + table * POOL_WIDTH + start + 1 + j, output, j < retained)


@triton.jit
def mtp_commit_streams_kernel(Features, Tail, Streams, TokenToReq, Cu, Slots, WIDTH: tl.constexpr,
                              BLOCK: tl.constexpr):
    """Verify row ``row``'s MTP input streams: its request's tail state for the request's
    first row, else the previous row's features."""
    row = tl.program_id(0)
    req = tl.load(TokenToReq + row)
    if row == tl.load(Cu + req):
        src = Tail + tl.load(Slots + req).to(tl.int64) * WIDTH
    else:
        src = Features + tl.maximum(row - 1, 0).to(tl.int64) * WIDTH
    dst = Streams + row.to(tl.int64) * WIDTH
    for start in range(0, WIDTH, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        tl.store(dst + offs, tl.load(src + offs, offs < WIDTH), offs < WIDTH)


@triton.jit
def mtp_commit_tail_kernel(Features, Tail, Cu, Slots, Retained, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    """Request ``req``'s tail state becomes the features of its last retained verify row; a
    request retaining nothing keeps its tail."""
    req = tl.program_id(0)
    retained = tl.load(Retained + req)
    if retained > 0:
        src = Features + (tl.load(Cu + req) + retained - 1).to(tl.int64) * WIDTH
        dst = Tail + tl.load(Slots + req).to(tl.int64) * WIDTH
        for start in range(0, WIDTH, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            tl.store(dst + offs, tl.load(src + offs, offs < WIDTH), offs < WIDTH)
