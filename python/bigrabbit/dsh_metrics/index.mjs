import { bindServer } from '../dsh_server.mjs'

// Joins each DSH turn to BigRabbit's records of its model calls. DSH's adapter drops the
// response id, so every model call carries "<session>:<turn>:<step>:<attempt>" in
// `bigrabbit_client_id`; a retried call gets its own attempt.
export const name = 'bigrabbit-metrics'
export const inject = ['deepseekLlmApiExtensions', 'connection']

// The server keeps its latest 512 records; turns older than this many are no longer queryable.
const KEEP = 512

export function apply(ctx, config) {
  const server = bindServer(config)
  const steps = new Map()    // session id -> id of its open step
  const attempts = new Map() // step id -> calls sent for it
  const started = new Map()  // step id -> step/start time
  const client = new Map()   // step id -> what DSH itself observed
  const turns = new Map()    // assistant message id -> "session:turn"
  const stepsOf = new Map()  // "session:turn" -> its step ids
  const ended = new Map()    // "session:turn" -> the server's phase rates read when it ended
  const sessions = new Set() // sessions whose calls this process tagged
  const held = new Map()     // "instance:cursor index" -> one of those calls' server record
  let cursor = 0, instance, pulling

  function remember(map, key, value) {
    map.set(key, value)
    if (map.size > KEEP) map.delete(map.keys().next().value)
  }

  // The server's trailing-window phase rates as `br monitor` shows them, with when they were read
  // and how old the engine's latest report was then.
  async function phases() {
    const stats = await server.query('/stats')
    return stats && { read_at: Date.now(), engine_age_s: stats.engine?.sample_age_s ?? null, ...stats.throughput }
  }

  ctx.on('session/event', (session, { type, time, data }) => {
    const id = (...parts) => [session.id, ...parts].join(':')
    switch (type) {
      case 'turn/start': remember(stepsOf, id(data.turn), []); break
      case 'turn/end': remember(ended, id(data.turn), phases()); break
      case 'step/start':
        steps.set(session.id, id(data.turn, data.step))
        remember(started, id(data.turn, data.step), time)
        stepsOf.get(id(data.turn))?.push(id(data.turn, data.step))
        break
      case 'step/end': steps.delete(session.id); break
      case 'assistant/message': {
        const step = id(data.turn, data.step)
        remember(turns, data.message.id, id(data.turn))
        const deltas = data.stream.filter(run => run.time0 !== undefined).map(run => run.time0)
        remember(client, step, {
          first_delta_ms: deltas.length ? Math.min(...deltas) - started.get(step) : null,
          // Absent when the server runs with --no-enable-cache-report.
          cache_reported: data.usage?.cacheReadTokens !== undefined,
        })
      }
    }
  })

  // Title generation and compaction carry a purpose and no step id, so they never join a turn.
  ctx.deepseekLlmApiExtensions.register('bigrabbit_client_id', {
    prepare: ({ sessionId, purpose }) => {
      const step = !purpose && steps.get(sessionId)
      if (!step) return undefined
      const attempt = (attempts.get(step) ?? 0) + 1
      remember(attempts, step, attempt)
      sessions.add(sessionId)
      return { value: `${step}:${attempt}` }
    },
  })

  // A record can gain its engine report after it first appears; while the server says one can
  // still arrive, it is read again.
  const settled = record => record.engine_pending === false
  const ours = record => sessions.has(record.client_id?.slice(0, record.client_id.indexOf(':')))

  // Reads the records added since the last read, plus this process's unsettled ones still in
  // the server's history, and keeps this process's records only.
  async function pull() {
    const unsettled = [...held.values()].filter(({ at, index, record }) =>
      at === instance && index >= cursor - 512 && !settled(record)).map(({ index }) => index)
    let since = Math.min(cursor, ...unsettled)
    for (;;) {
      const page = await server.query(`/requests?since=${since}&limit=512`)
      if (!page) return false
      if (page.instance_id !== instance) {
        // A restarted server numbers its records from zero again.
        instance = page.instance_id
        if (since !== 0) { since = 0; continue }
      }
      const first = page.next_cursor - page.entries.length
      page.entries.forEach((record, offset) => {
        if (ours(record)) remember(held, `${instance}:${first + offset}`, { at: instance, index: first + offset, record })
      })
      cursor = page.next_cursor
      if (page.entries.length < 512) return true
      since = cursor
    }
  }
  // The stats bar and a turn panel can ask at once; they share one read.
  const fresh = () => pulling ??= pull().finally(() => { pulling = undefined })

  async function calls(prefix) {
    if (!await fresh()) return { requests: null, changed: server.changed }
    return {
      requests: [...held.values()].map(({ record }) => record).filter(record => record.client_id.startsWith(prefix)),
      client: Object.fromEntries([...client].filter(([step]) => step.startsWith(prefix))),
    }
  }
  const noStore = { headers: { 'cache-control': 'no-store' } }

  // A turn by its last message (`message`) or, for one Safety ended before any text, by
  // `session` and `turn`.
  ctx.connection.fetch.register({
    path: '/api/bigrabbit.turn',
    methods: ['GET'],
    requestBody: 'buffered',
    fetch: async request => {
      const query = new URL(request.url).searchParams
      const turn = query.has('message') ? turns.get(query.get('message'))
        : `${query.get('session')}:${query.get('turn')}`
      if (!stepsOf.has(turn)) return new Response('This DSH process did not run this turn.', { status: 404 })
      return Response.json({ steps: stepsOf.get(turn), ...await calls(turn + ':'), engine: await ended.get(turn) ?? null }, noStore)
    },
  })

  // The calls of one session that this process holds, for the session's stats bar.
  ctx.connection.fetch.register({
    path: '/api/bigrabbit.session',
    methods: ['GET'],
    requestBody: 'buffered',
    fetch: async request => Response.json(await calls(new URL(request.url).searchParams.get('session') + ':'), noStore),
  })
}
