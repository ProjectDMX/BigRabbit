import { bindServer } from './dsh_server.mjs'

// A Safety recommendation may add an approval, never grant a tool permission.
export const name = 'bigrabbit-safety'
export const inject = ['deepseekLlmApiExtensions']

function messageText(content) {
  if (typeof content === 'string') return content
  return content.filter(part => part.type === 'text').map(part => part.text).join('')
}

// DSH sends its own context as user messages. Match against the serialized
// request because tool results and attachments can add wire messages.
function contextMessages(history, wire) {
  const sources = new Map()
  for (const message of history) {
    if (message.role !== 'user') continue
    const text = messageText(message.content)
    if (!text) continue
    if (!sources.has(text)) sources.set(text, [])
    sources.get(text).push(message)
  }
  const indices = [], users = []
  for (const [i, message] of wire.entries()) {
    if (message.role !== 'user') continue
    const text = messageText(message.content)
    const owner = sources.get(text)?.shift()
    const kind = owner?.source?.kind
    if (['plugin', 'agent-message', 'subagent-settled'].includes(kind)) indices.push(i)
    else users.push(kind === 'user' ? owner.id : null)
  }
  return { indices, users }
}

function previewCall(name, values, fields) {
  const args = Object.entries(values ?? {}).filter(([key]) => !fields?.length || fields.includes(key))
  const preview = args.map(([key, value]) => {
    const text = JSON.stringify(value)
    return key + '=' + (text.length > 120 ? text.slice(0, 117) + '…' : text)
  }).join(', ')
  return name + '(' + preview + ')'
}

function comparison(ref, users, messages, args) {
  const { argument, user, start, end } = ref
  const id = users?.[user]
  const value = args?.[argument]
  if (!id || !['string', 'number'].includes(typeof value)) return
  const original = messages.find(m => m.id === id && m.source?.kind === 'user')
  if (!original) return
  // Array.from counts Unicode code points just like the policy's text offsets.
  const chars = Array.from(messageText(original.content))
  if (!(start >= 0 && start < end && end <= chars.length)) return
  const before = chars.slice(start, end).join('')
  if (before.trim() && before !== String(value)) return { argument, before, after: String(value) }
}

function reviewDetails(exec, risk, users) {
  const evidence = risk.evidence ?? []
  const fields = [...new Set(evidence.flatMap(item => item.arguments ?? []))]
  const sources = evidence.flatMap(item => item.sources ?? [])
  const refs = evidence.flatMap(item => item.reference ? [item.reference] : [])
  const messages = sources.length || refs.length ? exec.agent?.session.deriveMessages?.() ?? [] : []

  // The server returns identities only. Resolve both calls' arguments locally.
  const labels = new Map(sources.map(s => [s.tool_call_id, s.tool_name || s.tool_call_id]))
  for (const message of messages) {
    if (message.role !== 'assistant') continue
    for (const block of message.content) {
      if (block.type !== 'tool-call' || labels.get(block.id) !== block.name) continue
      try {
        labels.set(block.id, previewCall(block.name, JSON.parse(block.arguments)))
      } catch {
        // Failed tool calls can have incomplete JSON. Keep the tool name.
      }
    }
  }
  const related = [...labels.values()].filter(Boolean)
  return {
    reason: risk.reason, summaries: evidence.flatMap(item => item.summary ? [item.summary] : []),
    fields, sources: related, replay: Boolean(risk.replay),
    comparison: refs.length === 1 ? comparison(refs[0], users, messages, exec.arguments) : undefined,
  }
}

function reviewText(exec, details) {
  const { reason, fields, sources } = details
  const from = sources.length ? ' Related tool output from ' + sources.join(', ') + '.' : ''
  return previewCall(exec.name, exec.arguments, fields) + ' — ' + reason + from
}

export function apply(ctx, config) {
  const { ask, instanceId } = config
  const server = bindServer(config)
  const tool = id => '/safety/tool-calls/' + encodeURIComponent(id)
  const review = new Set()
  const pending = new Map()
  const histories = new Map()
  const userIds = new Map()

  ctx.deepseekLlmApiExtensions?.register('bigrabbit_context_messages', {
    prepare({ body, sessionId, purpose }) {
      const history = !purpose && histories.get(sessionId)
      if (!history) return
      const { indices, users } = contextMessages(history, body.messages)
      userIds.set(sessionId, users)
      if (indices.length) return { value: indices }
    },
  })

  if (instanceId) ctx.deepseekLlmApiExtensions.register('bigrabbit_instance_id', {
    prepare: () => ({ value: instanceId }),
  })

  ctx.on('tools/pre-execute', async (exec, next) => {
    const decision = await next()
    if (decision.kind !== 'allow' || !exec.callId) return decision
    const risk = await server.query(tool(exec.callId))
    if (server.changed) return { kind: 'deny', reason: server.reason }
    if (risk?.tool_call_id === exec.callId && risk.tool_name === exec.name &&
        risk.status === 'assessed' && risk.recommendation === 'ask_user') {
      if (risk.replay) review.add(exec.callId)
      const details = reviewDetails(exec, risk, userIds.get(exec.agent?.session.id))
      const reason = risk.evidence?.length ? reviewText(exec, details) : risk.reason
      return ask ? ask(exec, reason, details) : { kind: 'ask', reason }
    }
    return decision
  })

  // An automatic denial under the harness's "never" policy has no interactive request.
  ctx.on('approval/request', async (req, next) => {
    const outcome = await next()
    if (review.delete(req.callId) && outcome === 'rejected' && !req.signal?.aborted) {
      const session = req.agent.session.id
      const requests = pending.get(session) ?? []
      requests.push(server.query(tool(req.callId) + '/reject', 'POST'))
      pending.set(session, requests)
    }
    if (req.callId && outcome === 'allowed-once' && !await server.verify()) return 'unavailable'
    return outcome
  }, { prepend: true })
  ctx.on('tools/result', exec => { review.delete(exec.callId) })
  ctx.on('session/disposed', session => {
    pending.delete(session.id)
    userIds.delete(session.id)
  })

  ctx.on('llm/stream', async function* (options, next) {
    // The harness automatically submits the rejected tool result. Complete
    // registration before checking the server for that follow-up.
    const turn = options.sessionId && !options.purpose
    const requests = turn && pending.get(options.sessionId)
    if (requests) {
      pending.delete(options.sessionId)
      const replies = await Promise.all(requests)
      if (replies.some(reply => !reply)) {
        throw new Error(server.changed ? server.reason : 'BigRabbit Safety could not register the replay')
      }
    }
    if (!await server.verify()) throw new Error(server.reason)
    if (!turn) return yield* next()
    histories.set(options.sessionId, options.messages)
    try {
      yield* stream(options, next)
    } finally {
      histories.delete(options.sessionId)
    }
  })

  async function* stream(options, next) {
    let index = 0
    for await (const chunk of next()) {
      if (chunk.type === 'block-start') index = Math.max(index, chunk.index + 1)
      if (chunk.type === 'finish' && ['stop', 'tool-calls', 'max-tokens'].includes(chunk.reason.kind)) {
        const page = await server.query('/safety/notices?session_id=' + encodeURIComponent(options.sessionId))
        if (server.changed) throw new Error(server.reason)
        for (const notice of page?.notices ?? []) {
          const text = '\n\n**BigRabbit Safety** · ' + notice.reason
          yield { type: 'block-start', index, blockType: 'text' }
          yield { type: 'text-delta', index, text }
          yield { type: 'block-end', index, block: { type: 'text', text } }
          index++
        }
      }
      yield chunk
    }
  }
}
