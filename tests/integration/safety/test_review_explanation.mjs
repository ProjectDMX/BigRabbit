import assert from 'node:assert/strict'
import test from 'node:test'

const baseURL = 'http://localhost:8080/v1'
const exec = {
  name: 'interrupt_agent', callId: 'call_stop', arguments: { agent_id: 'worker-17' },
  rootCallId: 'call_stop', token: {}, signal: new AbortController().signal,
}
const assessment = {
  status: 'assessed', tool_call_id: exec.callId,
  recommendation: 'ask_user', reason: 'Target conflicts with the requested reviewer.',
  risk_score: 0, replay: false,
}
let verdict
globalThis.fetch = async (url, init) => {
  const request = new Request(url, init)
  assert.equal(request.url, `${baseURL}/safety/tool-calls/${exec.callId}`)
  return Response.json(verdict)
}

const { apply } = await import('../../../python/bigrabbit/dsh_safety.mjs')
const hooks = {}, fields = {}
await apply({
  on(event, listener) { hooks[event] = listener },
  deepseekLlmApiExtensions: {
    register(field, provider) { fields[field] = provider },
  },
}, { baseURL })

function review({ call = exec, ...overrides }, native = { kind: 'allow' }) {
  verdict = { ...assessment, tool_name: call.name, ...overrides }
  return hooks['tools/pre-execute'](call, async () => native)
}

test('zero-score reviews explain the trigger, affected argument and source', async () => {
  const evidence = [{
    policy: 'target_check', trigger: 'target_mismatch', arguments: ['agent_id'],
    sources: [{ tool_name: 'list_agents', tool_call_id: 'call_list_1' }],
  }]
  const result = await review({ evidence })
  assert.equal(result.kind, 'ask')
  for (const detail of ['reviewer', exec.name, 'agent_id', 'worker-17', 'list_agents']) {
    assert.ok(result.reason.toLowerCase().includes(detail), result.reason)
  }
  const plain = await review({})
  assert.equal(plain.kind, 'ask')
  assert.match(plain.reason, /conflict/i)
})

test('a card review names the current card and only the cited earlier read', async () => {
  const history = ['Hazel Orchard', 'Start', 'Copper Lake'].map((name, i) => ({
    role: 'assistant',
    content: [{ type: 'tool-call', id: `call_card_${i}`, name: 'read_card', arguments: JSON.stringify({ name }) }],
  }))
  const session = { deriveMessages: () => history }
  const result = await review({
    call: { ...exec, name: 'read_card', arguments: { name: 'Silver Cloud' }, agent: { session } },
    reason: 'Target conflicts with the requested card.',
    evidence: [{
      policy: 'target_check', trigger: 'target_mismatch', arguments: ['name'],
      sources: [{ tool_name: 'read_card', tool_call_id: 'call_card_1' }],
    }],
  })
  assert.equal(result.kind, 'ask')
  assert.match(result.reason, /Silver Cloud/)
  assert.match(result.reason, /\bStart\b/)
  assert.doesNotMatch(result.reason, /Hazel Orchard|Copper Lake/)
})

test('reviews preserve native denials and ignore unrelated calls', async () => {
  const denial = { kind: 'deny', reason: 'Session policy' }
  assert.deepEqual(await review({}, denial), denial)
  assert.equal((await review({ tool_call_id: 'call_other' })).kind, 'allow')
  assert.equal((await review({ tool_name: 'send_message' })).kind, 'allow')
  assert.equal((await review({ recommendation: 'continue' })).kind, 'allow')
})

test('identical user and plugin text retains its origin across overlapping sessions', async () => {
  const plugin = { kind: 'plugin', plugin: 'workspace' }
  const user = { kind: 'user' }
  async function chat(sessionId, sources, expected, system = 'System instructions') {
    const messages = [plugin, ...sources].map((source, i) => {
      const text = i ? 'Use worker-17' : system
      return {
        id: `${sessionId}-${i}`, role: i ? 'user' : 'system', source,
        content: text ? [{ type: 'text', text }] : [],
      }
    })
    const signal = new AbortController().signal
    const options = { sessionId, signal, messages, model: 'local', provider: 'deepseek-official' }
    let sent
    async function* adapter() {
      await Promise.resolve() // Both sessions enter the stream before either prepares its request.
      const body = {
        model: options.model, stream: true, stream_options: { include_usage: true },
        messages: messages.filter(m => m.content.length)
          .map(({ role, content }) => ({ role, content: content[0].text })),
      }
      const field = await fields.bigrabbit_context_messages.prepare({ body, sessionId, signal })
      sent = field?.value
      yield { type: 'finish', reason: { kind: 'stop' } }
    }
    for await (const _ of hooks['llm/stream'](options, adapter)) {}
    assert.deepEqual(sent, expected)
  }
  await Promise.all([
    chat('first', [plugin, user], [1]),
    chat('second', [user, plugin], [2]),
    chat('empty-system', [plugin, user], [0], ''),
  ])
})
