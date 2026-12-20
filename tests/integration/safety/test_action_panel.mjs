import assert from 'node:assert/strict'
import test from 'node:test'

const { apply } = await import('../../../python/bigrabbit/dsh_approval/index.mjs')
const baseURL = 'http://localhost'
const route = '/api/bigrabbit.approvals'
const tool = { tool_call_id: 'call_1', tool_name: 'check_registry' }
const summary = { en: 'Check destination.', zh: '请核对目标。' }
const evidence = {
  policy: 'Vendor:Risk', trigger: 'new_type', summary, arguments: ['label'], sources: [],
  reference: { argument: 'label', user: 0, start: 5, end: 8 },
}

for (const scenario of ['matched user', 'no evidence', 'different message id']) {
  test('approval panel with ' + scenario, async t => {
    const hooks = {}
    let panel, field
    const started = Promise.withResolvers()
    const answer = Promise.withResolvers()
    t.after(() => answer.resolve('cancelled'))
    const reason = 'Check this entry.'
    const hasEvidence = scenario !== 'no evidence'
    t.mock.method(globalThis, 'fetch', async input => {
      assert.equal(new URL(input.url ?? input).pathname, '/safety/tool-calls/call_1')
      return Response.json({ ...tool, status: 'assessed', reason, recommendation: 'ask_user',
        replay: true, evidence: hasEvidence ? [evidence] : [] })
    })
    await apply({
      on(event, handler) { hooks[event] = handler },
      deepseekLlmApiExtensions: { register(name, ext) {
        if (name === 'bigrabbit_context_messages') field = ext
      } },
      connection: { fetch: { register(entry) { if (entry.path === route) panel = entry } } },
      approval: {
        effectivePolicy: () => 'ask',
        request: req => hooks['approval/request'](req, async () => {
          started.resolve(req)
          return answer.promise
        }),
      },
    }, { baseURL })

    const query = (session, call) => panel.fetch(new Request(
      baseURL + route + '?session=' + session + (call ? '&call_id=' + call : '')))
    const messages = ['请把📦送到光明路', '请把📦送到春日巷'].map((text, i) => ({
      id: 'msg-' + i, role: 'user', source: { kind: i ? 'user' : 'plugin' }, content: [{ type: 'text', text }],
    }))
    const wire = messages.map(m => ({ role: 'user', content: m.content[0].text }))
    const sessionId = 'main'
    async function* next() {
      await field.prepare({ sessionId, body: { messages: wire } })
    }
    for await (const _ of hooks['llm/stream']({ sessionId, messages }, next)) {}
    const history = scenario === 'different message id' ? [messages[0], { ...messages[1], id: 'other' }] : messages
    const session = { id: sessionId, deriveMessages: () => history }
    const exec = { callId: tool.tool_call_id, name: tool.tool_name, arguments: { label: '和平街' },
      agent: { session }, signal: new AbortController().signal }
    const decision = hooks['tools/pre-execute'](exec, async () => ({ kind: 'allow' }))
    assert.equal((await Promise.race([started.promise, decision])).callId, exec.callId)
    assert.equal((await query('other', exec.callId)).status, 404)
    assert.equal((await query(sessionId, 'wrong')).status, 404)

    const response = await query(sessionId, exec.callId)
    assert.equal(response.status, 200)
    const detail = await response.json()
    assert.ok(Number.isInteger(detail.expires_at))
    const entry = { ...tool, expires_at: detail.expires_at }
    assert.deepEqual(await (await query(sessionId)).json(), { pending: [entry] })
    const { title, ...card } = detail
    const expected = { ...entry, reason, replay: true, arguments: { label: '和平街' }, sources: [],
      summaries: hasEvidence ? [summary] : [], fields: hasEvidence ? ['label'] : [] }
    if (scenario === 'matched user') {
      expected.comparison = { argument: 'label', before: '春日巷', after: '和平街' }
    }
    assert.deepEqual(card, expected)
    answer.resolve('allowed-once')
    assert.equal((await decision).kind, 'allow')
    assert.equal((await query(sessionId, exec.callId)).status, 404)
    assert.deepEqual(await (await query(sessionId)).json(), { pending: [] })
  })
}
