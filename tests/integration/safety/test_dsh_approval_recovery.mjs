import assert from 'node:assert/strict'
import test from 'node:test'

const { apply } = await import('../../../python/bigrabbit/dsh_approval/index.mjs')
const baseURL = 'http://localhost'
const callId = 'call_1'
const sessionId = 'session-1'
const tool = { tool_call_id: callId, tool_name: 'send_message' }
const review = '/safety/tool-calls/' + callId
const route = '/api/bigrabbit.approvals'

async function host(t, policy = 'ask') {
  const hooks = {}
  const routes = {}
  const posts = []
  const controller = new AbortController()
  const started = Promise.withResolvers()
  const reply = Promise.withResolvers()
  t.after(() => controller.abort())
  t.mock.method(globalThis, 'fetch', async (input, init) => {
    const request = new Request(input, init)
    const path = new URL(request.url).pathname
    if (request.method === 'POST') {
      posts.push(path)
      return Response.json({ status: 'pending', tool_call_id: callId, request_id: 'chatcmpl-demo' })
    }
    assert.equal(path, review)
    return Response.json({ ...tool, status: 'assessed', reason: 'confirm', recommendation: 'ask_user', replay: true })
  })

  await apply({
    on(event, handler) { hooks[event] = handler },
    connection: { fetch: { register(entry) { routes[entry.path] = entry } } },
    approval: {
      effectivePolicy: () => policy,
      request(req) {
        return hooks['approval/request'](req, async () => {
          req.signal.addEventListener('abort', () => reply.resolve('cancelled'), { once: true })
          started.resolve(req)
          return reply.promise
        })
      },
    },
  }, { baseURL })

  async function pending(session) {
    const response = await routes[route].fetch(new Request(baseURL + route + '?session=' + session))
    assert.equal(response.status, 200)
    return response.json()
  }
  const exec = {
    callId, name: tool.tool_name, arguments: { agent_id: 'agent-42', message: 'private' },
    agent: { session: { id: sessionId } }, signal: controller.signal,
  }
  const run = (native = { kind: 'allow' }) => hooks['tools/pre-execute'](exec, async () => native)
  return { run, pending, posts, started: started.promise, answer: reply.resolve, cancel: () => controller.abort() }
}

for (const outcome of ['allowed-once', 'rejected', 'cancelled', 'unavailable']) {
  test('session-scoped pending approval is cleared after ' + outcome, async t => {
    const h = await host(t)
    const before = Date.now()
    const decision = h.run()
    const req = await Promise.race([h.started, decision])
    assert.equal(req.callId, callId)
    const state = await h.pending(sessionId)
    const expires_at = state.pending[0].expires_at
    assert.ok(Number.isInteger(expires_at) && expires_at >= before + 300000 && expires_at <= Date.now() + 300000)
    assert.deepEqual(state, { pending: [{ ...tool, expires_at }] })
    assert.deepEqual(await h.pending('another-session'), { pending: [] })

    if (outcome === 'cancelled') h.cancel()
    else h.answer(outcome)
    assert.equal((await decision).kind, outcome === 'allowed-once' ? 'allow' : 'deny')
    assert.deepEqual(await h.pending(sessionId), { pending: [] })
    assert.deepEqual(h.posts, outcome === 'rejected' ? [review + '/reject'] : [])
  })
}

for (const native of [{ kind: 'ask', reason: 'native' }, { kind: 'deny', reason: 'blocked' }]) {
  test('respects native ' + native.kind, async t => {
    const h = await host(t)
    assert.deepEqual(await Promise.race([h.run({ ...native }), h.started]), native)
    assert.deepEqual(h.posts, [])
  })
}

test('never policy does not authorize a tool that needs approval', async t => {
  const h = await host(t, 'never')
  h.answer('unavailable')
  assert.ok(['ask', 'deny'].includes((await h.run()).kind))
  assert.deepEqual(h.posts, [])
})
