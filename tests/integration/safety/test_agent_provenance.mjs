import assert from 'node:assert/strict'
import test from 'node:test'

const { apply } = await import('../../../python/bigrabbit/dsh_safety.mjs')

function user(kind, text, source = {}) {
  return { role: 'user', source: { kind, ...source }, content: [{ type: 'text', text }] }
}

async function contextMessages(messages, wire) {
  let stream, field
  await apply({
    on(event, handler) {
      if (event === 'llm/stream') stream = handler
    },
    deepseekLlmApiExtensions: {
      register(name, extension) {
        if (name === 'bigrabbit_context_messages') field = extension
      },
    },
    connection: { fetch: { register() {} } },
  }, { baseURL: 'http://localhost' })

  const sessionId = 'session-1'
  let result
  async function* next() {
    result = await field.prepare({ sessionId, body: { messages: wire } })
  }
  for await (const _ of stream({ sessionId, messages }, next)) {}
  return result
}

test('identical text keeps human and automatic messages distinct', async () => {
  const text = 'agent-982 inspected /srv/demo'
  const history = [
    user('user', text),
    user('agent-message', text, { form: 'relay', senderSessionId: 'agent-982' }),
    user('plugin', text),
    user('user', text),
  ]
  const wire = history.map(() => ({ role: 'user', content: text }))
  assert.deepEqual(await contextMessages(history, wire), { value: [1, 2] })
})

test('relay and completion indices include system, assistant and tool messages', async () => {
  const relay = 'agent-982 is working in /srv/demo'
  const notice = 'agent-982 finished in /srv/demo'
  const call = { name: 'list_agents', arguments: '{}' }
  const history = [
    { role: 'system', content: [{ type: 'text', text: 'Assist the user.' }] },
    user('user', 'List agents'),
    {
      role: 'assistant', source: { kind: 'model' },
      content: [{ type: 'tool-call', id: 'call_1', ...call }],
    },
    {
      role: 'user', source: { kind: 'tool', callId: 'call_1' },
      content: [{ type: 'tool-result', toolCallId: 'call_1', content: [{ type: 'text', text: 'agent-982' }] }],
    },
    user('agent-message', relay, { form: 'relay', senderSessionId: 'agent-982' }),
    user('subagent-settled', notice, { form: 'notice', senderSessionId: 'agent-982', summary: 'Finished' }),
  ]
  const wire = [
    { role: 'system', content: 'Assist the user.' },
    { role: 'user', content: 'List agents' },
    { role: 'assistant', content: '', tool_calls: [{ type: 'function', id: 'call_1', function: call }] },
    { role: 'tool', tool_call_id: 'call_1', content: 'agent-982' },
    { role: 'user', content: relay },
    { role: 'user', content: notice },
  ]
  assert.deepEqual(await contextMessages(history, wire), { value: [4, 5] })
})
