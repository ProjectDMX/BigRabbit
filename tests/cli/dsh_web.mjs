import assert from 'node:assert/strict'

const plugin = JSON.parse(process.argv[2])
const { apply } = await import(plugin.name)
const events = new Map()
await apply({ on: (name, handler) => events.set(name, handler) }, plugin.config)
const execute = events.get('tools/execute')
const ok = { isError: false, value: 'ok', content: [{ type: 'text', text: 'ok' }] }

for (const [name, args] of [
  ['bash', { command: 'pwd' }],
  ['web_fetch', { url: 'https://example.org' }],
  ['web_search', { query: 'BigRabbit' }],
]) {
  const caller = new AbortController()
  const exec = { name, callId: name, arguments: args, signal: caller.signal }
  assert.deepEqual(await execute(exec, async () => ok), ok)
  if (name === 'bash') continue

  // The network operation ignores cancellation and fails after the caller has left.
  const started = Promise.withResolvers()
  const slow = Promise.withResolvers()
  const pending = execute({ ...exec, callId: name + '2', signal: caller.signal }, () => {
    started.resolve()
    return slow.promise
  })
  await started.promise
  caller.abort()
  const result = await pending.catch(error => ({ isError: true, error }))
  assert.equal(result.isError, true)
  assert.match(result.error.message + result.error.info?.code, /abort|cancel/i)
  slow.reject(new Error('late network failure'))
  await new Promise(setImmediate)
}
