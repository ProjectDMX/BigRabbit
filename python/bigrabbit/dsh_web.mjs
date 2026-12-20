export const name = 'bigrabbit-web'
export const inject = ['tools']

const TIMEOUT_MS = 30_000

function stopped(tool, timedOut) {
  const message = timedOut
    ? `${tool} timed out after 30 seconds. Continue without this result.`
    : `${tool} was cancelled.`
  return {
    isError: true,
    content: [{ type: 'text', text: message }],
    error: { message, info: { code: timedOut ? 'TOOL_TIMEOUT' : 'ABORTED' } },
  }
}

export function apply(ctx) {
  // DSH's cooperative timeout waits for the provider even after sending abort.
  ctx.on('tools/execute', async (exec, next) => {
    if (exec.name !== 'web_search' && exec.name !== 'web_fetch') return next()
    const upstream = exec.signal
    if (upstream.aborted) return stopped(exec.name, false)

    const deadline = AbortSignal.timeout(TIMEOUT_MS)
    const signal = AbortSignal.any([upstream, deadline])
    const interrupted = Promise.withResolvers()
    const stop = () => interrupted.resolve(stopped(exec.name, deadline.aborted))
    signal.addEventListener('abort', stop, { once: true })
    exec.signal = signal
    try {
      return await Promise.race([interrupted.promise, next()])
    } finally {
      signal.removeEventListener('abort', stop)
      exec.signal = upstream
    }
  })
}
