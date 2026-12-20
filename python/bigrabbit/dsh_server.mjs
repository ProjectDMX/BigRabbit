export function bindServer({ baseURL, modelId, instanceId }) {
  const headers = instanceId ? { 'X-BigRabbit-Instance': instanceId } : {}
  let checking, changed = false

  async function read(path, signal, method = 'GET') {
    try {
      const reply = await fetch(baseURL + path, { headers, method, signal })
      if (reply.ok) return await reply.json()
      if (reply.status === 409 && reply.headers.get('X-BigRabbit-Error') === 'instance_changed') changed = true
    } catch {
      // Missing Safety assessments and metrics are optional. Missing identity blocks chat.
    }
  }

  async function verify(signal = AbortSignal.timeout(3000)) {
    if (changed) return false
    if (!modelId && !instanceId) return true
    // Only concurrent requests can share a check. A later turn needs a fresh answer.
    const models = await (checking ??= read('/models', signal).finally(() => { checking = undefined }))
    if (!Array.isArray(models?.data)) return false
    const current = models.instance_id ?? (instanceId && (await read('/stats', signal))?.instance_id)
    if (!models.data.some(m => m?.id === modelId) || (instanceId && current !== instanceId)) changed = true
    return !changed
  }

  return {
    verify,
    async query(path, method) {
      const signal = AbortSignal.timeout(3000)
      if (await verify(signal)) return read(path, signal, method)
    },
    get changed() { return changed },
    get reason() {
      const problem = changed ? 'BigRabbit server or model changed' : 'Could not verify the BigRabbit server'
      return problem + '. Run `br launch dsh --server ' + baseURL + '` to reconnect.'
    },
  }
}
