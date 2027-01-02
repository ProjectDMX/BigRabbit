// The shared server binding for the BigRabbit DSH plugins (Safety, Metrics):
// they talk to the server directly, beside the DSH chat provider, so they must
// present the SAME connection settings the launcher resolved for the provider —
// same base URL, same instance binding, same credential. The credential
// travels by environment reference (apiKeyEnv names the env var the launcher
// filled; the key itself is never written into plugin config files). Without
// it the identity check fails against an auth-enabled server even though the
// chat provider works — which is exactly the gap this function closes.
export function bindServer({ baseURL, modelId, instanceId, apiKeyEnv }) {
  const headers = instanceId ? { 'X-BigRabbit-Instance': instanceId } : {}
  const apiKey = apiKeyEnv ? process.env[apiKeyEnv] : undefined
  if (apiKey) headers['Authorization'] = `Bearer ${apiKey}`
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
