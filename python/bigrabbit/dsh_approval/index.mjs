import { apply as safety, inject as dependencies } from '../dsh_safety.mjs'

export const name = 'bigrabbit-safety'
export const inject = [...dependencies, 'connection', 'approval', 'tools']

const TIMEOUT_MS = 5 * 60_000

export function apply(ctx, config) {
  const waiting = new Set()
  ctx.connection.fetch.register({
    path: '/api/bigrabbit.approvals',
    methods: ['GET'],
    requestBody: 'buffered',
    fetch(request) {
      const params = new URL(request.url).searchParams
      const session = params.get('session')
      const local = [...waiting].filter(item => item.session === session)
      const id = params.get('call_id')
      if (id) {
        const item = local.find(item => item.call.tool_call_id === id)
        return Response.json(item ? { ...item.call, ...item.details } : null,
          { status: item ? 200 : 404, headers: { 'cache-control': 'no-store' } })
      }
      const pending = local.map(item => item.call)
      return Response.json({ pending }, { headers: { 'cache-control': 'no-store' } })
    },
  })

  async function ask(exec, reason, details) {
    const { agent, name: toolName, callId } = exec
    if (!agent || ctx.approval.effectivePolicy(agent.session) === 'never') return { kind: 'ask', reason }

    // Expire the native question itself so a late click cannot run this tool.
    const timeout = AbortSignal.timeout(TIMEOUT_MS)
    const signal = AbortSignal.any([exec.signal, timeout])
    const view = ctx.tools?.get(toolName, agent)?.presentCall?.(exec.arguments)
    const item = {
      session: agent.session.id,
      call: { tool_call_id: callId, tool_name: toolName, expires_at: Date.now() + TIMEOUT_MS },
      details: { ...details, title: view?.title, kind: view?.kind ?? view?.card, arguments: exec.arguments },
    }
    waiting.add(item)
    try {
      const outcome = await ctx.approval.request({ agent, toolName, callId, reason: 'BigRabbit Safety · ' + reason, signal })
      if (timeout.aborted) {
        return { kind: 'deny', reason: 'Safety approval timed out after 5 minutes. The tool did not run. Continue without it.' }
      }
      if (outcome === 'allowed-once' && !signal.aborted) return { kind: 'allow' }
      return { kind: 'deny', reason: 'Safety approval for ' + toolName + ' was ' + outcome }
    } finally {
      waiting.delete(item)
    }
  }

  safety(ctx, { ...config, ask })
}
