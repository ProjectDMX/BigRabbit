window.__ModuleLoader__.load({
  id: 'bigrabbit-dsh-approval',
  factory: require => {
    const { createElement: h, useEffect, useId, useState } = require('react')
    const ui = require('@deepseek-ai/dsh-client-ui-primitives')
    const locale = 'bigrabbit-approval'
    const en = {
      waiting: 'Waiting for Safety approval', recover: 'Recover approval',
      reason: 'Safety flagged this action. No source was identified.',
      related: 'Check this action against the related tool output.',
      conflict: 'The proposed value differs from your message.',
      details: 'Details', hide: 'Hide', sources: 'Related tool output', why: 'Reason',
      before: 'You mentioned', after: 'Proposed', expires: 'Skipped if unanswered for 5 min',
      reject: 'Reject', replay: 'Reject & regenerate', allow: 'Allow once',
    }
    const zh = {
      waiting: '正在等待安全审批', recover: '找回审批',
      reason: '检测到异常，暂时无法定位来源。',
      related: '这次操作关联了工具输出，请核对来源。',
      conflict: '拟用参数与你提到的值不同。',
      details: '查看依据', hide: '收起', sources: '相关工具输出', why: '原因',
      before: '你提到的', after: '本次拟用', expires: '5 分钟未确认将跳过',
      reject: '拒绝本次', replay: '拒绝并让模型重答', allow: '允许一次',
    }
    const prefix = 'BigRabbit Safety · '
    const css = `
.br-review { padding: 8px var(--dsh-composer-side-clearance) 12px; color: var(--dsw-alias-label-primary); }
.br-panel { margin: auto; max-width: var(--dsh-composer-card-max-width); background: var(--dsw-specific-input-major);
  border: 1px solid var(--dsw-alias-border-l3); border-radius: 20px; box-shadow: var(--dsw-shadow-lv2);
  overflow-wrap: anywhere; font-size: 14px; container-type: inline-size; }
.br-review .br-body, .br-review .br-fallback { padding: 18px 20px 0; max-height: 42vh; overflow-y: auto; }
.br-review .br-heading, .br-review .br-footer, .br-review .br-footer > *, .br-review .br-why button,
.br-review .br-why button span:last-child { display: flex; align-items: center; gap: 8px; }
.br-review .br-heading { gap: 14px; margin-bottom: 16px; }
.br-review .br-symbol { display: grid; place-items: center; width: 46px; height: 46px; border-radius: 14px;
  flex: none; color: var(--dsw-alias-state-business-primary); background: var(--dsw-alias-state-business-tertiary); }
.br-review .br-main { min-width: 0; }
.br-review strong, .br-review .br-targets span, .br-review .br-why button span:first-of-type {
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.br-review strong { font-size: 19px; font-weight: 600; line-height: 1.35; }
.br-review .br-targets { display: flex; flex-wrap: wrap; gap: 3px 16px; }
.br-review .br-targets span { margin-top: 5px; min-width: 0; line-height: 1.45; }
.br-review .br-targets bdi { font-weight: 500; }
.br-review small, .br-review .br-footer > span { color: var(--dsw-alias-label-secondary); font-size: 13px; }
.br-review .br-pair { display: grid; align-items: center; grid-template-columns: minmax(0,1fr) auto minmax(0,1fr);
  background: var(--dsw-alias-bg-layer-2); border-radius: 12px; margin-bottom: 12px; gap: 12px; padding: 10px 14px; }
.br-review .br-pair bdi { display: block; font-weight: 600; font-size: 16px; line-height: 1.55; }
.br-review .br-pair > div:last-child bdi { color: color-mix(in srgb, var(--dsw-alias-state-warn-primary) 58%, currentColor); }
.br-review .br-why { background: var(--dsw-alias-state-warn-tertiary); border-radius: 12px; }
.br-review .br-why button { background: none; border: none; text-align: start; border-radius: inherit;
  width: 100%; padding: 12px 14px; color: inherit; cursor: pointer; font: inherit; line-height: 1.45; min-height: 46px; }
.br-review .br-why button > svg { color: var(--dsw-alias-state-warn-primary); flex-shrink: 0; }
.br-review .br-why button span:last-child { margin-inline-start: auto; gap: 3px; font-size: 13px; flex: none; }
.br-review .br-details { padding: 0 14px 12px; font-size: 13px; line-height: 1.55; }
.br-review .br-details code, .br-review .br-details small { display: block; margin-top: 6px; }
.br-review pre { font: 13px/1.5 var(--ds-font-family-code); background: var(--dsw-specific-input-major);
  padding: 10px; margin: 10px 0 0; border-radius: 9px; white-space: pre-wrap; overflow-wrap: anywhere; }
.br-review .br-footer { justify-content: space-between; padding: 14px 20px 16px; }
@container (max-width: 530px) {
  .br-review .br-footer { flex-direction: column-reverse; padding: 12px; }
  .br-review .br-body { padding: 13px 12px 0; }
  .br-review .br-heading { gap: 10px; margin-bottom: 12px; }
  .br-review strong { font-size: 17px; }
  .br-review .br-pair { grid-template-columns: 1fr; gap: 4px; }
  .br-review .br-pair > span { display: none; }
  .br-review .br-why button { font-size: 13px; padding: 10px; }
  .br-review .br-footer > div { flex-wrap: wrap; justify-content: center; }
}
@container (max-width: 340px) {
  .br-review .br-symbol { width: 32px; height: 32px; border-radius: 9px; }
  .br-review .br-heading { gap: 8px; }
  .br-review .br-body { max-height: 52vh; }
  .br-review strong { font-size: 16px; -webkit-line-clamp: 3; }
  .br-review .br-why button { display: grid; grid-template-columns: auto 1fr; gap: 6px; }
  .br-review .br-why button span:first-of-type { -webkit-line-clamp: 3; }
  .br-review .br-why button span:last-child { grid-column: 2; }
  .br-review .br-footer > div { width: 100%; }
  .br-review .br-footer button { flex: 1 0 auto; }
}
`
    const icons = {
      read: ui.IconQueueOutline14, search: ui.IconSearchOutline16, fetch: ui.IconBrowseOutline16,
      diff: ui.IconEditOutline16, terminal: ui.IconCodeOutline16, delete: ui.IconTrashOutline16,
    }

    function Action({ data, pending, t }) {
      const [open, setOpen] = useState(false)
      const reasonId = useId()
      const lang = document.documentElement.lang.split('-')[0]
      const titles = data.summaries.map(s => typeof s === 'string' ? s : s[lang] || s.en || s.zh)
      const diff = data.comparison
      const brief = titles.find(Boolean) || data.reason
      const reason = brief && brief.length <= 100 ? brief : t(diff ? 'conflict' : data.sources.length ? 'related' : 'reason')
      const title = data.title || pending.toolName.replace(/[_-]+/g, ' ').replace(/^[a-z]/, c => c.toUpperCase())
      const args = Object.entries(data.arguments).filter(([key]) => key !== diff?.argument)
      const targets = args.filter(([key]) => data.fields.includes(key))
      const preview = (targets.length || diff ? targets : args).slice(0, 2)
      return h('div', { className: 'br-body' },
        h('div', { className: 'br-heading' },
          h('span', { className: 'br-symbol' }, h(icons[data.kind] || ui.IconApiOutline14, { size: 23 })),
          h('div', { className: 'br-main' },
            h('strong', null, title),
            h('div', { className: 'br-targets' }, preview.map(([key, value]) =>
              h('span', { key }, h('small', null, key), ' ', h('bdi', null,
                typeof value === 'string' ? value : JSON.stringify(value))))))),
        diff && h('div', { className: 'br-pair' },
          h('div', null, h('small', null, t('before')), h('bdi', null, diff.before)),
          h('span', { 'aria-hidden': true }, '→'),
          h('div', null, h('small', null, t('after') + ' · ' + diff.argument), h('bdi', null, diff.after))),
        h('div', { className: 'br-why' },
          h('button', { type: 'button', 'aria-expanded': open, 'aria-describedby': reasonId,
            'aria-label': t(open ? 'hide' : 'details'), onClick: () => setOpen(!open) },
            h(ui.IconWarningOutline16), h('span', { id: reasonId }, reason),
            h('span', null, t(open ? 'hide' : 'details'), h(open ? ui.IconChevronUpOutline14 : ui.IconChevronDownOutline14))),
          open && h('div', { className: 'br-details' },
            h('small', null, t('why')), h('div', null, data.reason || reason),
            data.sources.length > 0 && h('small', null, t('sources')),
            data.sources.map((label, i) => h('code', { key: i }, label)),
            h('pre', null, pending.toolName + ' ' + JSON.stringify(data.arguments, null, 2)))))
    }

    function Panel({ pending, t }) {
      const [data, setData] = useState()
      const [answered, setAnswered] = useState(false)
      useEffect(() => {
        const query = new URLSearchParams({ session: pending.sessionId, call_id: pending.callId })
        fetch('/api/bigrabbit.approvals?' + query, { signal: AbortSignal.timeout(3000) })
          .then(response => response.ok ? response.json() : null)
          .then(value => setData(value?.tool_call_id === pending.callId && value.tool_name === pending.toolName ? value : null))
          .catch(() => setData(null))
      }, [pending])
      function answer(outcome) {
        setAnswered(true)
        pending.answer(outcome).catch(() => setAnswered(false))
      }
      return h('div', { className: 'br-review', 'data-approval-key': pending.key },
        h('style', null, css),
        h('div', { className: 'br-panel' },
          data ? h(Action, { data, pending, t }) :
            h('div', { className: 'br-fallback' }, data === null ? pending.reason : t('waiting')),
          h('div', { className: 'br-footer' },
            h('span', null, h(ui.IconClockOutline16), t('expires')),
            h('div', null,
              h(ui.Button, { variant: 'primary', disabled: answered || data === undefined, onClick: () => answer('rejected') },
                t(data?.replay ? 'replay' : 'reject')),
              h(ui.Button, { variant: 'outline', disabled: answered || data === undefined, onClick: () => answer('allowed-once') }, t('allow'))))))
    }

    const banner = {
      display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12,
      boxSizing: 'border-box', maxWidth: 'var(--dsh-composer-card-max-width)',
      margin: '4px auto', padding: '8px 12px', borderRadius: 14, fontSize: 14,
      background: 'var(--dsw-alias-state-warn-tertiary)', color: 'var(--dsw-alias-label-primary)',
    }
    const button = {
      border: '1px solid var(--dsw-alias-state-warn-secondary)', borderRadius: 12, cursor: 'pointer',
      background: 'var(--dsw-specific-input-major)', color: 'inherit', padding: '6px 12px',
    }

    function apply(ctx) {
      ctx.effect(() => ctx.locale.register(locale, { zh, en }), 'bigrabbit-approval: dictionaries')
      ctx.slots.inject('conversation.composer', () => ctx.slots.register({
        name: 'conversation.composer', priority: 0, locale,
        select: ({ pendingInteraction: p }) =>
          p?.kind === 'approval' && p.callId && p.reason?.startsWith(prefix) ? p : null,
      }, ({ matched, t }) => h(Panel, { key: matched.key, pending: matched, t })))
      // A new DSH connection replays outstanding questions with their original IDs.
      const recover = () => ctx.connection.reconnect()
      let retried

      function Recovery({ session, sessionId, useSessionPendingInteraction, t }) {
        const interaction = useSessionPendingInteraction(state => state.get(sessionId))
        const [missing, setMissing] = useState(null)
        const check = session.running && !interaction
        useEffect(() => {
          setMissing(null)
          if (!check) return
          let stopped = false, timer
          async function poll() {
            try {
              const query = new URLSearchParams({ session: sessionId })
              const response = await fetch('/api/bigrabbit.approvals?' + query, { signal: AbortSignal.timeout(3000) })
              if (response.ok) {
                const { pending } = await response.json()
                if (!stopped) setMissing(pending[0] ?? null)
              }
            } catch {
              // The host owns the deadline even while the page is offline.
            }
            if (!stopped) timer = setTimeout(poll, 2000)
          }
          timer = setTimeout(poll, 2000)
          return () => {
            stopped = true
            clearTimeout(timer)
          }
        }, [check, sessionId])

        const id = missing?.tool_call_id
        useEffect(() => {
          if (!check || !id || retried === id) return
          const timer = setTimeout(() => {
            retried = id
            recover()
          }, 1000)
          return () => clearTimeout(timer)
        }, [check, id])
        if (!check || !missing) return null
        return h('div', { style: { padding: '0 var(--dsh-composer-side-clearance)' } },
          h('div', { role: 'status', style: banner },
            h('span', { style: { overflowWrap: 'anywhere' } }, t('waiting') + ' · ' + missing.tool_name),
            h('button', { type: 'button', onClick: recover, style: button }, t('recover'))))
      }

      ctx.slots.inject('conversation.input.dock', () => ctx.slots.register({
        name: 'conversation.input.dock', id: 'bigrabbit-approval', order: 30, locale,
      }, Recovery))
    }
    return { inject: ['slots', 'locale', 'connection'], apply }
  },
})
