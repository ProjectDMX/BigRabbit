// Browser half: a "BigRabbit" action in each finished turn's footer, next to DSH's own
// usage and time, opening the engine's view of that turn. A turn that ended without an
// answer (Safety halt, error, cancel) gets the same action before its action row. The
// session stats bar under the composer shows the engine's numbers in place of DSH's.
window.__ModuleLoader__.load({
  id: 'bigrabbit-dsh-metrics',
  factory: require => {
    const { createElement: h, useEffect, useState } = require('react')
    const { createPortal } = require('react-dom')

    const NS = 'bigrabbit-metrics'
    const en = {
      title: 'BigRabbit server metrics for this turn',
      loading: 'Loading…',
      otherProcess: 'This DSH process did not run this turn.',
      dshDown: 'DSH could not be reached',
      serverDown: 'BigRabbit server unreachable',
      changed: 'BigRabbit server or model changed. Run br launch dsh to reconnect.',
      noRecords: 'No BigRabbit records for this turn (expired or never sent)',
      requests: 'Per-request engine',
      requestsNote: '{count} successful, summed over this turn',
      input: 'Input',
      inputReported: '{full} full · {cached} cached ({hit}%) · {uncached} uncached',
      inputUnreported: '{full} full · cached unreported (the server runs with --no-enable-cache-report; drop it)',
      output: 'Output',
      outputValue: '{engine} engine · {released} released',
      prefillCache: 'Prefill incl. cache',
      prefillComputed: 'Prefill computed',
      decode: 'Decode released',
      firstToken: 'First token',
      firstTokenValue: 'engine {engine} · frontend {frontend} (first request)',
      others: 'Other attempts',
      rejected: 'rejected', failed: 'failed', cancelled: 'cancelled', retried: 'retried',
      partial: 'Partial turn',
      partialNote: 'records found for {found} of {steps} steps (older records expire after 512 requests)',
      phases: 'Server-wide when this turn ended',
      phasesNote: 'read at {time}; all requests over the last {seconds} s; engine report {age} s old',
      phasesStale: 'read at {time}: no engine report in the last {seconds} s (latest {age} s old), so no rate',
      phasesNone: 'server statistics unavailable',
      wave: 'Wave prefill',
      effective: 'Effective decode',
      client: 'DSH client',
      clientNote: 'its own timing',
      firstDelta: 'First delta',
      firstDeltaValue: '{ms} after step start',
      sessionTitle: 'BigRabbit server metrics for this session',
      sessionNote: '{count} successful requests this session has kept, summed',
      firstTokenMean: 'engine {engine}, mean of {count} requests',
      barSession: 'BigRabbit session',
      barDecode: 'decode {rate}',
      barPrefill: 'prefill computed {rate}',
      barCache: 'cache hit {hit}%',
      barCacheUnreported: 'cache unreported',
      barTtft: 'engine first token, mean {ms}',
      barNone: 'no successful requests ({others})',
    }
    const zh = {
      title: '本轮 BigRabbit 服务端指标',
      loading: '加载中…',
      otherProcess: '本轮不是由当前 DSH 进程运行的。',
      dshDown: '无法连接 DSH',
      serverDown: '无法连接 BigRabbit 服务',
      changed: 'BigRabbit 服务或模型已更换，请重新运行 br launch dsh 连接。',
      noRecords: '本轮没有 BigRabbit 记录（已过期或未发送）',
      requests: '单请求引擎指标',
      requestsNote: '本轮 {count} 个成功请求合计',
      input: '输入',
      inputReported: '全部 {full} · 缓存 {cached}（{hit}%）· 未缓存 {uncached}',
      inputUnreported: '全部 {full} · 缓存未报告（服务以 --no-enable-cache-report 启动，去掉该参数即可）',
      output: '输出',
      outputValue: '引擎 {engine} · 已发送 {released}',
      prefillCache: '预填充（含缓存）',
      prefillComputed: '预填充（实际计算）',
      decode: '解码（已发送）',
      firstToken: '首 token',
      firstTokenValue: '引擎 {engine} · 前端 {frontend}（首个请求）',
      others: '其他尝试',
      rejected: '被拒绝', failed: '失败', cancelled: '已取消', retried: '已重试',
      partial: '本轮不完整',
      partialNote: '{steps} 个步骤中找到 {found} 个的记录（记录在 512 个请求后过期）',
      phases: '本轮结束时全服务',
      phasesNote: '{time} 读取；全服务近 {seconds} 秒；引擎报告 {age} 秒前',
      phasesStale: '{time} 读取：近 {seconds} 秒内没有引擎报告（最新的在 {age} 秒前），不显示速率',
      phasesNone: '服务统计暂不可用',
      wave: 'Wave 预填充',
      effective: '有效解码',
      client: 'DSH 客户端',
      clientNote: 'DSH 自身计时',
      firstDelta: '首个增量',
      firstDeltaValue: '步骤开始后 {ms}',
      sessionTitle: '本会话 BigRabbit 服务端指标',
      sessionNote: '本会话已保留的 {count} 个成功请求合计',
      firstTokenMean: '引擎 {engine}，{count} 个请求平均',
      barSession: 'BigRabbit 会话',
      barDecode: '解码 {rate}',
      barPrefill: '实际预填充 {rate}',
      barCache: '缓存命中 {hit}%',
      barCacheUnreported: '缓存未报告',
      barTtft: '引擎首 token 均值 {ms}',
      barNone: '没有成功请求（{others}）',
    }

    const number = (value, digits = 0) => value.toLocaleString('en-US', { maximumFractionDigits: digits })
    const ms = value => value == null ? '—' : `${number(value)} ms`
    const sum = (rows, read) => rows.reduce((total, row) => total + read(row), 0)
    // The denominator is busy time only: the summed engine spans, never idle or polling time.
    const per = ([tokens, seconds] = []) => seconds > 0 ? `${number(tokens / seconds)} tok/s (${number(tokens)} / ${number(seconds, 2)} s)` : '—'
    const tps = ([tokens, seconds] = []) => seconds > 0 ? `${number(tokens / seconds)} tok/s` : '—'

    // [tokens, seconds] summed over the requests whose span was measured.
    function spans(rows, tokens, span, measured) {
      rows = rows.filter(row => row[measured] !== null)
      return rows.length ? [sum(rows, tokens), sum(rows, row => row[span]) / 1000] : undefined
    }

    // "<session>:<turn>:<step>:<attempt>": the step, and the attempt number.
    const stepOf = row => row.client_id.slice(0, row.client_id.lastIndexOf(':'))
    const attemptOf = row => Number(row.client_id.slice(row.client_id.lastIndexOf(':') + 1))
    const byCall = (a, b) => a.client_id.localeCompare(b.client_id, 'en', { numeric: true })

    // Each step counts once, by its last successful attempt (what DSH showed); the rest
    // were retried, rejected, failed or cancelled.
    function shown(requests) {
      const last = new Map()
      for (const row of requests.filter(row => row.outcome === 'successful'))
        if (!last.has(stepOf(row)) || attemptOf(row) > attemptOf(last.get(stepOf(row)))) last.set(stepOf(row), row)
      const done = [...last.values()].sort(byCall)
      return { done, others: requests.filter(row => !done.includes(row)) }
    }

    function measure(done, client) {
      const full = sum(done, row => row.prompt_tokens)
      const cached = sum(done, row => row.cached_prompt_tokens)
      return {
        full, cached, hit: full ? number(100 * cached / full, 2) : 0,
        // Without a successful request there is no cache figure to report.
        reported: done.length > 0 && done.every(row => client[stepOf(row)]?.cache_reported),
        prefill: spans(done, row => row.prompt_tokens, 'prefill_ms', 'prefill_tps'),
        computed: spans(done, row => row.prefill_tokens, 'prefill_ms', 'prefill_compute_tps'),
        decode: spans(done, row => row.completion_tokens, 'decode_ms', 'decode_tps'),
        firsts: done.map(row => row.engine?.first_token_ms).filter(value => value != null),
      }
    }
    const mean = values => values.length ? sum(values, value => value) / values.length : null

    function outcomes(others, t) {
      const counts = new Map()
      for (const row of others) {
        // As the server records it; how far a failed call got is not inferred here.
        const label = t(row.outcome === 'successful' ? 'retried' : row.outcome)
        counts.set(label, (counts.get(label) ?? 0) + 1)
      }
      return [...counts].map(([label, count]) => `${label} ×${count}`).join(', ')
    }

    // The rows the turn panel and the session details share; `first` is the turn panel's own.
    // Without a successful request only the count and the other attempts show, never zeros.
    function requestRows({ done, others }, client, note, first, t) {
      const m = measure(done, client)
      const rows = [[t('requests'), t(note, { count: done.length }), true]]
      if (done.length) rows.push(
        [t('input'), m.reported
          ? t('inputReported', { full: number(m.full), cached: number(m.cached), hit: m.hit, uncached: number(m.full - m.cached) })
          : t('inputUnreported', { full: number(m.full) })],
        // Engine output only when every request reported it, never a sum of some.
        [t('output'), t('outputValue', { engine: done.every(row => row.engine) ? number(sum(done, row => row.engine.output_tokens)) : '—',
          released: number(sum(done, row => row.completion_tokens)) })],
        [t('prefillCache'), per(m.prefill)],
        [t('prefillComputed'), per(m.computed)],
        [t('decode'), per(m.decode)],
        [t('firstToken'), first ? t('firstTokenValue', { engine: ms(first.engine?.first_token_ms), frontend: ms(first.ttft_ms) })
          : m.firsts.length ? t('firstTokenMean', { engine: ms(mean(m.firsts)), count: m.firsts.length }) : '—'],
      )
      if (others.length) rows.push([t('others'), outcomes(others, t)])
      return rows
    }

    // The server's own trailing-window phase rates read when the turn ended, as `br monitor`
    // shows them. With no engine report inside the window the rates would describe older work,
    // so none show.
    const rate = value => value == null ? '—' : `${number(value)} tok/s`
    function serverRows(engine, t) {
      if (!engine) return [[t('phases'), t('phasesNone'), true]]
      const facts = { time: new Date(engine.read_at).toLocaleTimeString('en-GB'), seconds: number(engine.window_s, 1),
        age: engine.engine_age_s == null ? '—' : number(engine.engine_age_s, 1) }
      if (!(engine.engine_age_s <= engine.window_s)) return [[t('phases'), t('phasesStale', facts), true]]
      return [[t('phases'), t('phasesNote', facts), true],
        [t('wave'), rate(engine.wave_prefill_tps)], [t('effective'), rate(engine.effective_decode_tps)]]
    }

    function turnRows({ steps, requests, client, engine }, t) {
      const calls = shown(requests)
      const first = calls.done[0]
      const found = new Set(requests.map(stepOf))
      const rows = steps.every(step => found.has(step)) ? [] : [[t('partial'),
        t('partialNote', { found: steps.filter(step => found.has(step)).length, steps: steps.length })]]
      rows.push(...requestRows(calls, client, 'requestsNote', first ?? null, t))
      rows.push(...serverRows(engine, t))
      rows.push([t('client'), t('clientNote'), true],
        [t('firstDelta'), t('firstDeltaValue', { ms: ms(first && client[stepOf(first)]?.first_delta_ms) })])
      return rows
    }

    // A session's calls, fetched again whenever `trigger` changes.
    function useCalls(sessionId, trigger) {
      const [data, setData] = useState(null)
      useEffect(() => {
        let live = true
        fetch('/api/bigrabbit.session?' + new URLSearchParams({ session: sessionId }))
          .then(reply => reply.ok ? reply.json() : { dshDown: true }, () => ({ dshDown: true }))
          .then(value => { if (live) setData(value) })
        return () => { live = false }
      }, [sessionId, trigger])
      return data
    }

    // Open toward the larger side of the window.
    function placeBy(element) {
      const { top, bottom, left } = element.getBoundingClientRect()
      return top > innerHeight / 2 ? { bottom: innerHeight - top + 6, left, maxHeight: top - 12 }
        : { top: bottom + 6, left, maxHeight: innerHeight - bottom - 12 }
    }
    const Panel = ({ title, place, rows }) => createPortal(h('div', { role: 'dialog', 'aria-label': title, style: { ...panel, ...place } },
      h('div', { style: { ...heading, marginBottom: 10 } }, title),
      h('dl', { style: grid }, rows.flatMap(([label, value, section], index) => [
        h('dt', { key: 'l' + index, style: section ? heading : null }, label),
        h('dd', { key: 'v' + index, style: { margin: 0 } }, value),
      ]))), document.body)

    // Stands in for DSH's own session stats bar, whose speed divides output by DSH's client
    // timing and so counts output Safety released at once as near-instant decoding.
    function BigRabbitStats({ sessionId, useProjection, t }) {
      const data = useCalls(sessionId, useProjection('sessionStats')?.steps)
      const [place, setPlace] = useState(null)
      // Unreachable says so instead of hiding; nothing yet (loading, no calls) shows nothing.
      const down = data?.changed ? 'changed' : data?.dshDown ? 'dshDown' : data?.requests === null ? 'serverDown' : null
      if (down) return h('div', { style: trigger }, `${t('barSession')} · ${t(down)}`)
      if (!data?.requests?.length) return null
      const calls = shown(data.requests)
      const m = measure(calls.done, data.client)
      const label = [t('barSession'), ...calls.done.length
        ? [t('barDecode', { rate: tps(m.decode) }), t('barPrefill', { rate: tps(m.computed) }),
          m.reported ? t('barCache', { hit: m.hit }) : t('barCacheUnreported'), t('barTtft', { ms: ms(mean(m.firsts)) })]
        : [t('barNone', { others: outcomes(calls.others, t) })]].join(' · ')
      return h('div', null,
        h('button', { type: 'button', 'aria-expanded': !!place, style: trigger, onClick: event => setPlace(place ? null : placeBy(event.currentTarget)) }, label),
        place && h(Panel, { title: t('sessionTitle'), place, rows: requestRows(calls, data.client, 'sessionNote', null, t) }))
    }

    function BigRabbitTurn({ query, t }) {
      const [view, setView] = useState(null)
      async function toggle(event) {
        if (view) return setView(null)
        const place = placeBy(event.currentTarget)
        setView({ place, rows: [['', t('loading')]] })
        let rows
        try {
          const reply = await fetch('/api/bigrabbit.turn?' + new URLSearchParams(query))
          const data = reply.ok && await reply.json()
          rows = !reply.ok ? [['', t(reply.status === 404 ? 'otherProcess' : 'dshDown')]]
            : data.requests === null ? [['', t(data.changed ? 'changed' : 'serverDown')]]
              : data.requests.length ? turnRows(data, t) : [['', t('noRecords')]]
        } catch {
          rows = [['', t('dshDown')]]
        }
        setView(current => current && { place, rows })
      }
      return h('span', null,
        h('button', { type: 'button', onClick: toggle, 'aria-expanded': !!view, style: trigger }, 'BigRabbit'),
        view && h(Panel, { title: t('title'), ...view }))
    }

    const trigger = { background: 'none', border: 'none', borderRadius: 28, padding: '6px 8px', cursor: 'pointer', fontSize: 13, color: 'var(--dsw-alias-label-tertiary)' }
    const panel = { position: 'fixed', zIndex: 1100, overflowY: 'auto', minWidth: 300, maxWidth: 520, padding: 16, borderRadius: 12, fontSize: 12, lineHeight: '18px', background: 'var(--dsw-specific-menu)', boxShadow: 'var(--dsw-elevation-prominent)', color: 'var(--dsw-alias-label-secondary)' }
    const grid = { display: 'grid', gridTemplateColumns: 'max-content 1fr', gap: '6px 16px', margin: 0 }
    const heading = { color: 'var(--dsw-alias-label-primary)', fontWeight: 500 }

    return {
      inject: ['slots', 'locale'],
      apply: ctx => {
        ctx.effect(() => ctx.locale.register(NS, { zh, en }), 'bigrabbit-metrics: dictionaries')
        ctx.slots.inject('conversation.chat.assistant-actions', () => ctx.slots.register({
          name: 'conversation.chat.assistant-actions',
          id: 'bigrabbit-metrics',
          order: 20,
          locale: NS,
        }, ({ messageId, t }) => h(BigRabbitTurn, { query: { message: messageId }, t })))
        // A finished turn without an answer (reasoning only, or a stop, block or error before any
        // text) has no action row to hold the button; DSH then hands the tail the turn's own end
        // instead of a closing answer, so exactly one of the two places shows it.
        ctx.slots.inject('conversation.chat.turnTail', () => ctx.slots.register({
          name: 'conversation.chat.turnTail',
          priority: 100,
          locale: NS,
          select: owner => owner.turn.end !== undefined && owner.seq === owner.turn.end.seq ? owner : null,
        }, ({ sessionId, turn, t }) => h(BigRabbitTurn, { query: { session: sessionId, turn: turn.turn }, t })))
        // DSH's own stats bar has this list id at priority 0; the lower priority renders instead.
        ctx.slots.inject('conversation.composer.dock', () => ctx.slots.register({
          name: 'conversation.composer.dock',
          id: 'stats',
          order: 0,
          priority: -1,
          locale: NS,
        }, BigRabbitStats))
      },
    }
  },
})
