const types = {
  feat: 'enhancement', fix: 'bug', perf: 'performance', refactor: 'refactor',
  docs: 'documentation', test: 'testing', bench: 'benchmark', release: 'release',
  build: 'maintenance', ci: 'maintenance', chore: 'maintenance',
}

const areas = {
  engine: /^(engine|scheduler|server|serving|concurrency|models|speculative)\b/,
  kernel: /^(kernel|packages\/kernel-cache)\b/,
  memory: /^(memory|kvcache|kv|engine\/cache|moe\/offload_cache)\b/,
  safety: /^(safety|guards|dsh_approval|dsh_safety|scripts\/safety_\w+)\b/,
  cli: /^(cli|control_cli|daemon|monitor|shell)\b/,
  installation: /^(installation|install|setup|pyproject|scripts\/build-release-wheels)\b/,
}

module.exports = function classify(title, files, association) {
  const match = /^([a-z]+)(?:\(([a-z0-9_./-]+)\))?(!)?: (\S.*)$/.exec(title)
  const labels = new Set()
  const valid = Boolean(match && Object.hasOwn(types, match[1]) && /[a-zA-Z]/.test(match[4]))
  const paths = files.map(path => path.replace(/^python\/bigrabbit\//, ''))
  if (valid) {
    labels.add(types[match[1]])
    if (match[2]) paths.push(match[2])
    if (match[3]) labels.add('breaking change')
  }
  for (const [area, pattern] of Object.entries(areas)) {
    if (paths.some(path => pattern.test(path))) labels.add('area: ' + area)
  }
  if (['NONE', 'CONTRIBUTOR', 'FIRST_TIMER', 'FIRST_TIME_CONTRIBUTOR'].includes(association)) {
    labels.add('community contribution')
  }
  return {valid, labels: [...labels]}
}
