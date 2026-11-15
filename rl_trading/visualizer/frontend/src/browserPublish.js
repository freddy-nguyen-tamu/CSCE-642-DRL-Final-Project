// Browser publication is optional: large experiments should use the GitHub CLI
// publisher instead. Neither path ever needs MongoDB credentials in the browser.
const SAFE_RUN = /^[A-Za-z0-9._-]{1,100}$/
const MAX_BROWSER_FILE = 25 * 1024 * 1024
const CHUNK_SIZE = 100
const hex = buffer => [...new Uint8Array(buffer)].map(b => b.toString(16).padStart(2, '0')).join('')

const optionalJson = async (files, name) => {
  const file = files.find(item => item.name === name)
  if (!file) return null
  const result = JSON.parse(await file.text())
  if (!result || typeof result !== 'object' || Array.isArray(result)) {
    throw new Error(`${name} must contain a JSON object`)
  }
  return result
}

export async function bundleFromFiles(selected) {
  const files = Array.from(selected)
  const matches = files.filter(file => file.name === 'events.jsonl')
  if (matches.length !== 1) throw new Error('Select exactly one experiment folder containing replay/events.jsonl')
  const replayFile = matches[0]
  if (replayFile.size > MAX_BROWSER_FILE) {
    throw new Error('For replays over 25 MB, use the GitHub CLI publisher to avoid browser memory limits')
  }
  const raw = await replayFile.arrayBuffer()
  const sha256 = hex(await crypto.subtle.digest('SHA-256', raw))
  const lines = new TextDecoder('utf-8', { fatal: true }).decode(raw).split(/\r?\n/).filter(x => x.trim())
  if (!lines.length) throw new Error('The replay file contains no events')
  const events = []
  let runId = ''
  let prior = 0
  for (const [index, line] of lines.entries()) {
    let event
    try { event = JSON.parse(line) } catch { throw new Error(`Invalid JSON on replay line ${index + 1}`) }
    if (!event || typeof event !== 'object' || Array.isArray(event)
      || !Number.isSafeInteger(event.sequence) || event.sequence <= prior) {
      throw new Error(`Invalid or unordered replay event on line ${index + 1}`)
    }
    if (!runId) runId = event.run_id
    if (event.run_id !== runId || !SAFE_RUN.test(runId || '')) {
      throw new Error(`Invalid or inconsistent run_id on line ${index + 1}`)
    }
    prior = event.sequence
    events.push(event)
  }
  const runManifest = await optionalJson(files, 'run_manifest.json')
  const selectionPlan = await optionalJson(files, 'selection_plan.json')
  const finalSummary = await optionalJson(files, 'final_summary.json')
  const verdict = await optionalJson(files, 'outperformance_verdict.json')
  const replayManifest = await optionalJson(files, 'replay_manifest.json')
  if (replayManifest?.sha256 && replayManifest.sha256 !== sha256) throw new Error('Replay checksum does not match replay_manifest.json')
  if (replayManifest?.event_count != null && replayManifest.event_count !== events.length) {
    throw new Error('Replay event count does not match replay_manifest.json')
  }
  if (runManifest?.run_id && runManifest.run_id !== runId) throw new Error('Run manifest has a different run ID')
  const lastEvent = events.at(-1)
  return {
    sourceRunId: runId, sha256, eventCount: events.length,
    lastEvent: Object.fromEntries(['sequence', 'phase', 'algorithm', 'seed', 'timestep']
      .map(key => [key, lastEvent[key] ?? null])),
    runManifest, selectionPlan, finalSummary, verdict, replayManifest, events,
  }
}

const publishRequest = async (path, body, token = '') => {
  const response = await fetch(path, {
    method: path.endsWith('/chunk') ? 'PUT' : 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', 'X-CSCEDRL-Action': '1',
      ...(token ? { 'X-Upload-Token': token } : {}) },
    body: JSON.stringify(body),
  })
  const json = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(json.error || `Upload failed (HTTP ${response.status})`)
  return json
}

export async function publishFiles(files, onProgress = () => {}) {
  const { events, ...meta } = await bundleFromFiles(files)
  onProgress(`Valid replay: ${events.length.toLocaleString()} recorded frames`)
  const started = await publishRequest('/api/publish/start', meta)
  if (started.status === 'unchanged') return started
  if (started.status !== 'uploading' || !started.uploadToken) throw new Error('Upload did not start correctly')
  const token = started.uploadToken
  for (let offset = 0; offset < events.length; offset += CHUNK_SIZE) {
    const chunk = events.slice(offset, offset + CHUNK_SIZE)
    await publishRequest('/api/publish/chunk', { runId: started.runId,
      chunkIndex: offset / CHUNK_SIZE, events: chunk }, token)
    onProgress(`Uploading frames: ${Math.min(offset + chunk.length, events.length).toLocaleString()} / ${events.length.toLocaleString()}`)
  }
  const completed = await publishRequest('/api/publish/finish', { runId: started.runId }, token)
  if (completed.status !== 'published') throw new Error('Server did not confirm publication')
  return completed
}
