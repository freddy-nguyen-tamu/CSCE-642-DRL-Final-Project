// The local Spring Boot server and the read-only Cloudflare Worker share the
// same /api/runs contract. No MongoDB credentials are ever shipped to Vue.

const json = async (response) => {
  if (!response.ok) {
    const body = await response.text()
    let detail = ''
    try { detail = JSON.parse(body).error || '' } catch { detail = body.trim().slice(0, 160) }
    const error = new Error(`Replay API returned HTTP ${response.status}${detail ? `: ${detail}` : ''}`)
    error.status = response.status
    throw error
  }
  return response.json()
}

const requestJson = async (url, options = undefined) => {
  try {
    return await fetch(url, options).then(json)
  } catch (error) {
    if (error instanceof TypeError) {
      throw new Error('Replay API is unreachable. Check the server or Cloudflare Worker deployment.')
    }
    throw error
  }
}

export const listRuns = () => requestJson('/api/runs')
export const getArtifacts = (runId) =>
  requestJson(`/api/runs/${encodeURIComponent(runId)}/artifacts`)
export const getEvents = (runId, afterSequence = 0) =>
  requestJson(`/api/runs/${encodeURIComponent(runId)}/events?afterSequence=${afterSequence}&limit=500`)

// Read in bounded pages so substantial experiments fit the Worker memory limit.
// This also works against Spring Boot's existing paginated /events endpoint.
export const getReplay = async (runId) => {
  const events = []
  let cursor = 0
  for (let page = 0; page < 20000; page += 1) {
    const batch = await getEvents(runId, cursor)
    if (!Array.isArray(batch)) throw new Error('Replay API returned an invalid event batch')
    if (!batch.length) return events
    for (const event of batch) {
      if (!Number.isSafeInteger(event.sequence) || event.sequence <= cursor) {
        throw new Error('Replay sequences are not strictly increasing')
      }
      cursor = event.sequence
      events.push(event)
    }
    if (batch.length < 500) return events
  }
  throw new Error('Replay exceeds the maximum supported event count')
}

export const openEventStream = (runId, afterSequence, onEvent, onError) => {
  const source = new EventSource(
    `/api/runs/${encodeURIComponent(runId)}/stream?afterSequence=${afterSequence}`,
  )
  source.addEventListener('training-event', (message) => onEvent(JSON.parse(message.data)))
  source.onerror = onError
  return source
}

export const downloadReplayCsv = (runId, events) => {
  if (!events.length) return
  const columns = [
    'sequence', 'occurred_at_utc', 'event_type', 'phase', 'algorithm', 'seed',
    'timestep', 'latest_reward', 'mean_reward_100', 'sharpe_ratio',
    'portfolio_value', 'drawdown',
  ]
  const quote = (value) => {
    if (value == null) return ''
    const string = String(value)
    return /[",\r\n]/.test(string) ? `"${string.replaceAll('"', '""')}"` : string
  }
  const body = [columns.join(','), ...events.map((event) =>
    columns.map((key) => quote(event[key])).join(','))].join('\r\n')
  const url = URL.createObjectURL(new Blob([body], { type: 'text/csv;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `${runId}-events.csv`
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

// Guests read public replays. A signed-in collaborator may manage runs via
// the HttpOnly GitHub OAuth cookie; the token is never exposed to Vue.
export const getAuthStatus = () => requestJson('/api/auth/me')
export const signOutGithub = () => requestJson('/api/auth/logout', {
  method: 'POST', credentials: 'same-origin',
  headers: { 'X-CSCEDRL-Action': '1' },
})
export const deletePublishedRun = (runId) => requestJson(
  `/api/publish/runs/${encodeURIComponent(runId)}`, {
    method: 'DELETE', credentials: 'same-origin',
    headers: { 'X-CSCEDRL-Action': '1' },
  },
)
