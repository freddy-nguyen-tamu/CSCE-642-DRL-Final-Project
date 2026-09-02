const json = async (response) => {
  if (!response.ok) {
    const text = await response.text()
    const detail = text.trim()
    const suffix = detail && detail.length < 300 ? `: ${detail}` : ''
    throw new Error(`Visualizer backend returned HTTP ${response.status}${suffix}`)
  }
  return response.json()
}

const requestJson = async (url, options = undefined) => {
  try {
    return await fetch(url, options).then(json)
  } catch (error) {
    if (error instanceof TypeError) {
      throw new Error(
        'Visualizer backend is still starting or unavailable. This page will retry automatically.',
      )
    }
    throw error
  }
}

export const listRuns = () => requestJson('/api/runs')
export const getArtifacts = (runId) =>
  requestJson(`/api/runs/${encodeURIComponent(runId)}/artifacts`)
export const getReplay = (runId) =>
  requestJson(`/api/runs/${encodeURIComponent(runId)}/replay`)
export const getEvents = (runId, afterSequence = 0) =>
  requestJson(
    `/api/runs/${encodeURIComponent(runId)}/events?afterSequence=${afterSequence}&limit=5000`,
  )

export const openEventStream = (runId, afterSequence, onEvent, onError) => {
  const source = new EventSource(
    `/api/runs/${encodeURIComponent(runId)}/stream?afterSequence=${afterSequence}`,
  )
  source.addEventListener('training-event', (message) => {
    onEvent(JSON.parse(message.data))
  })
  source.onerror = onError
  return source
}

export const archiveRun = (runId) =>
  requestJson(`/api/runs/${encodeURIComponent(runId)}/archive`, { method: 'POST' })

export const createJiraIssue = (runId) =>
  requestJson(`/api/runs/${encodeURIComponent(runId)}/jira`, { method: 'POST' })
