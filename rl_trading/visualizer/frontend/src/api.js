const json = async (response) => {
  if (!response.ok) {
    const text = await response.text()
    throw new Error(`${response.status} ${response.statusText}: ${text}`)
  }
  return response.json()
}

export const listRuns = () => fetch('/api/runs').then(json)
export const getArtifacts = (runId) => fetch(`/api/runs/${encodeURIComponent(runId)}/artifacts`).then(json)
export const getReplay = (runId) => fetch(`/api/runs/${encodeURIComponent(runId)}/replay`).then(json)
export const getEvents = (runId, afterSequence = 0) =>
  fetch(`/api/runs/${encodeURIComponent(runId)}/events?afterSequence=${afterSequence}&limit=5000`).then(json)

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
  fetch(`/api/runs/${encodeURIComponent(runId)}/archive`, { method: 'POST' }).then(json)

export const createJiraIssue = (runId) =>
  fetch(`/api/runs/${encodeURIComponent(runId)}/jira`, { method: 'POST' }).then(json)
