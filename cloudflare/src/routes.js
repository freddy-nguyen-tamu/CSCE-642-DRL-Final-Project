// Read-only Cloudflare API. MongoDB and credentials never enter the browser bundle.
const RUN_ID = /^[A-Za-z0-9._-]{1,120}$/
const MAX_PAGE = 500

const json = (value, status = 200) => Response.json(value, {
  status,
  headers: { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' },
})

const validInteger = (raw, fallback, maximum) => {
  if (raw === null) return fallback
  if (!/^\d+$/.test(raw)) return null
  const parsed = Number(raw)
  return Number.isSafeInteger(parsed) && parsed <= maximum ? parsed : null
}

export const isValidRunId = (value) => RUN_ID.test(value)

export async function handleReplayApi(request, db) {
  const url = new URL(request.url)
  if (request.method !== 'GET') return json({ error: 'Read-only API' }, 405)
  if (url.pathname === '/api/runs') {
    const rows = await db.collection('runs')
      .find({ publishState: 'ready' }, {
        projection: {
          _id: 0, runId: 1, owner: 1, status: 1, profile: 1,
          currentPhase: 1, currentAlgorithm: 1, currentSeed: 1,
          currentTimestep: 1, lastSequence: 1, uploadedAt: 1,
        },
      })
      .sort({ uploadedAt: -1, runId: 1 })
      .limit(100)
      .toArray()
    return json(rows.map((row) => ({ ...row, stale: row.status === 'running' })))
  }

  const match = /^\/api\/runs\/([^/]+)\/(artifacts|events|replay)$/.exec(url.pathname)
  if (!match) return json({ error: 'Endpoint not found' }, 404)
  let runId
  try { runId = decodeURIComponent(match[1]) } catch { return json({ error: 'Invalid run ID' }, 400) }
  if (!isValidRunId(runId)) return json({ error: 'Invalid run ID' }, 400)
  const run = await db.collection('runs').findOne(
    { _id: runId, publishState: 'ready' },
    { projection: { _id: 0 } },
  )
  if (!run) return json({ error: 'Unknown published run' }, 404)

  if (match[2] === 'artifacts') {
    return json({
      runId,
      runManifest: run.runManifest ?? null,
      selectionPlan: run.selectionPlan ?? null,
      finalSummary: run.finalSummary ?? null,
      verdict: run.verdict ?? null,
      replayManifest: run.replayManifest ?? null,
    })
  }

  const afterSequence = validInteger(url.searchParams.get('afterSequence'), 0, Number.MAX_SAFE_INTEGER)
  const limit = validInteger(url.searchParams.get('limit'), MAX_PAGE, MAX_PAGE)
  if (afterSequence === null || limit === null || limit < 1) {
    return json({ error: 'Invalid pagination parameters' }, 400)
  }
  // The publisher writes <=100 consecutive events per chunk. A bounded batch of
  // 12 chunks is enough for the maximum page of 500 events, even with a short
  // final chunk; subsequent pages continue from the previous sequence.
  const chunks = await db.collection('replay_chunks').find(
    { runId, lastSequence: { $gt: afterSequence } },
    { projection: { _id: 0, events: 1 } },
  ).sort({ chunkIndex: 1 }).limit(12).toArray()
  const events = chunks.flatMap((chunk) => chunk.events || [])
    .filter((event) => Number.isSafeInteger(event.sequence) && event.sequence > afterSequence)
    .slice(0, limit)
  return json(events)
}

export async function validReadKey(provided, expected) {
  if (!expected || typeof provided !== 'string') return false
  // Do not short circuit on matching characters; compare fixed-size digests.
  const encoder = new TextEncoder()
  const [a, b] = await Promise.all([
    crypto.subtle.digest('SHA-256', encoder.encode(provided)),
    crypto.subtle.digest('SHA-256', encoder.encode(expected)),
  ])
  const left = new Uint8Array(a)
  const right = new Uint8Array(b)
  let difference = 0
  for (let i = 0; i < left.length; i += 1) difference |= left[i] ^ right[i]
  return difference === 0
}

export function apiError(message, status) {
  return json({ error: message }, status)
}
