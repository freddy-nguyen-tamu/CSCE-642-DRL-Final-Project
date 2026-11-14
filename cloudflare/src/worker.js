import { MongoClient } from 'mongodb'
import { apiError, handleReplayApi, validReadKey } from './routes.js'

export default {
  async fetch(request, env) {
    const url = new URL(request.url)
    if (!url.pathname.startsWith('/api/')) return env.ASSETS.fetch(request)

    if (url.pathname === '/api/health') {
      return Response.json({
        status: env.MONGODB_URI && env.REPLAY_ACCESS_KEY ? 'configured' : 'setup_required',
        service: 'cscedrl-cloudflare-mongodb',
      }, { headers: { 'Cache-Control': 'no-store' } })
    }
    if (!env.MONGODB_URI || !env.REPLAY_ACCESS_KEY) {
      return apiError('MongoDB or replay access key is not configured in Cloudflare secrets.', 503)
    }
    if (!(await validReadKey(request.headers.get('X-Replay-Key') || '', env.REPLAY_ACCESS_KEY))) {
      return apiError('Enter the shared replay access key to browse published experiments.', 401)
    }
    let client
    try {
      client = new MongoClient(env.MONGODB_URI, {
        maxPoolSize: 1,
        minPoolSize: 0,
        serverSelectionTimeoutMS: 5000,
        connectTimeoutMS: 5000,
      })
      await client.connect()
      return await handleReplayApi(request, client.db(env.MONGODB_DATABASE || 'cscedrl'))
    } catch (error) {
      console.error('Replay API database request failed:', error?.name || 'error')
      return apiError('Could not connect to MongoDB. Check Atlas network access, read permissions, and Cloudflare secrets.', 503)
    } finally {
      if (client) await client.close().catch(() => {})
    }
  },
}
