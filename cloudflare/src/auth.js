// Repository-scoped GitHub App login. Repository permissions are verified
// on GitHub at sign-in and again on every sensitive operation.
// GitHub App secrets and user tokens never enter frontend JavaScript.
import { githubWriter } from './upload.js'

const SESSION_COOKIE = '__Host-cscedrl_session'
const STATE_COOKIE = '__Host-cscedrl_oauth_state'
const SESSION_SECONDS = 8 * 60 * 60
const STATE_SECONDS = 10 * 60
const json = (value, status = 200) => Response.json(value, {
  status, headers: { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' },
})
const randomBytes = (size) => { const bytes = new Uint8Array(size); crypto.getRandomValues(bytes); return bytes }
const base64url = (bytes) => {
  let binary = ''
  for (const byte of bytes) binary += String.fromCharCode(byte)
  return btoa(binary).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '')
}
const decodeBase64url = (value) => {
  if (!/^[A-Za-z0-9_-]+$/.test(value)) throw new Error('Invalid session')
  const padded = value.replaceAll('-', '+').replaceAll('_', '/')
  const binary = atob(padded + '='.repeat((4 - padded.length % 4) % 4))
  return Uint8Array.from(binary, char => char.charCodeAt(0))
}
const cookieValue = (request, name) => (request.headers.get('cookie') || '')
  .split(';').map(entry => entry.trim()).find(entry => entry.startsWith(name + '='))?.slice(name.length + 1) || ''
const cookie = (name, value, maxAge) => `${name}=${value}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${maxAge}`
const redirect = (target, cookies = []) => {
  const headers = new Headers({ Location: target, 'Cache-Control': 'no-store' })
  for (const item of cookies) headers.append('Set-Cookie', item)
  return new Response(null, { status: 302, headers })
}
const callbackUrl = request => new URL('/api/auth/callback', request.url).href
const hmacKey = async secret => crypto.subtle.importKey('raw', new TextEncoder().encode(secret),
  { name: 'HMAC', hash: 'SHA-256' }, false, ['sign'])
const sessionKey = async secret => {
  const key = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(secret))
  return crypto.subtle.importKey('raw', key, 'AES-GCM', false, ['encrypt', 'decrypt'])
}
const sign = async (text, secret) => base64url(new Uint8Array(await crypto.subtle.sign('HMAC',
  await hmacKey(secret), new TextEncoder().encode(text))))
const newSession = async (token, secret) => {
  const iv = randomBytes(12)
  const payload = JSON.stringify({ token, expires: Date.now() + SESSION_SECONDS * 1000 })
  const encrypted = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await sessionKey(secret), new TextEncoder().encode(payload))
  return `${base64url(iv)}.${base64url(new Uint8Array(encrypted))}`
}
const readSession = async (request, env) => {
  if (!env.AUTH_SESSION_SECRET || env.AUTH_SESSION_SECRET.length < 32) return null
  const value = cookieValue(request, SESSION_COOKIE)
  if (!value || value.length > 2048) return null
  try {
    const [ivValue, encoded, extra] = value.split('.')
    if (!ivValue || !encoded || extra) return null
    const bytes = await crypto.subtle.decrypt(
      { name: 'AES-GCM', iv: decodeBase64url(ivValue) }, await sessionKey(env.AUTH_SESSION_SECRET), decodeBase64url(encoded),
    )
    const decoded = JSON.parse(new TextDecoder().decode(bytes))
    return decoded.expires > Date.now() && typeof decoded.token === 'string' && decoded.token.startsWith('ghu_') && decoded.token.length < 1024
      ? decoded.token : null
  } catch { return null }
}
const authEnabled = env => Boolean(env.GITHUB_APP_CLIENT_ID?.startsWith('Iv')
  && env.GITHUB_APP_CLIENT_SECRET && env.AUTH_SESSION_SECRET?.length >= 32)

// Avoid cookie-based CSRF on writes. CLI clients continue using Bearer tokens.
const sameOriginWrite = request => {
  const origin = request.headers.get('Origin')
  return origin === new URL(request.url).origin && request.headers.get('X-CSCEDRL-Action') === '1'
}

export async function authorizedGithubWriter(request, env, fetchImpl = fetch) {
  if (request.headers.has('Authorization')) return githubWriter(request, fetchImpl)
  if (!sameOriginWrite(request)) return null
  const token = await readSession(request, env)
  if (!token) return null
  return githubWriter(new Request(request.url, { headers: { Authorization: `Bearer ${token}` } }), fetchImpl)
}

export async function handleAuth(request, env, fetchImpl = fetch) {
  const url = new URL(request.url)
  if (url.pathname === '/api/auth/me' && request.method === 'GET') {
    const enabled = authEnabled(env)
    const token = enabled ? await readSession(request, env) : null
    let login = null
    if (token) {
      try { login = await githubWriter(new Request(request.url, { headers: { Authorization: `Bearer ${token}` } }), fetchImpl) }
      catch (error) { console.error('GitHub permission verification failed:', error?.name || 'error') }
    }
    return json({ enabled, authenticated: Boolean(login), login })
  }
  if (url.pathname === '/api/auth/logout' && request.method === 'POST') {
    if (!sameOriginWrite(request)) return json({ error: 'Invalid sign-out request' }, 403)
    return new Response(JSON.stringify({ authenticated: false }), { status: 200, headers: {
      'Content-Type': 'application/json', 'Cache-Control': 'no-store',
      'Set-Cookie': cookie(SESSION_COOKIE, '', 0),
    } })
  }
  if (url.pathname === '/api/auth/login' && request.method === 'GET') {
    if (!authEnabled(env)) return json({ error: 'Repository-scoped GitHub App login is not configured for this Worker.' }, 503)
    const rawState = base64url(randomBytes(32))
    const createdAt = Math.floor(Date.now() / 1000)
    const signature = await sign(`${rawState}.${createdAt}`, env.AUTH_SESSION_SECRET)
    const oauth = new URL('https://github.com/login/oauth/authorize')
    oauth.searchParams.set('client_id', env.GITHUB_APP_CLIENT_ID)
    oauth.searchParams.set('redirect_uri', callbackUrl(request))
    oauth.searchParams.set('state', rawState)
    oauth.searchParams.set('allow_signup', 'false')
    return redirect(oauth.href, [cookie(STATE_COOKIE, `${rawState}.${createdAt}.${signature}`, STATE_SECONDS)])
  }
  if (url.pathname === '/api/auth/callback' && request.method === 'GET') {
    const fail = reason => redirect(`/?auth=${reason}`, [cookie(STATE_COOKIE, '', 0)])
    if (!authEnabled(env)) return fail('setup')
    const value = cookieValue(request, STATE_COOKIE)
    const [state, timestamp, sig, extra] = value.split('.')
    const now = Math.floor(Date.now() / 1000)
    if (!state || !/^\d+$/.test(timestamp || '') || !sig || extra
      || now - Number(timestamp) < 0 || now - Number(timestamp) > STATE_SECONDS) return fail('state')
    const expected = await sign(`${state}.${timestamp}`, env.AUTH_SESSION_SECRET)
    // State signature is checked against the stored state before exchanging code.
    if (sig !== expected || url.searchParams.get('state') !== state) return fail('state')
    if (url.searchParams.has('error')) return fail('cancelled')
    const code = url.searchParams.get('code')
    if (!code || code.length > 512) return fail('state')
    try {
      const exchange = await fetchImpl('https://github.com/login/oauth/access_token', {
        method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/json', 'User-Agent': 'CSCEDRL-Worker' },
        body: JSON.stringify({ client_id: env.GITHUB_APP_CLIENT_ID, client_secret: env.GITHUB_APP_CLIENT_SECRET,
          code, redirect_uri: callbackUrl(request) }),
      })
      if (!exchange.ok) return fail('service')
      const data = await exchange.json()
      // GitHub App user tokens start with ghu_. Reject tokens from the retired OAuth App.
      if (typeof data.access_token !== 'string' || !data.access_token.startsWith('ghu_')) return fail('denied')
      const login = await githubWriter(new Request(request.url, { headers: {
        Authorization: `Bearer ${data.access_token}`,
      } }), fetchImpl)
      if (!login) return fail('permission')
      return redirect('/?auth=success', [cookie(STATE_COOKIE, '', 0),
        cookie(SESSION_COOKIE, await newSession(data.access_token, env.AUTH_SESSION_SECRET), SESSION_SECONDS)])
    } catch (error) {
      console.error('GitHub OAuth callback failed:', error?.name || 'error')
      return fail('service')
    }
  }
  return json({ error: 'Authentication endpoint not found' }, 404)
}
