import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { authorizedGithubWriter, handleAuth } from './auth.js'

const base = 'https://csce-642-drl-final-project.example.workers.dev'
const env = {
  GITHUB_APP_CLIENT_ID: 'Iv23TEST',
  GITHUB_APP_CLIENT_SECRET: 'SECRET',
  AUTH_SESSION_SECRET: 'this-is-a-test-secret-that-is-at-least-32-characters-long',
}
const fakeGitHub = async (url, options) => {
  if (url.includes('access_token')) {
    assert.equal(JSON.parse(options.body).client_secret, env.GITHUB_APP_CLIENT_SECRET)
    return Response.json({ access_token: 'ghu_test_user_token' })
  }
  if (url.endsWith('/user')) return Response.json({ login: 'Researcher-B' })
  if (url.includes('/repos/')) {
    assert.match(url, /\/repos\/freddy-nguyen-tamu\/CSCE-642-DRL-Final-Project\/collaborators\/Researcher-B\/permission$/)
    return Response.json({ permission: 'write' })
  }
  throw new Error(`Unexpected API request: ${url}`)
}
const request = (path, headers = {}, method = 'GET') => new Request(base + path, { method, headers })
const takeCookie = (response, name) => {
  const found = response.headers.getSetCookie().find(line => line.startsWith(name + '='))
  assert.ok(found, `Missing cookie ${name}`)
  return found.split(';')[0]
}
const loginStart = async () => {
  const start = await handleAuth(request('/api/auth/login'), env, fakeGitHub)
  assert.equal(start.status, 302)
  const github = new URL(start.headers.get('Location'))
  assert.equal(github.origin, 'https://github.com')
  assert.equal(github.searchParams.has('scope'), false)
  assert.equal(github.searchParams.get('redirect_uri'), base + '/api/auth/callback')
  return { github, cookie: takeCookie(start, '__Host-cscedrl_oauth_state') }
}

describe('GitHub browser OAuth login and write authorization', () => {
  it('allows public browsing without sign-in configuration', async () => {
    const response = await handleAuth(request('/api/auth/me'), {}, fakeGitHub)
    assert.deepEqual(await response.json(), { enabled: false, authenticated: false, login: null })
    assert.equal((await handleAuth(request('/api/auth/login'), {}, fakeGitHub)).status, 503)
    assert.equal(await authorizedGithubWriter(request('/api/publish/start'), {}, fakeGitHub), null)
  })
  it('requires signed OAuth state and rejects mismatched or absent cookies', async () => {
    const { github, cookie } = await loginStart()
    const goodState = github.searchParams.get('state')
    for (const headers of [{ Cookie: cookie }, {}]) {
      const invalid = await handleAuth(request('/api/auth/callback?state=' +
        encodeURIComponent(goodState + 'bad') + '&code=abc', headers), env, fakeGitHub)
      assert.equal(invalid.status, 302)
      assert.equal(invalid.headers.get('Location'), '/?auth=state')
    }
    const missing = await handleAuth(request('/api/auth/callback?state=' + goodState + '&code=abc'), env, fakeGitHub)
    assert.equal(missing.headers.get('Location'), '/?auth=state')
  })
  it('signs in a writer with an encrypted HttpOnly cookie and checks permissions again for writes', async () => {
    const { github, cookie } = await loginStart()
    const callback = await handleAuth(request('/api/auth/callback?state=' +
      github.searchParams.get('state') + '&code=abc', { Cookie: cookie }), env, fakeGitHub)
    assert.equal(callback.headers.get('Location'), '/?auth=success')
    const session = takeCookie(callback, '__Host-cscedrl_session')
    const raw = callback.headers.getSetCookie().find(value => value.startsWith('__Host-cscedrl_session='))
    assert.match(raw, /HttpOnly; Secure; SameSite=Lax/)
    assert.doesNotMatch(session, /gho_test_user_token/)
    const me = await handleAuth(request('/api/auth/me', { Cookie: session }), env, fakeGitHub)
    assert.deepEqual(await me.json(), { enabled: true, authenticated: true, login: 'researcher-b' })
    const allowed = request('/api/publish/start', { Cookie: session,
      Origin: new URL(base).origin, 'X-CSCEDRL-Action': '1' }, 'POST')
    assert.equal(await authorizedGithubWriter(allowed, env, fakeGitHub), 'researcher-b')
    const forgery = request('/api/publish/start', { Cookie: session,
      Origin: 'https://malicious.example', 'X-CSCEDRL-Action': '1' }, 'POST')
    assert.equal(await authorizedGithubWriter(forgery, env, fakeGitHub), null)
    const noHeader = request('/api/publish/start', { Cookie: session,
      Origin: new URL(base).origin }, 'POST')
    assert.equal(await authorizedGithubWriter(noHeader, env, fakeGitHub), null)
    const tampered = request('/api/auth/me', { Cookie: session.replace(/(session=)(.)/, (match, prefix, char) => prefix + (char === 'A' ? 'B' : 'A')) })
    assert.equal((await (await handleAuth(tampered, env, fakeGitHub)).json()).authenticated, false)
    const logout = await handleAuth(request('/api/auth/logout', {
      Cookie: session, Origin: new URL(base).origin, 'X-CSCEDRL-Action': '1',
    }, 'POST'), env, fakeGitHub)
    assert.equal(logout.status, 200)
    assert.match(logout.headers.get('Set-Cookie'), /Max-Age=0/)
  })
  it('rejects a GitHub user without repository push permissions', async () => {
    const { github, cookie } = await loginStart()
    const noPush = async (url, options) => url.includes('/repos/')
      ? Response.json({ permission: 'read' }) : fakeGitHub(url, options)
    const result = await handleAuth(request('/api/auth/callback?state=' +
      github.searchParams.get('state') + '&code=abc', { Cookie: cookie }), env, noPush)
    assert.equal(result.headers.get('Location'), '/?auth=permission')
    assert.equal(result.headers.getSetCookie().some(value => value.startsWith('__Host-cscedrl_session=')), false)
  })
  it('rejects broad OAuth App tokens even if a callback succeeds', async () => {
    const { github, cookie } = await loginStart()
    const oldApp = async (url, options) => url.includes('access_token')
      ? Response.json({ access_token: 'gho_legacy_scope_repo' }) : fakeGitHub(url, options)
    const result = await handleAuth(request('/api/auth/callback?state=' +
      github.searchParams.get('state') + '&code=abc', { Cookie: cookie }), env, oldApp)
    assert.equal(result.headers.get('Location'), '/?auth=denied')
    assert.equal(result.headers.getSetCookie().some(value => value.startsWith('__Host-cscedrl_session=')), false)
  })
  it('refuses the former OAuth App credentials when GitHub App secrets are missing', async () => {
    const oldEnv = { GITHUB_OAUTH_CLIENT_ID: 'Ov23Old', GITHUB_OAUTH_CLIENT_SECRET: 'old',
      AUTH_SESSION_SECRET: env.AUTH_SESSION_SECRET }
    const response = await handleAuth(request('/api/auth/me'), oldEnv, fakeGitHub)
    assert.equal((await response.json()).enabled, false)
  })
  it('retains CLI bearer-token compatibility without a browser cookie', async () => {
    assert.equal(await authorizedGithubWriter(request('/api/publish/start', {
      Authorization: 'Bearer github-cli-token',
    }, 'POST'), env, fakeGitHub), 'researcher-b')
  })
})
