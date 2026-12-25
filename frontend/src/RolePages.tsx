import { useEffect, useState } from 'react'
import { Download, RefreshCw } from 'lucide-react'
import { apiRequest, downloadFile } from './api'

type Role = 'user' | 'admin' | 'researcher' | 'support'
type Account = {
  id: string
  email: string
  full_name: string
  role: Role
  disabled: boolean
  onboarding_completed: boolean
  research_consent: boolean
  created_at?: string
}
type Json = Record<string, unknown>

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="panel">
      <h3>{title}</h3>
      {children}
    </div>
  )
}

function Message({ text, isError }: { text: string; isError?: boolean }) {
  if (!text) return null
  return <p className={`feedback-message ${isError ? 'feedback-error' : 'feedback-success'}`} role={isError ? 'alert' : 'status'}>{text}</p>
}

function formatValue(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(3)
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}

/** Renders nested JSON reports as labelled key/value groups. */
function KeyValues({ data }: { data: Json }) {
  return (
    <dl className="kv-list">
      {Object.entries(data).map(([key, value]) => (
        value !== null && typeof value === 'object' && !Array.isArray(value)
          ? (
            <div className="kv-group" key={key}>
              <dt>{key.replaceAll('_', ' ')}</dt>
              <dd><KeyValues data={value as Json} /></dd>
            </div>
          )
          : (
            <div className="kv-row" key={key}>
              <dt>{key.replaceAll('_', ' ')}</dt>
              <dd>{Array.isArray(value) ? value.map(formatValue).join(', ') || '—' : formatValue(value)}</dd>
            </div>
          )
      ))}
    </dl>
  )
}

function useLoad<T>(path: string, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)
  useEffect(() => {
    let active = true
    apiRequest<T>(path)
      .then((result) => { if (active) { setData(result); setError('') } })
      .catch((loadError: unknown) => { if (active) setError(loadError instanceof Error ? loadError.message : 'Unable to load.') })
    return () => { active = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, reload, ...deps])
  return { data, error, refresh: () => setReload((value) => value + 1) }
}

export function AdminPage({ currentUserEmail }: { currentUserEmail: string }) {
  const users = useLoad<{ users: Account[]; roles: Role[] }>('/admin/users')
  const stats = useLoad<Json>('/admin/stats?days=7')
  const compliance = useLoad<Json>('/admin/compliance')
  const audit = useLoad<{ entries: { id: string; actor_id: string; action: string; target?: string; created_at: string; details: Json }[] }>('/admin/audit?limit=50')
  const [message, setMessage] = useState({ text: '', isError: false })

  const update = async (account: Account, change: Partial<Pick<Account, 'role' | 'disabled'>>) => {
    try {
      await apiRequest(`/admin/users/${account.id}`, { method: 'PATCH', body: JSON.stringify(change) })
      setMessage({ text: `Updated ${account.email}.`, isError: false })
      users.refresh()
      audit.refresh()
    } catch (updateError) {
      setMessage({ text: updateError instanceof Error ? updateError.message : 'Update failed.', isError: true })
    }
  }

  return (
    <div className="page-stack role-page">
      <Section title="Users and permissions">
        <Message text={users.error || message.text} isError={Boolean(users.error) || message.isError} />
        <div className="table-wrap">
          <table className="data-table">
            <thead><tr><th>Name</th><th>Email</th><th>Role</th><th>Status</th><th>Research consent</th></tr></thead>
            <tbody>
              {users.data?.users.map((account) => (
                <tr key={account.id}>
                  <td>{account.full_name}</td>
                  <td>{account.email}</td>
                  <td>
                    <select aria-label={`Role for ${account.email}`} value={account.role} disabled={account.email === currentUserEmail}
                      onChange={(event) => void update(account, { role: event.target.value as Role })}>
                      {users.data?.roles.map((role) => <option key={role} value={role}>{role}</option>)}
                    </select>
                  </td>
                  <td>
                    <button type="button" className="ghost-btn" disabled={account.email === currentUserEmail}
                      onClick={() => void update(account, { disabled: !account.disabled })}>
                      {account.disabled ? 'Enable' : 'Disable'}
                    </button>
                  </td>
                  <td>{account.research_consent ? 'Yes' : 'No'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
      <div className="content-grid two-up">
        <Section title="Usage and performance (last 7 days)">
          {stats.data ? <KeyValues data={stats.data} /> : <Message text={stats.error} isError />}
        </Section>
        <Section title="Data security and compliance">
          {compliance.data ? <KeyValues data={compliance.data} /> : <Message text={compliance.error} isError />}
        </Section>
      </div>
      <Section title="Audit log">
        <ul className="event-list">
          {audit.data?.entries.map((entry) => (
            <li key={entry.id}><time>{new Date(entry.created_at).toLocaleString()}</time> <strong>{entry.action}</strong> {entry.target ? `→ ${entry.target}` : ''} <small>{JSON.stringify(entry.details)}</small></li>
          ))}
          {audit.data?.entries.length === 0 && <li>No audit entries yet.</li>}
        </ul>
      </Section>
    </div>
  )
}

export function ResearchPage() {
  const effectiveness = useLoad<Json>('/research/effectiveness')
  const evaluation = useLoad<{ summary: Record<string, Json>; scenarios: number; note: string }>('/research/context-evaluation')
  const [message, setMessage] = useState({ text: '', isError: false })

  const download = async (format: 'json' | 'csv') => {
    try {
      await downloadFile(`/research/export?format=${format}`, `evotwin_research_export.${format}`)
      setMessage({ text: 'Anonymized export downloaded. The download was recorded in the audit log.', isError: false })
    } catch (exportError) {
      setMessage({ text: exportError instanceof Error ? exportError.message : 'Export failed.', isError: true })
    }
  }

  return (
    <div className="page-stack role-page">
      <Section title="Personalization effectiveness">
        <p className="text-copy">Aggregated over users who opted in to research. Breakdowns appear once the cohort is large enough to protect privacy.</p>
        {effectiveness.data ? <KeyValues data={effectiveness.data} /> : <Message text={effectiveness.error} isError />}
      </Section>
      <Section title="Anonymized data export">
        <p className="text-copy">Pseudonymous participants, age bands only, and no free text: domains, context keys and scores, ratings and twin updates.</p>
        <div className="settings-actions">
          <button type="button" className="ghost-btn" onClick={() => void download('csv')}><Download size={16} /> Export CSV</button>
          <button type="button" className="ghost-btn" onClick={() => void download('json')}><Download size={16} /> Export JSON</button>
        </div>
        <Message text={message.text} isError={message.isError} />
      </Section>
      <Section title="Context construction benchmark">
        {evaluation.data ? (
          <>
            <p className="text-copy">{evaluation.data.scenarios} labelled scenarios. {evaluation.data.note}</p>
            <KeyValues data={evaluation.data.summary} />
          </>
        ) : <Message text={evaluation.error} isError />}
      </Section>
    </div>
  )
}

export function SupportPage() {
  const status = useLoad<Json>('/support/status')
  const events = useLoad<{ events: { id: string; level: string; source: string; message: string; created_at: string }[] }>('/support/events?limit=100')
  const [message, setMessage] = useState({ text: '', isError: false })
  const [busy, setBusy] = useState(false)

  const run = async (path: string, label: string) => {
    setBusy(true)
    try {
      const result = await apiRequest<Json>(path, { method: 'POST' })
      setMessage({ text: `${label}: ${JSON.stringify(result)}`, isError: false })
      status.refresh()
    } catch (runError) {
      setMessage({ text: runError instanceof Error ? runError.message : `${label} failed.`, isError: true })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page-stack role-page">
      <Section title="System status">
        {status.data ? <KeyValues data={status.data} /> : <Message text={status.error} isError />}
        <div className="settings-actions">
          <button type="button" className="ghost-btn" onClick={status.refresh}><RefreshCw size={16} /> Refresh</button>
          <button type="button" className="ghost-btn" disabled={busy} onClick={() => void run('/support/vector-index/reconcile', 'Vector index')}>Retry pending vector syncs</button>
          <button type="button" className="ghost-btn" disabled={busy} onClick={() => void run('/support/knowledge-base/rebuild', 'Knowledge base')}>Rebuild guideline index</button>
        </div>
        <Message text={message.text} isError={message.isError} />
      </Section>
      <Section title="System events and security log">
        <ul className="event-list">
          {events.data?.events.map((event) => (
            <li key={event.id} className={`event-${event.level}`}><time>{new Date(event.created_at).toLocaleString()}</time> <strong>{event.level}</strong> [{event.source}] {event.message}</li>
          ))}
          {events.data?.events.length === 0 && <li>No events recorded.</li>}
        </ul>
      </Section>
    </div>
  )
}

export function ResearchConsentPanel() {
  const [consent, setConsent] = useState<boolean | null>(null)
  const [message, setMessage] = useState('')
  useEffect(() => {
    apiRequest<{ research_consent?: boolean }>('/auth/me').then((user) => setConsent(Boolean(user.research_consent))).catch(() => setConsent(false))
  }, [])
  const change = async (value: boolean) => {
    try {
      await apiRequest('/auth/me', { method: 'PUT', body: JSON.stringify({ research_consent: value }) })
      setConsent(value)
      setMessage(value ? 'Thank you. Anonymized usage data may be included in research.' : 'You are no longer included in research data.')
    } catch (changeError) {
      setMessage(changeError instanceof Error ? changeError.message : 'Unable to update consent.')
    }
  }
  return (
    <div className="panel">
      <h3>Research participation</h3>
      <p className="text-copy">Optional. If you agree, anonymized information about how EvoTwin answered you (topics, which saved details were used, and your ratings, but never your messages or health details) may be used to evaluate the system.</p>
      <label className="consent-toggle">
        <input type="checkbox" checked={Boolean(consent)} disabled={consent === null} onChange={(event) => void change(event.target.checked)} />
        I agree to anonymized research use
      </label>
      {message && <p className="feedback-message" role="status">{message}</p>}
    </div>
  )
}
