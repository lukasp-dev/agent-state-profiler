import { FormEvent, useState } from 'react'
import { SiteData } from '../data'

export default function Login({ site, onUnlock }: { site: SiteData; onUnlock: () => void }) {
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [wrong, setWrong] = useState(false)

  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    const ok = await site.unlock(password)
    setBusy(false)
    if (ok) onUnlock()
    else setWrong(true)
  }

  return (
    <div className="page">
      <form className="login" onSubmit={submit}>
        <h2>Agent state runs</h2>
        <p>Enter the password to decrypt the run data.</p>
        <input type="password" autoComplete="current-password" placeholder="Password" autoFocus required
          value={password} onChange={(e) => { setPassword(e.target.value); setWrong(false) }} />
        <button type="submit" disabled={busy}>{busy ? 'Checking…' : 'Open'}</button>
        <div className="err">{wrong ? 'Wrong password.' : ''}</div>
      </form>
    </div>
  )
}
