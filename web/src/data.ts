// Site data written by `python -m agent_state_profiler.views.site`: site.json plus files
// under site-data/. When the site is encrypted, every file is gzip + AES-256-GCM (12-byte IV
// prefix) under a key derived from the password with PBKDF2-SHA256 (salt and iteration count
// in site.json); the browser decrypts with WebCrypto. A static host cannot check a password,
// so the files themselves are what is protected.

export const DATA = 'site-data/'

export interface SiteConfig {
  encrypted: boolean
  runs: string
  hidden?: string        // hidden.json: runs off the site (missing before 2026-12-29)
  salt?: string
  iterations?: number
  check?: string
}

export interface Step { step: number; turns: number; reward: boolean }
export interface GpuCheck {
  ok: boolean
  gpus: { i: number; clock: number; max_clock: number; temp: number; tflops: number; ok: boolean }[]
}
// analysis/hardware.py: the capacities behind the percentages
export interface Hardware {
  host?: string | null
  gpus: { index: number; name?: string; mem_total?: number; power_limit_w?: number; max_sm_mhz?: number; max_mem_mhz?: number; numa?: number }[]
  cpu: { node_cores?: number; job_cores?: number; model?: string; numa_nodes?: number }
  memory: { node_total?: number; swap_total?: number; cgroup_limit?: number }
  servers: Record<string, { model?: string | null; served_name?: string | null; max_model_len?: number | null; kv_cache_tokens?: number
    kv_cache_gib?: number; weights_gib?: number; max_concurrency?: number; role?: string }>
  text?: string
}
export const GIB = 2 ** 30
export const gib = (b: number | null | undefined, d = 0) => (b == null ? '' : b >= 1024 * GIB ? `${(b / GIB / 1024).toPrecision(2)} TiB` : `${(b / GIB).toFixed(d)} GiB`)

// analysis/memory_split.py: episode wall time by who was working (seconds), counts, tokens
export interface MemorySplit {
  backend: string | null
  episodes: number
  episode_s: number
  agent_llm_s: number; agent_llm_calls: number; agent_gen_tok: number; agent_prompt_tok: number
  memory_s: number; memory_llm_s: number; memory_llm_calls: number; memory_gen_tok: number; memory_prompt_tok: number
  memory_embed_s: number; memory_embed_calls: number; memory_store_s: number; memory_store_calls: number; memory_other_s: number
  memory_updates: number; memory_update_s: number; memory_retrievals: number; memory_retrieval_s: number
  env_s: number; env_calls: number
  other_s: number
}

export interface Run {
  handle: string
  date: string
  time: string
  workload: string
  model?: string | null            // missing in runs.json written before 2026-12-29
  memory_systems?: string[]        // baseline names, e.g. ['Mem0']
  label: string
  job: string | null
  host: string | null
  status: string
  steps: Step[]
  states: number | null
  actions: number | null
  os_requests: { create: number; update: number; access: number; release: number } | null
  labeler: { segments_asked?: number; segments_failed?: number; label_delay_ms?: { p50: number; p90: number } } | null
  gpu_check: GpuCheck | null
  memory: MemorySplit | null
  hardware: Hardware | null
  views: string[]
  files: Record<string, string>
  hidden?: string                  // why the run is off the site (hidden.json records only)
}

const b64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0))
const unb64 = (u: ArrayBuffer) => btoa(String.fromCharCode(...new Uint8Array(u)))
const KEY_SLOT = 'asp-site-key'

export class SiteData {
  private key: CryptoKey | null = null
  constructor(readonly cfg: SiteConfig) {}

  static async load(): Promise<SiteData> {
    const r = await fetch(DATA + 'site.json')
    if (!r.ok) throw new Error(`site.json: HTTP ${r.status}`)
    return new SiteData(await r.json())
  }

  get locked() { return this.cfg.encrypted && !this.key }

  async unlock(password: string): Promise<boolean> {
    const base = await crypto.subtle.importKey('raw', new TextEncoder().encode(password), 'PBKDF2', false, ['deriveKey'])
    const key = await crypto.subtle.deriveKey(
      { name: 'PBKDF2', hash: 'SHA-256', salt: b64(this.cfg.salt!), iterations: this.cfg.iterations! },
      base, { name: 'AES-GCM', length: 256 }, true, ['decrypt'])
    if (!(await this.tryKey(key))) return false
    try { sessionStorage.setItem(KEY_SLOT, unb64(await crypto.subtle.exportKey('raw', key))) } catch { /* private mode */ }
    return true
  }

  /** The key saved for this browser tab, if it still opens the site. */
  async resume(): Promise<boolean> {
    let saved: string | null = null
    try { saved = sessionStorage.getItem(KEY_SLOT) } catch { /* ignore */ }
    if (!saved) return false
    try {
      const key = await crypto.subtle.importKey('raw', b64(saved), { name: 'AES-GCM' }, false, ['decrypt'])
      return await this.tryKey(key)
    } catch { return false }
  }

  lock() {
    this.key = null
    try { sessionStorage.removeItem(KEY_SLOT) } catch { /* ignore */ }
  }

  private async tryKey(key: CryptoKey): Promise<boolean> {
    this.key = key
    try {
      if ((await this.text(this.cfg.check!)) === 'asp-site-ok') return true
    } catch { /* wrong key */ }
    this.key = null
    return false
  }

  async bytes(path: string): Promise<Uint8Array> {
    const r = await fetch(DATA + path)
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`)
    const buf = await r.arrayBuffer()
    if (!this.cfg.encrypted) return new Uint8Array(buf)
    if (!this.key) throw new Error('locked')
    const plain = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: new Uint8Array(buf, 0, 12) }, this.key, new Uint8Array(buf, 12))
    const stream = new Blob([plain]).stream().pipeThrough(new DecompressionStream('gzip'))
    return new Uint8Array(await new Response(stream).arrayBuffer())
  }

  async text(path: string) { return new TextDecoder().decode(await this.bytes(path)) }
  async runs(): Promise<Run[]> { return JSON.parse(await this.text(this.cfg.runs)) }
  /** Runs off the site (test runs, hidden from the Manage page), as Run records without views. */
  async hiddenRuns(): Promise<Run[]> {
    if (!this.cfg.hidden) return []
    const recs: Partial<Run>[] = JSON.parse(await this.text(this.cfg.hidden))
    return recs.map((r) => ({ steps: [], views: [], files: {}, status: 'hidden', states: null, actions: null,
      os_requests: null, labeler: null, gpu_check: null, memory: null, hardware: null, host: null, job: null,
      label: '', ...r } as Run))
  }
}
