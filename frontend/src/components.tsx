import {
  AlertTriangle, ArrowRight, ArrowUp, BarChart3, Braces, Check,
  CheckCircle2, ChevronDown, ChevronRight, Clock3, ExternalLink,
  FileCode2, Folder, Github, Layers3, LoaderCircle, MessageSquareText, MoreHorizontal,
  PanelLeftClose, PanelLeftOpen, Plus, RefreshCw, Search,
  Trash2, X,
} from 'lucide-react'
import { Children, cloneElement, FormEvent, isValidElement, ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import { api } from './api'
import type { ChatMessage, RagSource, Repository, RepositoryStatus, RepositoryTreeEntry, WorkspaceView } from './types'

const statusLabel: Record<RepositoryStatus, string> = {
  queued: 'Queued', cloning: 'Cloning', scanning: 'Scanning', chunking: 'Chunking',
  embedding: 'Embedding', indexing: 'Indexing', ready: 'Indexed', failed: 'Failed',
}

type OpenSource = (source: RagSource, trigger: HTMLButtonElement) => void

export function StatusBadge({ status }: { status: RepositoryStatus }) {
  return <span className={`status-badge status-${status}`}><span className="status-dot" />{statusLabel[status]}</span>
}

interface SidebarProps {
  repositories: Repository[]
  activeId: string | null
  collapsed: boolean
  onToggle: () => void
  onNew: () => void
  onSelect: (repository: Repository) => void
}

export function Sidebar({ repositories, activeId, collapsed, onToggle, onNew, onSelect }: SidebarProps) {
  const opener = useRef<HTMLButtonElement>(null)
  const closer = useRef<HTMLButtonElement>(null)
  const moveFocus = useRef(false)
  useEffect(() => {
    if (!moveFocus.current) return
    moveFocus.current = false
    if (collapsed) opener.current?.focus()
    else closer.current?.focus()
  }, [collapsed])
  const toggle = () => { moveFocus.current = true; onToggle() }
  return <>
    {collapsed && <button ref={opener} className="sidebar-open icon-button" onClick={toggle} aria-label="Open repositories" aria-controls="repositories-sidebar" aria-expanded={false} title="Open repositories"><PanelLeftOpen size={19} /></button>}
    <aside id="repositories-sidebar" className={`sidebar ${collapsed ? 'is-collapsed' : ''}`} onKeyDown={(event) => { if (event.key === 'Escape') toggle() }}>
      <div className="brand-row">
        <div className="brand-mark"><Braces size={16} /></div>
        <div className="brand-name">Codebase <span>Intelligence</span></div>
        <button ref={closer} className="icon-button sidebar-toggle" onClick={toggle} aria-label="Hide repositories" aria-controls="repositories-sidebar" aria-expanded={true}><PanelLeftClose size={18} /></button>
      </div>
      <button className="primary-button new-repository" onClick={onNew}><Plus size={15} />Analyze repository</button>
      <div className="sidebar-section-label">Repositories <span>{repositories.length}</span></div>
      <nav className="repository-list" aria-label="Repositories">
        {repositories.length === 0 ? <p className="sidebar-empty">No repositories yet</p> :
          repositories.map((repo) => <button key={repo.repository_id} className={`repository-item ${activeId === repo.repository_id ? 'active' : ''}`} aria-current={activeId === repo.repository_id ? 'page' : undefined} title={`${repo.repository_owner}/${repo.repository_name} · ${statusLabel[repo.status]}`} onClick={() => onSelect(repo)}>
            <span className="repo-icon"><Github size={15} /></span>
            <span className="repo-copy"><strong>{repo.repository_name}</strong><small>{repo.repository_owner}</small></span>
            <StatusBadge status={repo.status} />
          </button>)}
      </nav>
    </aside>
  </>
}

export function TopBar({ repository, view, busy, onView, onDelete, onReindex }: {
  repository: Repository
  view: WorkspaceView
  busy: boolean
  onView: (view: 'chat' | 'overview') => void
  onDelete: () => void
  onReindex: () => void
}) {
  const ready = repository.status === 'ready'
  const hasActions = ready || repository.status === 'failed'
  const menuRef = useRef<HTMLDetailsElement>(null)
  useEffect(() => {
    const closeOutside = (event: PointerEvent) => {
      const menu = menuRef.current
      if (menu?.open && event.target instanceof Node && !menu.contains(event.target)) menu.open = false
    }
    document.addEventListener('pointerdown', closeOutside)
    return () => document.removeEventListener('pointerdown', closeOutside)
  }, [])
  const choose = (action: () => void) => {
    if (menuRef.current) menuRef.current.open = false
    menuRef.current?.querySelector('summary')?.focus()
    action()
  }
  return <header className="topbar">
    <div className="repository-identity">
      <Github size={17} />
      <div><span>{repository.repository_owner}</span><strong title={repository.repository_name}>{repository.repository_name}</strong></div>
      <StatusBadge status={repository.status} />
    </div>
    {ready && <nav className="workspace-tabs" aria-label="Repository workspace">
      <button className={view === 'chat' ? 'active' : ''} aria-current={view === 'chat' ? 'page' : undefined} onClick={() => onView('chat')}><MessageSquareText size={16} />Chat</button>
      <button className={view === 'overview' ? 'active' : ''} aria-current={view === 'overview' ? 'page' : undefined} onClick={() => onView('overview')}><Folder size={16} />Overview</button>
    </nav>}
    <div className="topbar-actions">
      <a className="icon-button github-link" href={repository.repository_url} target="_blank" rel="noreferrer" aria-label="Open repository on GitHub" title="Open on GitHub"><ExternalLink size={17} /></a>
      {hasActions && <details className="repository-menu" ref={menuRef} onKeyDown={(event) => {
        if (event.key === 'Escape' && menuRef.current?.open) {
          event.stopPropagation()
          menuRef.current.open = false
          menuRef.current.querySelector('summary')?.focus()
        }
      }}>
        <summary className="icon-button" aria-label="Repository actions" title="Repository actions"><MoreHorizontal size={21} /></summary>
        <div className="repository-menu-items">
          {ready && <button disabled={busy} onClick={() => choose(onReindex)}><RefreshCw size={16} />Re-index repository</button>}
          <button className="remove-action" disabled={busy} onClick={() => choose(onDelete)}><Trash2 size={16} />Delete repository</button>
        </div>
      </details>}
    </div>
  </header>
}

export function NewRepository({ onCreate, busy, error }: { onCreate: (url: string) => void; busy: boolean; error: string | null }) {
  const [url, setUrl] = useState('')
  const [localError, setLocalError] = useState<string | null>(null)
  const submit = (event: FormEvent) => {
    event.preventDefault()
    const value = url.trim()
    if (!/^https:\/\/(www\.)?github\.com\/[a-z0-9_.-]+\/[a-z0-9_.-]+\/?$/i.test(value)) {
      setLocalError('Enter a repository URL like https://github.com/owner/repository')
      return
    }
    setLocalError(null)
    onCreate(value.replace(/\/$/, ''))
  }
  return <main className="empty-workspace">
    <div className="intake">
      <section className="intake-copy">
        <h1>Explore a<br className="intake-break" /> <em>codebase.</em></h1>
        <p>Connect a public GitHub repository to ask questions and jump from an answer to the source lines behind it.</p>
        <form className="intake-form" onSubmit={submit} noValidate>
          <label htmlFor="repository-url">GitHub repository URL</label>
          <div className={`repository-form ${localError || error ? 'has-error' : ''}`}>
            <Github size={19} aria-hidden="true" />
            <input id="repository-url" type="url" value={url} onChange={(event) => { setUrl(event.target.value); setLocalError(null) }} placeholder="https://github.com/owner/repository" disabled={busy} aria-invalid={Boolean(localError || error)} aria-describedby={localError || error ? 'repository-url-error' : undefined} autoComplete="off" />
          </div>
          {(localError || error) && <div className="form-error" id="repository-url-error" role="alert"><AlertTriangle size={16} />{localError || error}</div>}
          <button className="primary-button intake-submit" disabled={busy || !url.trim()}>{busy ? <LoaderCircle className="spin" size={17} /> : null}{busy ? 'Starting analysis…' : 'Analyze repository'}{!busy && <ArrowRight size={17} />}</button>
        </form>
      </section>
      <figure className="citation-preview">
        <figcaption><FileCode2 size={16} /> Example source citation</figcaption>
        <div className="preview-question">Where is authentication configured?</div>
        <p>The login route registers its authentication middleware in <code>auth/routes.ts</code>.</p>
        <div className="preview-file"><FileCode2 size={16} /><span>auth/routes.ts</span><span className="preview-range">L11–12</span></div>
        <div className="preview-code" aria-label="Example code excerpt">
          <div><span>10</span><code>const router = Router()</code></div>
          <div className="highlight"><span>11</span><code>router.post('/login',</code></div>
          <div className="highlight"><span>12</span><code>  authenticate, login)</code></div>
          <div><span>13</span><code>export default router</code></div>
        </div>
      </figure>
    </div>
  </main>
}

const pipeline: Array<{ status: Exclude<RepositoryStatus, 'queued' | 'ready' | 'failed'>; title: string; description: string }> = [
  { status: 'cloning', title: 'Clone repository', description: 'Fetch the latest repository snapshot' },
  { status: 'scanning', title: 'Scan supported files', description: 'Discover readable source and configuration files' },
  { status: 'chunking', title: 'Analyze source structure', description: 'Parse symbols and create code-aware chunks' },
  { status: 'embedding', title: 'Generate embeddings', description: 'Create semantic representations of each source chunk' },
  { status: 'indexing', title: 'Index repository', description: 'Store searchable context in an isolated namespace' },
]

const statusOrder: RepositoryStatus[] = ['queued', 'cloning', 'scanning', 'chunking', 'embedding', 'indexing', 'ready']

export function ProcessingView({ repository, error, onRetry, onRefresh, onChat, onOverview }: { repository: Repository; error: string | null; onRetry: () => void; onRefresh: () => void; onChat: () => void; onOverview: () => void }) {
  const failed = repository.status === 'failed'
  const ready = repository.status === 'ready'
  const currentIndex = statusOrder.indexOf(repository.status)
  const failedStepIndex = [12, 28, 48, 68, 91].findIndex((threshold) => repository.progress_percent <= threshold)
  if (ready) return <ReadyView repository={repository} onChat={onChat} onOverview={onOverview} />
  return <main className="processing-workspace page-scroll">
    <div className="page-container processing-container">
      <div className="page-heading">
        <div><h1>{failed ? 'Analysis stopped' : 'Preparing your repository'}</h1><p>{failed ? 'Retry the analysis to finish indexing.' : 'Follow the progress below. You can switch repositories while this runs.'}</p></div>
        {!failed && <div className="progress-summary" role="progressbar" aria-label="Repository analysis" aria-valuenow={repository.progress_percent}><span>{repository.progress_percent}%</span><small>{repository.status === 'queued' ? 'Queued' : `Step ${currentIndex} of ${pipeline.length}`}</small></div>}
      </div>
      {error && <div className="processing-alert" role="alert"><AlertTriangle size={16} /><div><strong>Backend connection interrupted</strong><span>{error}</span></div><button className="secondary-button compact" onClick={onRefresh}><RefreshCw size={14} />Check status</button></div>}
      <div className="processing-grid">
        <section className="pipeline-panel">
          <div className="pipeline-topline"><span>Indexing steps</span></div>
          <div className="pipeline-list">
            {pipeline.map((step, index) => {
              const stepIndex = statusOrder.indexOf(step.status)
              const isFailed = failed && index === (failedStepIndex < 0 ? pipeline.length - 1 : failedStepIndex)
              const complete = failed ? index < (failedStepIndex < 0 ? pipeline.length - 1 : failedStepIndex) : currentIndex > stepIndex
              const active = !failed && repository.status === step.status
              return <div className={`pipeline-step ${complete ? 'complete' : ''} ${active ? 'active' : ''} ${isFailed ? 'failed' : ''}`} aria-current={active ? 'step' : undefined} key={step.status}>
                <div className="step-rail"><span>{complete ? <Check size={13} /> : isFailed ? <X size={13} /> : active ? <LoaderCircle className="spin" size={13} /> : <span />}</span></div>
                <div className="step-copy"><strong>{step.title}</strong><p>{isFailed ? repository.error || repository.status_message : active ? repository.status_message : step.description}</p>
                  {active && <div className="inline-progress"><i style={{ width: `${repository.progress_percent}%` }} /></div>}
                  {isFailed && <button className="secondary-button compact" onClick={onRetry}><RefreshCw size={14} />Retry analysis</button>}
                </div>
                <small>{complete ? 'Complete' : active ? 'In progress' : isFailed ? 'Failed' : 'Waiting'}</small>
              </div>
            })}
          </div>
        </section>
        <RepositoryStats repository={repository} />
      </div>
    </div>
  </main>
}

function ReadyView({ repository, onChat, onOverview }: { repository: Repository; onChat: () => void; onOverview: () => void }) {
  return <main className="processing-workspace page-scroll"><div className="page-container ready-container">
    <div className="ready-heading"><div className="ready-icon"><CheckCircle2 size={26} /></div><div><h1>Your repository is ready</h1><p>Ask your first question or browse the indexed files.</p></div></div>
    <div className="ready-actions"><button className="primary-button" onClick={onChat}>Open chat<ArrowRight size={16} /></button><button className="secondary-button" onClick={onOverview}>Browse files</button></div>
    <RepositoryStats repository={repository} />
  </div></main>
}

export function RepositoryStats({ repository, showCounts = true }: { repository: Repository; showCounts?: boolean }) {
  const summary = repository.scan_summary
  const languages = Object.entries(summary?.languages ?? {}).sort((a, b) => b[1] - a[1])
  const max = Math.max(...languages.map(([, count]) => count), 1)
  return <aside className="stats-panel">
    {showCounts && <><div className="panel-label"><BarChart3 size={16} />Repository stats</div>
    <div className="stat-grid">
      <div><strong>{formatNumber(summary?.total_files)}</strong><span>Total files</span></div>
      <div><strong>{formatNumber(summary?.supported_files)}</strong><span>Supported files</span></div>
      <div><strong>{formatNumber(repository.chunk_count)}</strong><span>Source chunks</span></div>
      <div><strong>{languages.length || '—'}</strong><span>File types</span></div>
    </div></>}
    <div className="language-list">
      <div className="panel-label">Language breakdown</div>
      {languages.length ? languages.map(([language, count]) => <div className="language-row" key={language}><div><span>{language}</span><strong>{count}</strong></div><i><b style={{ width: `${(count / max) * 100}%` }} /></i></div>) : <p className="muted-empty">Available after the file scan completes.</p>}
    </div>
  </aside>
}

export function ChatWorkspace({ messages, loading, streaming, streamStatus, error, onAsk, onSource }: {
  messages: ChatMessage[]
  loading: boolean
  streaming: boolean
  streamStatus: string
  error: string | null
  onAsk: (question: string) => Promise<boolean>
  onSource: OpenSource
}) {
  const [question, setQuestion] = useState('')
  const chatScroll = useRef<HTMLDivElement>(null)
  const followLatest = useRef(true)
  useEffect(() => {
    const element = chatScroll.current
    if (element && followLatest.current) element.scrollTop = element.scrollHeight
  }, [messages, streamStatus, streaming])
  const suggestions = ['What does this project do?', 'Where does the application start?', 'How is the project organized?']
  const send = async (value: string) => {
    const text = value.trim()
    if (!text || streaming || loading) return
    followLatest.current = true
    setQuestion('')
    if (!await onAsk(text)) setQuestion((current) => current || text)
  }
  return <main className="chat-workspace">
    <div className="chat-scroll" ref={chatScroll} onScroll={({ currentTarget }) => {
      followLatest.current = currentTarget.scrollHeight - currentTarget.scrollTop - currentTarget.clientHeight < 96
    }}>
      {loading ? <div className="chat-loading" role="status"><LoaderCircle className="spin" size={18} /> Loading conversation…</div> : messages.length === 0 ? <section className="chat-empty">
        <div className="chat-mark"><Braces size={25} /></div>
        <h1>Ask the codebase.</h1><p>Open a citation to see the file and lines behind an answer.</p>
        <div className="chat-suggestions">{suggestions.map((item) => <button key={item} onClick={() => void send(item)} disabled={streaming}>{item}<ArrowRight size={16} /></button>)}</div>
      </section> : <div className="message-list">
        {messages.map((message) => <Message key={message.message_id} message={message} onSource={onSource} />)}
        {streaming && <div className="stream-status" role="status"><LoaderCircle className="spin" size={14} />{streamStatus}</div>}
      </div>}
    </div>
    <div className="composer-wrap">
      {error && <div className="composer-error" role="alert"><AlertTriangle size={14} />{error}</div>}
      <form className="composer" onSubmit={(event) => { event.preventDefault(); void send(question) }}>
        <label className="sr-only" htmlFor="question">Ask about this repository</label>
        <textarea id="question" rows={2} value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); event.currentTarget.form?.requestSubmit() } }} placeholder="Ask about this repository…" readOnly={loading} />
        <button className="send-button" aria-label="Send question" title="Send question" disabled={!question.trim() || streaming || loading}>{streaming ? <LoaderCircle className="spin" size={18} /> : <ArrowUp size={20} />}</button>
      </form>
      <p className="composer-hint"><kbd>Enter</kbd> to send <span>·</span> <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line</p>
    </div>
  </main>
}

function Message({ message, onSource }: { message: ChatMessage; onSource: OpenSource }) {
  if (message.role === 'user') return <article className="message user-message" aria-label="Your question"><div className="message-body markdown-content"><MarkdownMessage content={message.content} sources={[]} onSource={onSource} /></div></article>
  return <article className="message assistant-message" aria-label="Repository answer"><div className="message-avatar" aria-hidden="true"><Braces size={16} /></div><div className="message-body"><div className="answer-text markdown-content">{message.content ? <MarkdownMessage content={message.content} sources={message.sources} onSource={onSource} /> : <span className="typing-caret" />}</div>
    {message.sources.length > 0 && <div className="source-citations"><div className="source-citations-label">Sources <span>{message.sources.length}</span></div>{message.sources.map((source) => <SourceCitation source={source} onSource={onSource} key={`${message.message_id}-${source.citation_id}-${source.vector_id}`} />)}</div>}
  </div></article>
}

function MarkdownMessage({ content, sources, onSource }: { content: string; sources: RagSource[]; onSource: OpenSource }) {
  // Preserve citation buttons when the drawer opens and the surrounding chat re-renders.
  const components = useMemo<Components>(() => {
    const withCitations = (children: ReactNode) => renderInlineCitations(children, sources, onSource)
    return {
      p: ({ children }) => <p>{withCitations(children)}</p>,
      li: ({ children }) => <li>{withCitations(children)}</li>,
      h1: ({ children }) => <h1>{withCitations(children)}</h1>,
      h2: ({ children }) => <h2>{withCitations(children)}</h2>,
      h3: ({ children }) => <h3>{withCitations(children)}</h3>,
      h4: ({ children }) => <h4>{withCitations(children)}</h4>,
      h5: ({ children }) => <h5>{withCitations(children)}</h5>,
      h6: ({ children }) => <h6>{withCitations(children)}</h6>,
    }
  }, [onSource, sources])
  return <ReactMarkdown skipHtml components={components}>{content}</ReactMarkdown>
}

function renderInlineCitations(children: ReactNode, sources: RagSource[], onSource: OpenSource): ReactNode {
  return Children.map(children, (child) => {
    if (typeof child === 'string') return citationText(child, sources, onSource)
    if (!isValidElement<{ children?: ReactNode }>(child) || child.type === 'code' || child.type === 'a') return child
    return cloneElement(child, undefined, renderInlineCitations(child.props.children, sources, onSource))
  })
}

function citationText(text: string, sources: RagSource[], onSource: OpenSource): ReactNode {
  const citationPattern = /\[(S\d+(?:\s*,\s*S\d+)*)\]/g
  const parts: ReactNode[] = []
  let cursor = 0
  for (const match of text.matchAll(citationPattern)) {
    const index = match.index ?? 0
    if (index > cursor) parts.push(text.slice(cursor, index))
    const citationIds = match[1].split(',').map((value) => value.trim())
    const matchedSources = citationIds.map((id) => sources.find((source) => source.citation_id === id)).filter((source): source is RagSource => Boolean(source))
    if (matchedSources.length !== citationIds.length) {
      parts.push(match[0])
    } else {
      parts.push(<span className="inline-citation-group" key={`${index}-${match[0]}`}>{matchedSources.map((source) => <button type="button" className="inline-citation" onClick={(event) => onSource(source, event.currentTarget)} aria-label={`Open source ${source.citation_id}: ${source.file_path}`} title={source.file_path} key={`${source.citation_id}-${source.vector_id}`}>{source.citation_id}</button>)}</span>)
    }
    cursor = index + match[0].length
  }
  if (!parts.length) return text
  if (cursor < text.length) parts.push(text.slice(cursor))
  return parts
}

function SourceCitation({ source, onSource }: { source: RagSource; onSource: OpenSource }) {
  return <button className="source-citation" onClick={(event) => onSource(source, event.currentTarget)}><FileCode2 size={14} /><span><strong>{fileName(source.file_path)}</strong><small>{source.symbol_name || source.chunk_type} · {formatRanges(source.source_ranges)}</small></span><ChevronRight size={14} /></button>
}

export function SourcePanel({ source, modal, onClose }: { source: RagSource; modal: boolean; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const closeButton = useRef<HTMLButtonElement>(null)
  useLayoutEffect(() => {
    const element = dialog.current
    element?.showModal()
    closeButton.current?.focus()
    return () => element?.close()
  }, [])
  const lines = source.content ? source.content.replace(/\r\n/g, '\n').replace(/\n$/, '').split('\n') : []
  const exactLineNumbers = source.source_ranges.flatMap((range) => Array.from({ length: range.end_line - range.start_line + 1 }, (_, index) => range.start_line + index))
  const canMapExactLines = exactLineNumbers.length === lines.length
  const firstLine = source.source_ranges[0]?.start_line ?? source.symbol_start_line ?? 1
  const lineNumberAt = (index: number) => canMapExactLines ? (source.source_ranges.length === 1 ? firstLine + index : exactLineNumbers[index]) : null
  const excerpt = <>
    <header className="source-header"><div><div className="source-title"><FileCode2 size={19} /><strong>{fileName(source.file_path)}</strong></div><p title={source.file_path}>{source.file_path}</p></div><button ref={closeButton} className="icon-button" onClick={onClose} aria-label="Close source panel"><X size={19} /></button></header>
    <div className="source-meta"><span>{source.language}</span>{source.symbol_name && <span>{source.symbol_name}</span>}</div>
    <div className="range-banner"><Layers3 size={16} /><span>Source lines</span><strong>{formatRanges(source.source_ranges)}</strong></div>
    <div className="code-viewer" tabIndex={0} aria-label="Scroll source code">
      {lines.length ? <pre>{lines.map((line, index) => { const lineNumber = lineNumberAt(index); return <div className={`code-line ${lineNumber !== null ? 'selected' : ''}`} key={index}><span>{lineNumber ?? '·'}</span><code>{line || ' '}</code></div> })}</pre> : <div className="source-unavailable"><FileCode2 size={24} /><strong>Source unavailable</strong><p>The citation metadata is available, but this source did not include displayable code.</p></div>}
    </div>
    <footer className="source-footer"><span>Citation {source.citation_id}</span>{!canMapExactLines && <span>Combined excerpt</span>}</footer>
  </>
  return modal
    ? <dialog ref={dialog} className="source-panel source-dialog" aria-label="Source excerpt" onCancel={(event) => { event.preventDefault(); onClose() }}>{excerpt}</dialog>
    : <aside className="source-panel" aria-label="Source excerpt" onKeyDown={(event) => { if (event.key === 'Escape') onClose() }}>{excerpt}</aside>
}

export function Overview({ repository }: { repository: Repository }) {
  const summary = repository.scan_summary
  return <main className="overview-workspace page-scroll"><div className="page-container overview-container">
    <div className="overview-heading"><h1>Repository overview</h1><p><Clock3 size={15} /> Indexed {relativeTime(repository.updated_at).toLowerCase()}</p></div>
    <div className="overview-stat-row">
      <Metric label="Total files" value={formatNumber(summary?.total_files)} />
      <Metric label="Supported files" value={formatNumber(summary?.supported_files)} />
      <Metric label="Ignored files" value={formatNumber(summary?.ignored_files)} />
      <Metric label="Source chunks" value={formatNumber(repository.chunk_count)} />
    </div>
    <div className="overview-grid">
      <section className="structure-panel">
        <div className="section-heading"><h2><Folder size={17} />Files and folders</h2></div>
        <RepositoryTreePanel repositoryId={repository.repository_id} />
      </section>
      <RepositoryStats repository={repository} showCounts={false} />
    </div>
  </div></main>
}

interface DisplayTreeNode extends RepositoryTreeEntry {
  children: DisplayTreeNode[]
}

function RepositoryTreePanel({ repositoryId }: { repositoryId: string }) {
  const [entries, setEntries] = useState<RepositoryTreeEntry[]>([])
  const [expanded, setExpanded] = useState<Set<string>>(new Set())
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [truncated, setTruncated] = useState(false)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let ignore = false
    setLoading(true); setError(null); setQuery('')
    api.repositoryTree(repositoryId).then((tree) => {
      if (ignore) return
      setEntries(tree.entries)
      setTruncated(tree.truncated)
      setExpanded(new Set(tree.entries.filter((entry) => entry.entry_type === 'directory' && !entry.path.includes('/')).map((entry) => entry.path)))
    }).catch((reason: unknown) => { if (!ignore) setError(reason instanceof Error ? reason.message : 'The repository tree could not be loaded.') }).finally(() => { if (!ignore) setLoading(false) })
    return () => { ignore = true }
  }, [repositoryId, attempt])

  const tree = useMemo(() => filterTree(buildDisplayTree(entries), query), [entries, query])
  const toggle = (path: string) => setExpanded((current) => { const next = new Set(current); if (next.has(path)) next.delete(path); else next.add(path); return next })

  return <div className="repository-tree-panel">
    <label className="tree-filter"><Search size={15} /><span className="sr-only">Filter repository files</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Filter files and folders" /></label>
    <div className="repository-tree" aria-label="Repository files">
      {loading ? <div className="tree-state" role="status"><LoaderCircle className="spin" size={18} /><span>Loading files and folders…</span></div> : error ? <div className="tree-state error"><AlertTriangle size={18} /><strong>Couldn’t load files</strong><span>{error}</span><button className="secondary-button compact" onClick={() => setAttempt((value) => value + 1)}>Try again</button></div> : tree.length ? <TreeNodes nodes={tree} expanded={expanded} searching={Boolean(query.trim())} onToggle={toggle} /> : <div className="tree-state"><Folder size={21} /><span>{query ? 'No files match this filter.' : 'No repository entries to show.'}</span></div>}
    </div>
    {truncated && <div className="tree-limit-note"><AlertTriangle size={13} />Showing the first 5,000 safe entries.</div>}
  </div>
}

function TreeNodes({ nodes, expanded, searching, onToggle, depth = 0 }: { nodes: DisplayTreeNode[]; expanded: Set<string>; searching: boolean; onToggle: (path: string) => void; depth?: number }) {
  return <ul>{nodes.map((node) => {
    const open = searching || expanded.has(node.path)
    const paddingLeft = `${11 + Math.min(depth, 7) * 15}px`
    return <li key={node.path}>
      {node.entry_type === 'directory' && !searching ? <button className="tree-row directory" style={{ paddingLeft }} aria-expanded={open} onClick={() => onToggle(node.path)}><span className="tree-chevron">{open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}</span><Folder size={16} /><span>{node.name}</span></button> : <div className={`tree-row file ${node.indexed ? 'indexed' : ''}`} style={{ paddingLeft: `calc(${paddingLeft} + 20px)` }}>{node.entry_type === 'directory' ? <Folder size={16} /> : <FileCode2 size={16} />}<span>{node.name}</span>{node.language && <small>{node.language}</small>}</div>}
      {node.entry_type === 'directory' && open && node.children.length > 0 && <TreeNodes nodes={node.children} expanded={expanded} searching={searching} onToggle={onToggle} depth={depth + 1} />}
    </li>
  })}</ul>
}

function buildDisplayTree(entries: RepositoryTreeEntry[]): DisplayTreeNode[] {
  const nodes = new Map<string, DisplayTreeNode>()
  for (const entry of entries) nodes.set(entry.path, { ...entry, children: [] })
  const roots: DisplayTreeNode[] = []
  for (const node of nodes.values()) {
    const separator = node.path.lastIndexOf('/')
    const parent = separator < 0 ? null : nodes.get(node.path.slice(0, separator))
    if (parent) parent.children.push(node); else roots.push(node)
  }
  const sortNodes = (items: DisplayTreeNode[]) => { items.sort((left, right) => left.entry_type === right.entry_type ? left.name.localeCompare(right.name) : left.entry_type === 'directory' ? -1 : 1); items.forEach((item) => sortNodes(item.children)) }
  sortNodes(roots)
  return roots
}

function filterTree(nodes: DisplayTreeNode[], query: string): DisplayTreeNode[] {
  const normalized = query.trim().toLowerCase()
  if (!normalized) return nodes
  return nodes.flatMap((node) => {
    const children = filterTree(node.children, normalized)
    if (node.path.toLowerCase().includes(normalized) || children.length) return [{ ...node, children: node.path.toLowerCase().includes(normalized) ? node.children : children }]
    return []
  })
}

function Metric({ label, value }: { label: string; value: string | number }) { return <div className="metric"><span>{label}</span><strong>{value}</strong></div> }

export function ConfirmDialog({ title, body, confirmLabel, danger, busy, onConfirm, onClose }: { title: string; body: ReactNode; confirmLabel: string; danger?: boolean; busy?: boolean; onConfirm: () => void; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useLayoutEffect(() => {
    const element = dialog.current
    element?.showModal()
    return () => element?.close()
  }, [])
  return <dialog ref={dialog} className="dialog" aria-labelledby="dialog-title" aria-describedby="dialog-description" onCancel={(event) => { event.preventDefault(); if (!busy) onClose() }}>
    <div className={`dialog-icon ${danger ? 'danger' : ''}`}>{danger ? <Trash2 size={21} /> : <RefreshCw size={21} />}</div>
    <h2 id="dialog-title">{title}</h2>
    <div id="dialog-description" className="dialog-body">{body}</div>
    <div className="dialog-actions"><button className="secondary-button" onClick={onClose} disabled={busy} autoFocus>Cancel</button><button className={danger ? 'danger-button' : 'primary-button'} onClick={onConfirm} disabled={busy}>{busy && <LoaderCircle className="spin" size={15} />}{confirmLabel}</button></div>
  </dialog>
}

export function LoadingScreen() { return <main className="loading-workspace"><LoaderCircle className="spin" size={20} /><span>Loading repositories…</span></main> }

export function ErrorScreen({ message, onRetry }: { message: string; onRetry: () => void }) { return <main className="loading-workspace error-state"><AlertTriangle size={24} /><strong>Couldn’t load the workspace</strong><span>{message}</span><button className="secondary-button" onClick={onRetry}><RefreshCw size={14} />Try again</button></main> }

function formatNumber(value: number | null | undefined): string { return typeof value === 'number' ? new Intl.NumberFormat().format(value) : '—' }
function relativeTime(value: string): string { const date = new Date(value); if (Number.isNaN(date.getTime())) return 'Recently'; const minutes = Math.max(0, Math.round((Date.now() - date.getTime()) / 60000)); if (minutes < 1) return 'Just now'; if (minutes < 60) return `${minutes}m ago`; const hours = Math.round(minutes / 60); if (hours < 24) return `${hours}h ago`; return `${Math.round(hours / 24)}d ago` }
function fileName(path: string): string { return path.split('/').pop() || path }
function formatRanges(ranges: Array<{ start_line: number; end_line: number }>): string { return ranges.length ? ranges.map((range) => range.start_line === range.end_line ? `L${range.start_line}` : `L${range.start_line}–${range.end_line}`).join(', ') : 'Range unavailable' }
