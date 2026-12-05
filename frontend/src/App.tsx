import { useCallback, useEffect, useReducer, useRef, useState } from 'react'
import { api, ApiError, streamQuestion } from './api'
import {
  ChatWorkspace, ConfirmDialog, ErrorScreen, LoadingScreen, NewRepository, Overview,
  ProcessingView, Sidebar, SourcePanel, TopBar,
} from './components'
import { getRepositoryScreen, initialRepositoryWorkspace, repositoryWorkspaceReducer } from './repositoryWorkspace'
import type { ChatMessage, RagSource, Repository } from './types'

type Dialog = 'delete' | 'reindex' | null
const compactWorkspace = '(max-width: 1050px)'

const streamStatusText: Record<string, string> = {
  preparing_context: 'Preparing conversation context…',
  searching: 'Searching the repository…',
  drafting: 'Preparing an answer…',
  refining: 'Looking for missing evidence…',
  verifying: 'Checking the answer against its sources…',
  displaying: 'Displaying the verified response…',
}

export function App() {
  const [repositoryWorkspace, updateRepositoryWorkspace] = useReducer(repositoryWorkspaceReducer, initialRepositoryWorkspace)
  const [messagesByRepository, setMessagesByRepository] = useState<Record<string, ChatMessage[]>>({})
  const [chatLoadingId, setChatLoadingId] = useState<string | null>(null)
  const [selectedSource, setSelectedSource] = useState<RagSource | null>(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [creating, setCreating] = useState(false)
  const [streamingId, setStreamingId] = useState<string | null>(null)
  const streamingRef = useRef<string | null>(null)
  const [streamStatus, setStreamStatus] = useState(streamStatusText.searching)
  const [compact, setCompact] = useState(() => window.matchMedia(compactWorkspace).matches)
  const [collapsed, setCollapsed] = useState(compact)
  const [dialog, setDialog] = useState<Dialog>(null)
  const [dialogBusy, setDialogBusy] = useState(false)
  const activeIdRef = useRef<string | null>(null)
  const loadRequest = useRef(0)
  const workspace = useRef<HTMLDivElement>(null)
  const sourceTrigger = useRef<HTMLElement | null>(null)
  const { repositories } = repositoryWorkspace
  const { repository: active, view } = getRepositoryScreen(repositoryWorkspace)
  const activeId = active?.repository_id ?? null
  const activeRepositoryId = active?.repository_id
  const activeChatId = active?.chat_id
  const activeStatus = active?.status
  const messages = activeId ? messagesByRepository[activeId] ?? [] : []

  const updateMessages = useCallback((id: string, update: (current: ChatMessage[]) => ChatMessage[]) => {
    setMessagesByRepository((current) => ({ ...current, [id]: update(current[id] ?? []) }))
  }, [])

  useEffect(() => { activeIdRef.current = activeId }, [activeId])

  useEffect(() => {
    const query = window.matchMedia(compactWorkspace)
    const handleChange = (event: MediaQueryListEvent) => {
      setCompact(event.matches)
      setCollapsed(event.matches)
    }
    query.addEventListener('change', handleChange)
    return () => query.removeEventListener('change', handleChange)
  }, [])

  useEffect(() => {
    if (workspace.current) workspace.current.inert = compact && !collapsed
  }, [compact, collapsed])

  const loadRepositories = useCallback(async () => {
    const request = ++loadRequest.current
    setLoading(true); setLoadError(null)
    try {
      const data = await api.listRepositories()
      if (request === loadRequest.current) updateRepositoryWorkspace({ type: 'loaded', repositories: data })
    } catch (error) {
      if (request === loadRequest.current) setLoadError(messageFor(error))
    } finally {
      if (request === loadRequest.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadRepositories()
    return () => { loadRequest.current += 1 }
  }, [loadRepositories])

  useEffect(() => {
    if (!activeRepositoryId || activeStatus === 'ready' || activeStatus === 'failed') return
    let ignore = false
    const timer = window.setInterval(async () => {
      try {
        const updated = await api.repository(activeRepositoryId)
        if (!ignore) updateRepositoryWorkspace({ type: 'updated', repository: updated })
      } catch (error) { if (!ignore) setActionError(messageFor(error)) }
    }, 1600)
    return () => { ignore = true; window.clearInterval(timer) }
  }, [activeRepositoryId, activeStatus])

  useEffect(() => {
    if (!activeRepositoryId || !activeChatId || activeStatus !== 'ready' || streamingRef.current === activeRepositoryId) return
    let ignore = false
    setChatLoadingId(activeRepositoryId)
    api.chat(activeChatId)
      .then((chat) => { if (!ignore) updateMessages(activeRepositoryId, () => chat.messages) })
      .catch((error) => { if (!ignore) setActionError(messageFor(error)) })
      .finally(() => { if (!ignore) setChatLoadingId(null) })
    return () => { ignore = true }
  }, [activeChatId, activeRepositoryId, activeStatus, updateMessages])

  const closeMobileSidebar = () => {
    if (compact) setCollapsed(true)
  }

  const openSource = useCallback((source: RagSource, trigger: HTMLButtonElement) => {
    sourceTrigger.current = trigger
    setSelectedSource(source)
  }, [])

  const closeSource = () => {
    const trigger = sourceTrigger.current
    setSelectedSource(null)
    window.requestAnimationFrame(() => { if (trigger?.isConnected) trigger.focus() })
  }

  const selectRepository = (repository: Repository) => {
    closeMobileSidebar()
    updateRepositoryWorkspace({ type: 'selected', repositoryId: repository.repository_id })
    setSelectedSource(null); setActionError(null)
  }

  const createRepository = async (url: string) => {
    setCreating(true); setActionError(null)
    try {
      const created = await api.createRepository(url)
      const record = await api.repository(created.repository_id)
      updateRepositoryWorkspace({ type: 'added', repository: record })
    } catch (error) {
      if (error instanceof ApiError && error.status === 409 && error.detail && typeof error.detail === 'object' && 'detail' in error.detail) {
        const detail = error.detail.detail
        if (detail && typeof detail === 'object' && 'repository_id' in detail) {
          const id = String(detail.repository_id); const existing = repositories.find((item) => item.repository_id === id)
          if (existing) { selectRepository(existing); return }
        }
      }
      setActionError(messageFor(error))
    } finally { setCreating(false) }
  }

  const ask = async (question: string) => {
    if (!active || streamingRef.current || chatLoadingId === active.repository_id) return false
    const id = active.repository_id
    streamingRef.current = id
    setStreamingId(id); setActionError(null); setStreamStatus(streamStatusText.searching)
    const stamp = Date.now().toString()
    const user: ChatMessage = { message_id: `local-user-${stamp}`, role: 'user', content: question, sources: [], created_at: new Date().toISOString() }
    const assistantId = `local-assistant-${stamp}`
    const assistant: ChatMessage = { message_id: assistantId, role: 'assistant', content: '', sources: [], created_at: new Date().toISOString() }
    updateMessages(id, (current) => [...current, user, assistant])
    const updateAnswer = (update: (message: ChatMessage) => ChatMessage) => {
      updateMessages(id, (current) => current.map((item) => item.message_id === assistantId ? update(item) : item))
    }
    try {
      await streamQuestion(id, question, {
        onStatus: (phase) => setStreamStatus(streamStatusText[phase] ?? streamStatusText.searching),
        onSources: (sources) => updateAnswer((item) => ({ ...item, sources })),
        onToken: (text) => updateAnswer((item) => ({ ...item, content: item.content + text })),
        onDone: (answer) => updateAnswer((item) => ({ ...item, content: answer })),
      })
      return true
    } catch (error) {
      updateMessages(id, (current) => current.filter((item) => item.message_id !== assistantId && item.message_id !== user.message_id))
      if (activeIdRef.current === id) setActionError(messageFor(error))
      return false
    } finally {
      streamingRef.current = null
      setStreamingId(null)
    }
  }

  const retry = async () => {
    if (!active) return
    setActionError(null)
    try { const updated = await api.retry(active.repository_id); updateRepositoryWorkspace({ type: 'updated', repository: updated }) }
    catch (error) { setActionError(messageFor(error)) }
  }

  const refreshActiveRepository = async () => {
    if (!active) return
    setActionError(null)
    try {
      const updated = await api.repository(active.repository_id)
      updateRepositoryWorkspace({ type: 'updated', repository: updated })
    } catch (error) { setActionError(messageFor(error)) }
  }

  const confirmDialog = async () => {
    if (!active || !dialog) return
    setDialogBusy(true); setActionError(null)
    try {
      if (dialog === 'delete') {
        try {
          await api.deleteChat(active.chat_id)
        } catch (error) {
          if (!(error instanceof ApiError && error.status === 404)) throw error
        }
        updateRepositoryWorkspace({ type: 'removed', repositoryId: active.repository_id })
        setSelectedSource(null)
        setMessagesByRepository((current) => {
          const next = { ...current }
          delete next[active.repository_id]
          return next
        })
      } else {
        const updated = await api.reindex(active.repository_id)
        updateRepositoryWorkspace({ type: 'reindexed', repository: updated })
        setSelectedSource(null)
      }
      setDialog(null)
    } catch (error) { setActionError(messageFor(error)); setDialog(null) }
    finally { setDialogBusy(false) }
  }

  const showIntake = () => {
    closeMobileSidebar()
    updateRepositoryWorkspace({ type: 'intake' })
    setSelectedSource(null)
    setActionError(null)
  }

  const showRepository = !loading && !loadError && active
  const visibleSource = showRepository ? selectedSource : null
  let screen
  if (loading) screen = <LoadingScreen />
  else if (loadError) screen = <ErrorScreen message={loadError} onRetry={() => void loadRepositories()} />
  else if (!active) {
    screen = <NewRepository onCreate={(url) => void createRepository(url)} busy={creating} error={actionError} />
  } else if (view === 'processing') {
    screen = <ProcessingView repository={active} error={actionError}
      onRetry={() => void retry()} onRefresh={() => void refreshActiveRepository()}
      onChat={() => updateRepositoryWorkspace({ type: 'view', view: 'chat' })}
      onOverview={() => updateRepositoryWorkspace({ type: 'view', view: 'overview' })} />
  } else if (view === 'overview') screen = <Overview repository={active} />
  else {
    screen = <ChatWorkspace key={`chat:${active.repository_id}`} messages={messages} loading={chatLoadingId === activeId}
      streaming={streamingId !== null}
      streamStatus={streamingId === activeId ? streamStatus : 'Finishing an answer in another repository…'}
      error={actionError} onAsk={ask} onSource={openSource} />
  }

  return <div className={`app-shell ${collapsed ? 'sidebar-collapsed' : ''} ${visibleSource ? 'source-open' : ''}`}>
    <Sidebar repositories={repositories} activeId={activeId} collapsed={collapsed}
      onToggle={() => setCollapsed((value) => !value)} onNew={showIntake} onSelect={selectRepository} />
    {!collapsed && <button className="sidebar-scrim" aria-label="Close repositories" onClick={() => setCollapsed(true)} tabIndex={-1} />}
    <div className="workspace-shell" ref={workspace}>
      {showRepository && <TopBar key={`header:${active.repository_id}`} repository={active} view={view} busy={streamingId === activeId}
        onView={(next) => { updateRepositoryWorkspace({ type: 'view', view: next }); setSelectedSource(null) }}
        onDelete={() => setDialog('delete')} onReindex={() => setDialog('reindex')} />}
      {screen}
    </div>
    {visibleSource && <SourcePanel key={compact ? 'compact' : 'wide'} source={visibleSource} modal={compact} onClose={closeSource} />}
    {dialog && showRepository && <ConfirmDialog title={dialog === 'delete' ? `Delete ${active.repository_name}?` : `Re-index ${active.repository_name}?`} body={dialog === 'delete' ? <>This removes the chat, local repository copy, indexed vectors, and metadata. This action cannot be undone.</> : <>The current index will remain available until a fresh repository analysis begins. Chat is unavailable while re-indexing.</>} confirmLabel={dialog === 'delete' ? 'Delete repository' : 'Start re-index'} danger={dialog === 'delete'} busy={dialogBusy} onClose={() => setDialog(null)} onConfirm={() => void confirmDialog()} />}
  </div>
}

function messageFor(error: unknown): string { return error instanceof Error ? error.message : 'Something went wrong. Try again.' }
