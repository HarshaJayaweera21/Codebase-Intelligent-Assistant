import type { Repository, WorkspaceView } from './types'

type RepositoryView = Exclude<WorkspaceView, 'new'>
type Selection = { repositoryId: string; view: RepositoryView }

interface RepositoryWorkspace {
  repositories: Repository[]
  // Undefined means the first load can choose a repository. Null is the intake screen.
  selection: Selection | null | undefined
}

type WorkspaceAction =
  | { type: 'loaded'; repositories: Repository[] }
  | { type: 'selected'; repositoryId: string }
  | { type: 'intake' }
  | { type: 'added'; repository: Repository }
  | { type: 'updated' | 'reindexed'; repository: Repository }
  | { type: 'removed'; repositoryId: string }
  | { type: 'view'; view: RepositoryView }

export const initialRepositoryWorkspace: RepositoryWorkspace = { repositories: [], selection: undefined }

function openRepository(repository: Repository | undefined): Selection | null {
  return repository ? {
    repositoryId: repository.repository_id,
    view: repository.status === 'ready' ? 'chat' : 'processing',
  } : null
}

export function repositoryWorkspaceReducer(state: RepositoryWorkspace, action: WorkspaceAction): RepositoryWorkspace {
  switch (action.type) {
    case 'loaded': {
      const { repositories } = action
      const selection = state.selection === null || repositories.some((repo) => repo.repository_id === state.selection?.repositoryId)
        ? state.selection
        : openRepository(repositories[0])
      return { repositories, selection }
    }
    case 'selected': {
      const repository = state.repositories.find((repo) => repo.repository_id === action.repositoryId)
      return repository ? { ...state, selection: openRepository(repository) } : state
    }
    case 'intake':
      return { ...state, selection: null }
    case 'added':
      return {
        repositories: [action.repository, ...state.repositories.filter((repo) => repo.repository_id !== action.repository.repository_id)],
        selection: { repositoryId: action.repository.repository_id, view: 'processing' },
      }
    case 'updated':
    case 'reindexed': {
      const repositoryId = action.repository.repository_id
      return {
        repositories: state.repositories.map((repo) => repo.repository_id === repositoryId ? action.repository : repo),
        selection: action.type === 'reindexed' && state.selection?.repositoryId === repositoryId
          ? { repositoryId, view: 'processing' }
          : state.selection,
      }
    }
    case 'removed': {
      const repositories = state.repositories.filter((repo) => repo.repository_id !== action.repositoryId)
      return {
        repositories,
        selection: state.selection?.repositoryId === action.repositoryId ? openRepository(repositories[0]) : state.selection,
      }
    }
    case 'view':
      return state.selection ? { ...state, selection: { ...state.selection, view: action.view } } : state
  }
}

export function getRepositoryScreen(state: RepositoryWorkspace) {
  const repository = state.repositories.find((repo) => repo.repository_id === state.selection?.repositoryId) ?? null
  const view: WorkspaceView = repository && state.selection ? state.selection.view : 'new'
  return { repository, view }
}
