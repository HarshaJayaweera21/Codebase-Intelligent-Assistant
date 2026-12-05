import assert from 'node:assert/strict'
import test from 'node:test'
import {
  getRepositoryScreen,
  initialRepositoryWorkspace,
  repositoryWorkspaceReducer,
} from '../src/repositoryWorkspace.ts'

const ready = { repository_id: 'ready-repo', status: 'ready' }
const processing = { repository_id: 'processing-repo', status: 'indexing' }

test('deleting the last repository clears the repository screen even after a late status update', () => {
  const loaded = repositoryWorkspaceReducer(initialRepositoryWorkspace, { type: 'loaded', repositories: [ready] })
  const deleted = repositoryWorkspaceReducer(loaded, { type: 'removed', repositoryId: ready.repository_id })
  const lateUpdate = repositoryWorkspaceReducer(deleted, { type: 'updated', repository: ready })

  assert.deepEqual(lateUpdate.repositories, [])
  assert.deepEqual(getRepositoryScreen(lateUpdate), { repository: null, view: 'new' })
})

test('deleting one repository selects the next repository and its own view', () => {
  const loaded = repositoryWorkspaceReducer(initialRepositoryWorkspace, { type: 'loaded', repositories: [ready, processing] })
  const deleted = repositoryWorkspaceReducer(loaded, { type: 'removed', repositoryId: ready.repository_id })

  assert.deepEqual(getRepositoryScreen(deleted), { repository: processing, view: 'processing' })
})

test('opening the intake screen clears the active repository while retaining the sidebar list', () => {
  const loaded = repositoryWorkspaceReducer(initialRepositoryWorkspace, { type: 'loaded', repositories: [ready] })
  const intake = repositoryWorkspaceReducer(loaded, { type: 'intake' })
  const refreshed = repositoryWorkspaceReducer(intake, { type: 'loaded', repositories: [ready] })

  assert.deepEqual(refreshed.repositories, [ready])
  assert.deepEqual(getRepositoryScreen(refreshed), { repository: null, view: 'new' })
})
