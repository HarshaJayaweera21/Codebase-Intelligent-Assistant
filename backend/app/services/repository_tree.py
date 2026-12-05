from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from app.services.repository_scanner import (
    IGNORED_DIRECTORIES,
    should_ignore_path,
    scan_repository,
)


MAX_TREE_ENTRIES = 5_000


@dataclass(frozen=True)
class RepositoryTreeEntry:
    path: str
    name: str
    entry_type: str
    language: str | None
    indexed: bool
    size_bytes: int | None


@dataclass(frozen=True)
class RepositoryTree:
    entries: list[RepositoryTreeEntry]
    truncated: bool


def build_repository_tree(
    repository_path: Path,
    *,
    max_entries: int = MAX_TREE_ENTRIES,
) -> RepositoryTree:
    root = repository_path.resolve()
    if not root.is_dir():
        raise FileNotFoundError("The local repository copy is unavailable.")

    scan_result = scan_repository(root)
    indexed_files = {
        file.relative_path: file for file in scan_result.files
    }
    entries: list[RepositoryTreeEntry] = []
    truncated = False

    for current_root, directory_names, file_names in os.walk(
        root,
        topdown=True,
        followlinks=False,
    ):
        current_path = Path(current_root)
        directory_names[:] = sorted(
            (
                name
                for name in directory_names
                if name not in IGNORED_DIRECTORIES
                and not (current_path / name).is_symlink()
            ),
            key=str.casefold,
        )

        for name in directory_names:
            path = current_path / name
            relative_path = path.relative_to(root).as_posix()
            entries.append(
                RepositoryTreeEntry(
                    path=relative_path,
                    name=name,
                    entry_type="directory",
                    language=None,
                    indexed=False,
                    size_bytes=None,
                )
            )
            if len(entries) >= max_entries:
                truncated = True
                return RepositoryTree(entries=entries, truncated=truncated)

        for name in sorted(file_names, key=str.casefold):
            path = current_path / name
            if path.is_symlink() or should_ignore_path(path, root):
                continue
            relative_path = path.relative_to(root).as_posix()
            indexed_file = indexed_files.get(relative_path)
            try:
                size_bytes = path.stat().st_size
            except OSError:
                size_bytes = None
            entries.append(
                RepositoryTreeEntry(
                    path=relative_path,
                    name=name,
                    entry_type="file",
                    language=(
                        indexed_file.language if indexed_file is not None else None
                    ),
                    indexed=indexed_file is not None,
                    size_bytes=size_bytes,
                )
            )
            if len(entries) >= max_entries:
                truncated = True
                return RepositoryTree(entries=entries, truncated=truncated)

    return RepositoryTree(entries=entries, truncated=truncated)
