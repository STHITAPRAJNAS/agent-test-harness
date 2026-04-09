"""
Dataset registry and versioning — track which eval dataset was used for each
deployment / eval run.

The registry stores a catalogue of known eval datasets with:
* Name, version, description, tags
* File hash (SHA-256 of content) for integrity verification
* Canonical path on disk
* Change log entries (who changed it, when, why)

Storage: a single JSON file ``dataset-registry.json`` in the harness output
directory (or a configurable location).

Usage
-----
    from harness.core.dataset_registry import DatasetRegistry

    registry = DatasetRegistry(Path("eval-results/"))

    # Register a dataset version
    registry.register(
        name="weather_basic",
        path=Path("examples/weather_agent/evals/weather_basic.test.json"),
        version="1.2.0",
        description="Basic weather agent smoke tests",
        tags=["smoke", "weather"],
        author="alice@example.com",
    )

    # Verify integrity before a run
    entry = registry.get("weather_basic")
    ok = registry.verify(entry)

    # Track which dataset version was used in a run
    registry.record_usage(
        dataset_name="weather_basic",
        version="1.2.0",
        run_id="abc123",
    )
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REGISTRY_FILE = "dataset-registry.json"


@dataclass
class DatasetEntry:
    """A single dataset registration record."""

    name: str
    version: str
    path: str                       # relative or absolute path
    sha256: str                     # file hash at registration time
    description: str = ""
    tags: list[str] = field(default_factory=list)
    author: str = ""
    registered_at: str = ""
    changelog: list[dict[str, str]] = field(default_factory=list)
    usage_history: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "path": self.path,
            "sha256": self.sha256,
            "description": self.description,
            "tags": self.tags,
            "author": self.author,
            "registered_at": self.registered_at,
            "changelog": self.changelog,
            "usage_history": self.usage_history,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DatasetEntry":
        return cls(
            name=d["name"],
            version=d["version"],
            path=d["path"],
            sha256=d["sha256"],
            description=d.get("description", ""),
            tags=d.get("tags", []),
            author=d.get("author", ""),
            registered_at=d.get("registered_at", ""),
            changelog=d.get("changelog", []),
            usage_history=d.get("usage_history", []),
        )


class DatasetRegistry:
    """
    Persistent catalogue of eval dataset versions.

    Parameters
    ----------
    output_dir:
        Directory where ``dataset-registry.json`` is stored.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self._entries: dict[str, list[DatasetEntry]] = {}  # name → versions
        self._loaded = False

    @property
    def path(self) -> Path:
        return self.output_dir / _REGISTRY_FILE

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        path: Path | str,
        version: str = "1.0.0",
        description: str = "",
        tags: list[str] | None = None,
        author: str = "",
        change_note: str = "",
    ) -> DatasetEntry:
        """
        Register a dataset version.

        If the same *name* + *version* already exists, the entry is updated.
        The file hash is computed automatically.
        """
        self._load()
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        sha256 = _hash_file(file_path)
        now = datetime.now(timezone.utc).isoformat()

        changelog_entry: dict[str, str] = {
            "at": now,
            "author": author,
            "note": change_note or "Initial registration",
            "sha256": sha256,
        }

        entry = DatasetEntry(
            name=name,
            version=version,
            path=str(file_path),
            sha256=sha256,
            description=description,
            tags=tags or [],
            author=author,
            registered_at=now,
            changelog=[changelog_entry],
        )

        versions = self._entries.setdefault(name, [])

        # Update existing version entry if it already exists
        for i, existing in enumerate(versions):
            if existing.version == version:
                entry.changelog = existing.changelog + [changelog_entry]
                entry.usage_history = existing.usage_history
                versions[i] = entry
                self._save()
                logger.info("Updated dataset registry entry: %s v%s", name, version)
                return entry

        versions.append(entry)
        self._save()
        logger.info("Registered dataset: %s v%s (%s)", name, version, file_path)
        return entry

    def get(
        self, name: str, version: str | None = None
    ) -> DatasetEntry | None:
        """
        Return the specified dataset entry.

        If *version* is None, returns the most recently registered version.
        """
        self._load()
        versions = self._entries.get(name, [])
        if not versions:
            return None
        if version is None:
            return versions[-1]
        for entry in versions:
            if entry.version == version:
                return entry
        return None

    def list_datasets(self) -> list[dict[str, Any]]:
        """Return summary info for all registered datasets (latest versions)."""
        self._load()
        results: list[dict[str, Any]] = []
        for name, versions in sorted(self._entries.items()):
            if versions:
                latest = versions[-1]
                results.append({
                    "name": name,
                    "latest_version": latest.version,
                    "versions": [v.version for v in versions],
                    "description": latest.description,
                    "tags": latest.tags,
                    "registered_at": latest.registered_at,
                    "path": latest.path,
                })
        return results

    def verify(self, entry: DatasetEntry) -> bool:
        """
        Verify the file on disk matches the registered SHA-256 hash.

        Returns True if the file is unchanged, False if it has been modified
        or the file does not exist.
        """
        file_path = Path(entry.path)
        if not file_path.exists():
            logger.warning("Dataset file missing: %s", file_path)
            return False
        current_hash = _hash_file(file_path)
        if current_hash != entry.sha256:
            logger.warning(
                "Dataset integrity check FAILED for %s v%s: "
                "expected %s, got %s",
                entry.name, entry.version, entry.sha256[:12], current_hash[:12],
            )
            return False
        return True

    def record_usage(
        self, dataset_name: str, version: str, run_id: str, notes: str = ""
    ) -> None:
        """Record that a given run used this dataset version."""
        self._load()
        entry = self.get(dataset_name, version)
        if entry is None:
            logger.warning(
                "Cannot record usage — dataset '%s' v%s not in registry",
                dataset_name, version,
            )
            return
        entry.usage_history.append({
            "run_id": run_id,
            "at": datetime.now(timezone.utc).isoformat(),
            "notes": notes,
        })
        self._save()

    def diff_versions(
        self, name: str, version_a: str, version_b: str
    ) -> dict[str, Any]:
        """Compare two registered versions of a dataset."""
        self._load()
        a = self.get(name, version_a)
        b = self.get(name, version_b)
        if not a or not b:
            return {"error": "One or both versions not found"}
        return {
            "name": name,
            "version_a": version_a,
            "version_b": version_b,
            "sha_changed": a.sha256 != b.sha256,
            "sha_a": a.sha256[:12],
            "sha_b": b.sha256[:12],
            "path_a": a.path,
            "path_b": b.path,
            "registered_at_a": a.registered_at,
            "registered_at_b": b.registered_at,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._loaded:
            return
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                for name, versions_raw in raw.items():
                    self._entries[name] = [DatasetEntry.from_dict(v) for v in versions_raw]
                logger.debug("Loaded dataset registry from %s", self.path)
            except Exception as exc:
                logger.warning("Failed to load dataset registry: %s", exc)
        self._loaded = True

    def _save(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            name: [e.to_dict() for e in versions]
            for name, versions in self._entries.items()
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
