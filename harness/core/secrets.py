"""
Secrets manager integration — resolve API keys and credentials from external
secret stores at runtime instead of baking them into config files.

Supported backends
------------------
``env``
    Read from environment variables (default, always available).

``vault``
    HashiCorp Vault (requires ``hvac`` package).
    Set ``HARNESS_SECRETS__VAULT_ADDR`` and ``HARNESS_SECRETS__VAULT_TOKEN``
    (or use AppRole / Kubernetes auth via ``auth_method``).

``gcp``
    GCP Secret Manager (requires ``google-cloud-secret-manager``).
    Authenticates via ADC (Application Default Credentials).

``aws``
    AWS Secrets Manager (requires ``boto3``).
    Authenticates via IAM role or ``AWS_*`` env vars.

Usage in harness.yaml
---------------------
    secrets:
      backend: vault               # env | vault | gcp | aws
      # Vault
      vault_addr: "https://vault.corp.example.com"
      vault_token: ""              # or env: HARNESS_SECRETS__VAULT_TOKEN
      vault_mount: "secret"
      # GCP
      gcp_project: "my-gcp-project"
      # AWS
      aws_region: "us-east-1"

Then reference secrets in harness.yaml with a ``secret://`` URI:

    judge:
      api_key: "secret://harness/judge_api_key"

Or resolve programmatically::

    from harness.core.secrets import SecretsManager
    mgr = SecretsManager.from_config(config.secrets)
    key = mgr.resolve("secret://harness/judge_api_key")
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_SECRET_PREFIX = "secret://"


class SecretsManager:
    """
    Thin abstraction over multiple secrets backends.

    All public methods are synchronous — secret resolution happens at
    startup, not on the hot path.
    """

    def __init__(
        self,
        backend: str = "env",
        vault_addr: str = "",
        vault_token: str = "",
        vault_mount: str = "secret",
        vault_auth_method: str = "token",
        gcp_project: str = "",
        aws_region: str = "us-east-1",
        cache: bool = True,
    ) -> None:
        self.backend = backend.lower()
        self.vault_addr = vault_addr or os.environ.get("HARNESS_SECRETS__VAULT_ADDR", "")
        self.vault_token = vault_token or os.environ.get("HARNESS_SECRETS__VAULT_TOKEN", "")
        self.vault_mount = vault_mount
        self.vault_auth_method = vault_auth_method
        self.gcp_project = gcp_project
        self.aws_region = aws_region
        self._cache: dict[str, str] = {} if cache else None  # type: ignore[assignment]
        self._vault_client: Any = None
        self._gcp_client: Any = None
        self._aws_client: Any = None

    @classmethod
    def from_config(cls, cfg: Any) -> "SecretsManager":
        return cls(
            backend=getattr(cfg, "backend", "env"),
            vault_addr=getattr(cfg, "vault_addr", ""),
            vault_token=getattr(cfg, "vault_token", ""),
            vault_mount=getattr(cfg, "vault_mount", "secret"),
            vault_auth_method=getattr(cfg, "vault_auth_method", "token"),
            gcp_project=getattr(cfg, "gcp_project", ""),
            aws_region=getattr(cfg, "aws_region", "us-east-1"),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve(self, value: str) -> str:
        """
        Resolve a ``secret://`` URI to a plaintext value.

        Non-``secret://`` strings are returned as-is (safe to call on any
        config value without checking).
        """
        if not isinstance(value, str) or not value.startswith(_SECRET_PREFIX):
            return value

        path = value[len(_SECRET_PREFIX):]

        if self._cache is not None and path in self._cache:
            return self._cache[path]

        resolved = self._fetch(path)
        if self._cache is not None:
            self._cache[path] = resolved
        return resolved

    def resolve_dict(self, d: dict[str, Any]) -> dict[str, Any]:
        """Recursively resolve all ``secret://`` values in a dict."""
        out: dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, str):
                out[k] = self.resolve(v)
            elif isinstance(v, dict):
                out[k] = self.resolve_dict(v)
            elif isinstance(v, list):
                out[k] = [self.resolve(i) if isinstance(i, str) else i for i in v]
            else:
                out[k] = v
        return out

    # ------------------------------------------------------------------
    # Backend dispatch
    # ------------------------------------------------------------------

    def _fetch(self, path: str) -> str:
        logger.debug("Resolving secret '%s' via backend '%s'", path, self.backend)
        if self.backend == "env":
            return self._fetch_env(path)
        if self.backend == "vault":
            return self._fetch_vault(path)
        if self.backend == "gcp":
            return self._fetch_gcp(path)
        if self.backend == "aws":
            return self._fetch_aws(path)
        raise ValueError(f"Unknown secrets backend: {self.backend!r}")

    # -- env ---------------------------------------------------------------

    def _fetch_env(self, path: str) -> str:
        """
        Treat the path as an environment variable name (uppercased, slashes → _).
        Example: secret://harness/judge_api_key → HARNESS_JUDGE_API_KEY
        """
        env_key = path.replace("/", "_").upper()
        value = os.environ.get(env_key)
        if value is None:
            raise KeyError(
                f"Secret '{path}' not found in environment as '{env_key}'. "
                f"Set the environment variable or switch to a different secrets backend."
            )
        return value

    # -- vault -------------------------------------------------------------

    def _fetch_vault(self, path: str) -> str:
        try:
            import hvac  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "HashiCorp Vault backend requires 'hvac'. "
                "Install with: pip install hvac"
            ) from exc

        if self._vault_client is None:
            self._vault_client = hvac.Client(
                url=self.vault_addr,
                token=self.vault_token,
            )
            if not self._vault_client.is_authenticated():
                raise RuntimeError(
                    f"Vault authentication failed (addr={self.vault_addr!r}). "
                    "Check HARNESS_SECRETS__VAULT_TOKEN."
                )

        # path format: harness/judge_api_key → mount=secret, path=harness, key=judge_api_key
        parts = path.rsplit("/", 1)
        secret_path, key = (parts[0], parts[1]) if len(parts) == 2 else (path, "value")

        response = self._vault_client.secrets.kv.v2.read_secret_version(
            path=secret_path,
            mount_point=self.vault_mount,
        )
        data = response["data"]["data"]
        if key not in data:
            raise KeyError(
                f"Key '{key}' not found in Vault secret '{secret_path}'. "
                f"Available keys: {list(data.keys())}"
            )
        return str(data[key])

    # -- GCP ---------------------------------------------------------------

    def _fetch_gcp(self, path: str) -> str:
        try:
            from google.cloud import secretmanager  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "GCP backend requires 'google-cloud-secret-manager'. "
                "Install with: pip install google-cloud-secret-manager"
            ) from exc

        if self._gcp_client is None:
            self._gcp_client = secretmanager.SecretManagerServiceClient()

        project = self.gcp_project or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        if not project:
            raise ValueError(
                "GCP project not set. Configure 'secrets.gcp_project' or "
                "set the GOOGLE_CLOUD_PROJECT environment variable."
            )

        # path: harness/judge_api_key → secret name: harness_judge_api_key
        secret_name = path.replace("/", "_")
        resource = f"projects/{project}/secrets/{secret_name}/versions/latest"
        response = self._gcp_client.access_secret_version(request={"name": resource})
        return response.payload.data.decode("utf-8")

    # -- AWS ---------------------------------------------------------------

    def _fetch_aws(self, path: str) -> str:
        try:
            import boto3  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "AWS backend requires 'boto3'. "
                "Install with: pip install boto3"
            ) from exc

        if self._aws_client is None:
            self._aws_client = boto3.client(
                "secretsmanager", region_name=self.aws_region
            )

        secret_id = path.replace("/", "-")
        try:
            response = self._aws_client.get_secret_value(SecretId=secret_id)
        except self._aws_client.exceptions.ResourceNotFoundException:
            raise KeyError(f"AWS secret '{secret_id}' not found in region '{self.aws_region}'.")

        import json as _json
        raw = response.get("SecretString", "")
        try:
            # If the secret is a JSON object, return the 'value' key
            parsed = _json.loads(raw)
            return str(parsed.get("value", raw))
        except (_json.JSONDecodeError, TypeError):
            return raw
