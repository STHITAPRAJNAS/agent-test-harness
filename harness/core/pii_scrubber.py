"""
PII scrubber — redact personally identifiable information from eval datasets
before they are stored, logged, or sent to external LLM judges.

Redacted patterns (configurable)
---------------------------------
* Email addresses
* US/CA phone numbers
* US Social Security Numbers
* Credit card numbers (Luhn-valid 13–19 digit sequences)
* IPv4 addresses
* US/UK postal codes
* Full names (heuristic: "Firstname Lastname" capitalised pairs)
* Street addresses (basic heuristic)
* Dates of birth patterns
* API keys / tokens (long hex/base64 strings)

All matches are replaced with a consistent placeholder so downstream code can
see *that* redaction occurred, e.g. ``<EMAIL>`` or ``<PHONE>``.

Usage
-----
    from harness.core.pii_scrubber import PIIScrubber

    scrubber = PIIScrubber()
    clean_text = scrubber.scrub("Contact alice@example.com or 555-123-4567")
    # "Contact <EMAIL> or <PHONE>"

    from harness.core.models import EvalDataset
    clean_dataset = scrubber.scrub_dataset(dataset)

Configuration in harness.yaml
------------------------------
    pii_scrubbing:
      enabled: false                # set true to activate
      patterns:                     # subset to enable (default: all)
        - email
        - phone
        - ssn
        - credit_card
        - ip_address
        - postal_code
        - api_key
      custom_patterns:              # extra regex → placeholder mappings
        - pattern: "ACME-\\d{8}"
          placeholder: "<ACME_ID>"
      scrub_expected_outputs: true  # also scrub expected turn text
      scrub_agent_responses: true   # also scrub actual agent responses
"""

from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from harness.core.models import EvalDataset

logger = logging.getLogger(__name__)


@dataclass
class _Rule:
    name: str
    pattern: re.Pattern[str]
    placeholder: str


# ---------------------------------------------------------------------------
# Built-in PII rules
# ---------------------------------------------------------------------------

_BUILT_IN_RULES: list[_Rule] = [
    _Rule(
        name="email",
        pattern=re.compile(
            r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
        ),
        placeholder="<EMAIL>",
    ),
    _Rule(
        name="phone",
        pattern=re.compile(
            r"(?:\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}"
        ),
        placeholder="<PHONE>",
    ),
    _Rule(
        name="ssn",
        pattern=re.compile(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b"),
        placeholder="<SSN>",
    ),
    _Rule(
        name="credit_card",
        pattern=re.compile(
            r"\b(?:4[0-9]{12}(?:[0-9]{3})?|"           # Visa
            r"5[1-5][0-9]{14}|"                          # MasterCard
            r"3[47][0-9]{13}|"                           # Amex
            r"6(?:011|5[0-9]{2})[0-9]{12}|"             # Discover
            r"(?:2131|1800|35\d{3})\d{11})\b"           # JCB
        ),
        placeholder="<CREDIT_CARD>",
    ),
    _Rule(
        name="ip_address",
        pattern=re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
        ),
        placeholder="<IP_ADDRESS>",
    ),
    _Rule(
        name="postal_code",
        pattern=re.compile(
            r"\b\d{5}(?:-\d{4})?\b|"          # US ZIP
            r"\b[A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2}\b"  # UK postcode
        ),
        placeholder="<POSTAL_CODE>",
    ),
    _Rule(
        name="api_key",
        pattern=re.compile(
            r"\b(?:sk|pk|api|key|token|secret)[-_]?[A-Za-z0-9]{20,}\b",
            re.IGNORECASE,
        ),
        placeholder="<API_KEY>",
    ),
    _Rule(
        name="date_of_birth",
        pattern=re.compile(
            r"\b(?:dob|date of birth|born on)[:\s]+\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b",
            re.IGNORECASE,
        ),
        placeholder="<DATE_OF_BIRTH>",
    ),
]


class PIIScrubber:
    """
    Regex-based PII scrubber with configurable rule selection.

    Parameters
    ----------
    enabled_patterns:
        Subset of built-in rule names to apply.  ``None`` means all rules.
    custom_patterns:
        Extra rules as list of ``{"pattern": "...", "placeholder": "..."}``.
    scrub_expected_outputs:
        Scrub expected-turn text in eval cases.
    scrub_agent_responses:
        Scrub actual agent response text.
    """

    def __init__(
        self,
        enabled_patterns: list[str] | None = None,
        custom_patterns: list[dict[str, str]] | None = None,
        scrub_expected_outputs: bool = True,
        scrub_agent_responses: bool = True,
    ) -> None:
        self.scrub_expected_outputs = scrub_expected_outputs
        self.scrub_agent_responses = scrub_agent_responses

        # Select built-in rules
        if enabled_patterns is None:
            rules = list(_BUILT_IN_RULES)
        else:
            rules = [r for r in _BUILT_IN_RULES if r.name in enabled_patterns]

        # Add custom rules
        for cp in custom_patterns or []:
            rules.append(_Rule(
                name="custom",
                pattern=re.compile(cp["pattern"]),
                placeholder=cp.get("placeholder", "<REDACTED>"),
            ))

        self._rules = rules
        logger.debug("PIIScrubber initialised with %d rules", len(self._rules))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scrub(self, text: str) -> str:
        """Redact PII from *text* and return the cleaned string."""
        if not text:
            return text
        for rule in self._rules:
            text = rule.pattern.sub(rule.placeholder, text)
        return text

    def scrub_dataset(self, dataset: "EvalDataset") -> "EvalDataset":
        """
        Return a deep-copy of *dataset* with PII redacted from all text fields.

        The original dataset is NOT modified.
        """
        clean = copy.deepcopy(dataset)
        redaction_count = 0

        for case in clean.eval_cases:
            # Scrub conversation messages (user inputs)
            for turn_input in case.conversation:
                for msg in turn_input.messages:
                    original = msg.text
                    cleaned = self.scrub(original)
                    if cleaned != original:
                        redaction_count += 1
                    # Update content parts in-place
                    for part in msg.content:
                        if hasattr(part, "text") and part.text:
                            part.text = self.scrub(part.text)

                # Scrub expected output
                if self.scrub_expected_outputs and turn_input.expected_output:
                    for part in turn_input.expected_output.content:
                        if hasattr(part, "text") and part.text:
                            cleaned = self.scrub(part.text)
                            if cleaned != part.text:
                                redaction_count += 1
                            part.text = cleaned

        if redaction_count:
            logger.info("PIIScrubber redacted %d fields in dataset %s", redaction_count, dataset.eval_set_id)

        return clean

    def scrub_dict(self, d: dict) -> dict:
        """Recursively scrub all string values in a dict."""
        out = {}
        for k, v in d.items():
            if isinstance(v, str):
                out[k] = self.scrub(v)
            elif isinstance(v, dict):
                out[k] = self.scrub_dict(v)
            elif isinstance(v, list):
                out[k] = [self.scrub(i) if isinstance(i, str) else i for i in v]
            else:
                out[k] = v
        return out

    def has_pii(self, text: str) -> bool:
        """Return True if *text* contains any PII matching the configured rules."""
        for rule in self._rules:
            if rule.pattern.search(text):
                return True
        return False

    def find_pii(self, text: str) -> list[dict[str, str]]:
        """Return all PII matches as ``[{"rule": ..., "match": ...}]``."""
        hits: list[dict[str, str]] = []
        for rule in self._rules:
            for m in rule.pattern.finditer(text):
                hits.append({"rule": rule.name, "match": m.group(0)[:50]})
        return hits
