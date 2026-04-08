"""Base reporter interface."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from harness.core.config import ReportConfig
    from harness.core.models import HarnessReport


class BaseReporter(ABC):
    def __init__(self, config: "ReportConfig") -> None:
        self.config = config

    @abstractmethod
    async def write(self, report: "HarnessReport") -> None:
        """Persist or display the report."""
