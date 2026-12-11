"""MAYA Search Provider Interface (Provider-Independent Web Search Adapter)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class BaseSearchProvider(ABC):
    """Abstract interface for optional web search providers."""

    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    async def search(self, query: str, limit: int = 5) -> List[SearchResult]:
        pass


class DisabledSearchProvider(BaseSearchProvider):
    """Default safe no-op search provider when no search API key is configured."""

    def is_available(self) -> bool:
        return False

    async def search(self, query: str, limit: int = 5) -> List[SearchResult]:
        return []
