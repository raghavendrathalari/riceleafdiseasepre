"""Structured disease knowledge base (backend/app/data/disease_knowledge.json)."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)
KB_PATH = Path(__file__).resolve().parents[1] / "data" / "disease_knowledge.json"

FALLBACK_DISCLAIMER = ("General educational information only, not a professional agricultural diagnosis. "
                       "Please consult a local agricultural expert.")


def normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


class DiseaseService:
    def __init__(self, path: Path = KB_PATH):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.disclaimer: str = data.get("disclaimer", FALLBACK_DISCLAIMER)
        self._by_key: dict[str, dict] = {}
        self._lookup: dict[str, str] = {}
        for d in data["diseases"]:
            entry = {**d, "disclaimer": self.disclaimer}
            entry.pop("aliases", None)
            self._by_key[d["key"]] = entry
            for alias in [d["key"], d["name"], *d.get("aliases", [])]:
                self._lookup[normalize(alias)] = d["key"]

    def all(self) -> list[dict]:
        return list(self._by_key.values())

    def get(self, name: str) -> dict | None:
        key = self._lookup.get(normalize(name))
        return self._by_key.get(key) if key else None

    def display_name(self, key: str) -> str:
        d = self.get(key)
        return d["name"] if d else key.replace("_", " ").title()
