from __future__ import annotations
from functools import lru_cache
from typing import Any
from neo4j import GraphDatabase
from app.config import settings
from app.infra.logger import logger


class Neo4jClient:
    def __init__(self) -> None:
        self.uri = settings.neo4j.neo4j_uri
        self.user = settings.neo4j.neo4j_user
        self.password = settings.neo4j.neo4j_password
        self.database = settings.neo4j.neo4j_database
        self._driver = None

    def _ensure_driver(self):
        if self._driver is None:
            logger.info(f'Connecting Neo4j: {self.uri}')
            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        return self._driver

    def verify(self) -> bool:
        try:
            self._ensure_driver().verify_connectivity()
            return True
        except Exception as e:
            logger.warning(f'Neo4j connectivity check failed: {e}')
            return False

    def run(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self._ensure_driver().session(database=self.database) as session:
            result = session.run(cypher, params or {})
            return [dict(record) for record in result]

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None


@lru_cache(maxsize=1)
def get_neo4j() -> Neo4jClient:
    return Neo4jClient()
