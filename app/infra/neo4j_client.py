from __future__ import annotations
from functools import lru_cache
from neo4j import GraphDatabase, Driver
from app.config import settings
from app.infra.logger import logger


class Neo4jClient:
    def __init__(self) -> None:
        cfg = settings.neo4j
        self.uri = cfg.neo4j_uri
        self.user = cfg.neo4j_user
        self.password = cfg.neo4j_password
        self.database = cfg.neo4j_database
        self._driver: Driver | None = None
        self._available: bool | None = None

    def _ensure_driver(self) -> Driver | None:
        if self._available is False:
            return None
        if self._driver is not None:
            return self._driver
        try:
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
                connection_timeout=3,
            )
            self._driver.verify_connectivity()
            self._available = True
            logger.info(f'Neo4j connected: {self.uri}')
        except Exception as e:
            logger.warning(f'Neo4j not available: {e}')
            self._available = False
            self._driver = None
        return self._driver

    @property
    def is_available(self) -> bool:
        return self._ensure_driver() is not None

    def run(self, cypher: str, params: dict | None = None) -> list[dict]:
        driver = self._ensure_driver()
        if driver is None:
            return []
        try:
            with driver.session(database=self.database) as session:
                result = session.run(cypher, params or {})
                return [dict(record) for record in result]
        except Exception as e:
            logger.warning(f'Neo4j query failed: {e}')
            return []

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None


@lru_cache(maxsize=1)
def get_neo4j() -> Neo4jClient:
    return Neo4jClient()
