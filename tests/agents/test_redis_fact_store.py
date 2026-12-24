"""``RedisFactStore``: the hash layout, the subject keys and a real client.

Most tests use a dict with the four hash commands the store calls, so the key
layout is read directly. The last class runs the same operations through
``fakeredis``, which is a ``redis.asyncio.Redis``.
"""

from __future__ import annotations

import json

import pytest
from fakeredis import FakeAsyncRedis

from tempest_agents.agents import FactStore, RedisFactStore


class FakeRedis:
    """The four hash commands the Redis store uses."""

    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}

    async def hget(self, key: str, field: str) -> str | None:
        return self.hashes.get(key, {}).get(field)

    async def hset(self, key: str, field: str, value: str) -> int:
        self.hashes.setdefault(key, {})[field] = value
        return 1

    async def hdel(self, key: str, field: str) -> int:
        return 1 if self.hashes.get(key, {}).pop(field, None) is not None else 0

    async def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))


class TestRedisFactStore:
    async def test_put_then_get(self) -> None:
        store = RedisFactStore(FakeRedis())
        await store.put("plan", "pro", subject="u1")
        found = await store.get("plan", subject="u1")
        assert found is not None
        assert found.value == "pro"
        assert found.updated_at > 0

    async def test_one_hash_per_subject(self) -> None:
        redis = FakeRedis()
        store = RedisFactStore(redis, prefix="p")
        await store.put("plan", "pro", subject="u1")
        await store.put("plan", "free", subject="u2")
        assert set(redis.hashes) == {"p:u1", "p:u2"}

    async def test_a_shared_namespace_gets_its_own_bucket(self) -> None:
        redis = FakeRedis()
        await RedisFactStore(redis, prefix="p").put("plan", "shared")
        assert "p:_" in redis.hashes

    async def test_missing_is_none(self) -> None:
        assert await RedisFactStore(FakeRedis()).get("ghost") is None

    async def test_forget_reports_whether_it_existed(self) -> None:
        store = RedisFactStore(FakeRedis())
        await store.put("plan", "pro")
        assert await store.forget("plan") is True
        assert await store.forget("plan") is False

    async def test_all_is_sorted(self) -> None:
        store = RedisFactStore(FakeRedis())
        await store.put("zebra", "z")
        await store.put("alpha", "a")
        assert [f.key for f in await store.all()] == ["alpha", "zebra"]

    async def test_bytes_from_a_raw_client_are_decoded(self) -> None:
        class BytesRedis(FakeRedis):
            async def hgetall(self, key: str) -> dict[bytes, bytes]:
                return {
                    field.encode(): value.encode()
                    for field, value in self.hashes.get(key, {}).items()
                }

        redis = BytesRedis()
        redis.hashes["agent:facts:_"] = {
            "plan": json.dumps({"value": "pro", "updated_at": 1.0}),
        }
        facts = await RedisFactStore(redis).all()
        assert facts[0].key == "plan"
        assert facts[0].value == "pro"

    def test_it_satisfies_the_protocol(self) -> None:
        assert isinstance(RedisFactStore(FakeRedis()), FactStore)


class TestRedisSubjectKeys:
    async def test_none_empty_and_underscore_are_three_buckets(self) -> None:
        redis = FakeRedis()
        store = RedisFactStore(redis, prefix="p")
        await store.put("plan", "shared")
        await store.put("plan", "empty", subject="")
        await store.put("plan", "underscore", subject="_")
        assert len(redis.hashes) == 3
        shared = await store.get("plan")
        empty = await store.get("plan", subject="")
        underscore = await store.get("plan", subject="_")
        assert shared is not None and shared.value == "shared"
        assert empty is not None and empty.value == "empty"
        assert underscore is not None and underscore.value == "underscore"

    async def test_plain_subjects_keep_their_existing_key(self) -> None:
        redis = FakeRedis()
        await RedisFactStore(redis, prefix="p").put("plan", "pro", subject="u:1")
        assert set(redis.hashes) == {"p:u:1"}


class TestRealClient:
    @pytest.mark.parametrize("decode_responses", [True, False])
    async def test_the_four_operations(self, decode_responses: bool) -> None:
        """The store works whatever the client's decode setting."""
        redis = FakeAsyncRedis(decode_responses=decode_responses)
        store = RedisFactStore(redis)
        await store.put("plan", "pro", subject="u1")
        await store.put("city", "Recife", subject="u1")
        found = await store.get("plan", subject="u1")
        assert found is not None and found.value == "pro"
        assert [fact.key for fact in await store.all(subject="u1")] == ["city", "plan"]
        assert await store.forget("plan", subject="u1") is True
        assert await store.get("plan", subject="u1") is None
        assert await store.all(subject="u2") == []
