"""API-key store: lifecycle, hashing, bootstrap, usage accounting."""

import sqlite3
from datetime import date

import pytest
import pytest_asyncio

from qbert0g.database import Database


@pytest_asyncio.fixture
async def db(tmp_path):
    database = Database(str(tmp_path / "keys.db"))
    await database.connect(bootstrap_admin_key="bootstrap-admin-secret")
    yield database
    await database.disconnect()


class TestBootstrap:
    async def test_bootstrap_admin_created_and_valid(self, db):
        info = await db.validate_api_key("bootstrap-admin-secret")
        assert info is not None
        assert info["is_admin"] is True
        assert info["primary_device_id"] == "*"

    async def test_bootstrap_is_idempotent(self, db):
        await db._create_bootstrap_admin("bootstrap-admin-secret")
        keys = await db.list_api_keys()
        assert sum(1 for k in keys if k["name"] == "Bootstrap Admin") == 1


class TestKeyLifecycle:
    async def test_create_validate_roundtrip(self, db):
        raw, info = await db.create_api_key("client-a", "mock-0", rate_limit=5)
        validated = await db.validate_api_key(raw)
        assert validated["id"] == info["id"]
        assert validated["rate_limit"] == 5
        assert validated["primary_device_id"] == "mock-0"

    async def test_raw_key_never_stored(self, db):
        raw, _ = await db.create_api_key("client-b", "mock-0")
        cursor = await db.conn.execute("SELECT key_hash, key_prefix FROM api_keys")
        for row in await cursor.fetchall():
            assert row["key_hash"] != raw
        # only the 8-char prefix is retained for display
        assert (await db.list_api_keys())[0]["key_prefix"] == raw[:8]

    async def test_invalid_key_rejected(self, db):
        assert await db.validate_api_key("not-a-key") is None

    async def test_disabled_key_rejected(self, db):
        raw, info = await db.create_api_key("client-c", "mock-0")
        await db.update_api_key(info["id"], enabled=False)
        assert await db.validate_api_key(raw) is None
        await db.update_api_key(info["id"], enabled=True)
        assert await db.validate_api_key(raw) is not None

    async def test_delete(self, db):
        raw, info = await db.create_api_key("client-d", "mock-0")
        assert await db.delete_api_key(info["id"]) is True
        assert await db.validate_api_key(raw) is None
        assert await db.delete_api_key(info["id"]) is False


class TestUsage:
    async def test_usage_accumulates(self, db):
        _, info = await db.create_api_key("client-e", "mock-0")
        day = date.today().isoformat()
        await db.write_usage({(info["id"], day): (1, 100)})
        await db.write_usage({(info["id"], day): (1, 50)})
        today = await db.get_usage_today(info["id"])
        assert today == {"requests": 2, "bytes_served": 150}
        assert await db.load_usage(day) == {info["id"]: (2, 150)}

    async def test_usage_stats_shape(self, db):
        _, info = await db.create_api_key("client-f", "mock-0")
        await db.write_usage({(info["id"], date.today().isoformat()): (1, 64)})
        stats = await db.get_usage_stats(info["id"])
        assert stats["total_bytes"] == 64
        assert stats["today_requests"] == 1
        assert stats["history"][0]["bytes_served"] == 64


class TestWriteUsage:
    """What the daemon's sync relies on: one transaction, and reads that do not write."""

    async def test_everything_or_nothing(self, db):
        _, info = await db.create_api_key("client-g", "mock-0")
        day = date.today().isoformat()
        with pytest.raises(sqlite3.Error):
            # The usage statement succeeds, the last-use statement cannot bind its value.
            await db.write_usage({(info["id"], day): (1, 10)}, {info["id"]: object()})
        assert await db.load_usage(day) == {}  # rolled back with it
        await db.write_usage({(info["id"], day): (1, 10)}, {info["id"]: "2026-12-12T20:00:00"})
        assert await db.load_usage(day) == {info["id"]: (1, 10)}
        assert (await db.get_api_key_by_id(info["id"]))["last_used_at"] == "2026-12-12T20:00:00"

    async def test_several_keys_and_days_in_one_call(self, db):
        _, a = await db.create_api_key("client-h", "mock-0")
        _, b = await db.create_api_key("client-i", "mock-0")
        await db.write_usage(
            {
                (a["id"], "2026-12-11"): (2, 20),
                (a["id"], "2026-12-12"): (3, 30),
                (b["id"], "2026-12-12"): (1, 5),
            }
        )
        await db.write_usage({(a["id"], "2026-12-12"): (1, 1)})
        assert await db.load_usage("2026-12-11") == {a["id"]: (2, 20)}
        assert await db.load_usage("2026-12-12") == {a["id"]: (4, 31), b["id"]: (1, 5)}

    async def test_usage_of_a_deleted_key_is_dropped(self, db):
        _, info = await db.create_api_key("client-j", "mock-0")
        await db.delete_api_key(info["id"])
        day = date.today().isoformat()
        await db.write_usage({(info["id"], day): (1, 10)}, {info["id"]: "2026-12-12T20:00:00"})
        assert await db.load_usage(day) == {}

    async def test_validating_a_key_writes_nothing(self, db):
        raw, info = await db.create_api_key("client-k", "mock-0")
        assert (await db.validate_api_key(raw))["id"] == info["id"]
        assert (await db.get_api_key_by_id(info["id"]))["last_used_at"] is None

    async def test_load_api_keys_is_by_hash_and_includes_disabled_keys(self, db):
        raw, info = await db.create_api_key("client-l", "mock-0", daily_byte_limit=9)
        await db.update_api_key(info["id"], enabled=False)
        row = (await db.load_api_keys())[Database.hash_key(raw)]
        assert row["id"] == info["id"] and row["enabled"] is False
        assert row["daily_byte_limit"] == 9
