from __future__ import annotations

import struct

import pytest

from ps2_autopilot.jak1_semantic import Jak1GoalResolver, ORIGINAL_SYM_TO_STRING_OFFSET
from ps2_autopilot.pcsx2_pine_config import enable_pine_config, read_pine_config


class FakeMemory:
    def __init__(self, size: int = 0x00800000) -> None:
        self.data = bytearray(size)

    def write8(self, address: int, value: int) -> None:
        self.data[address] = value & 0xFF

    def write16(self, address: int, value: int) -> None:
        struct.pack_into("<H", self.data, address, value)

    def write32(self, address: int, value: int) -> None:
        struct.pack_into("<I", self.data, address, value & 0xFFFFFFFF)

    def write_f32(self, address: int, value: float) -> None:
        struct.pack_into("<f", self.data, address, value)

    def write_goal_string(self, pointer: int, value: str) -> None:
        raw = value.encode("ascii") + b"\x00"
        self.write32(pointer, len(value))
        self.data[pointer + 4 : pointer + 4 + len(raw)] = raw

    def read8(self, address: int) -> int:
        return self.data[address]

    def read16(self, address: int) -> int:
        return struct.unpack_from("<H", self.data, address)[0]

    def read32(self, address: int) -> int:
        return struct.unpack_from("<I", self.data, address)[0]

    def read_f32(self, address: int) -> float:
        return struct.unpack_from("<f", self.data, address)[0]

    def read32_many(self, addresses) -> list[int]:
        return [self.read32(address) for address in addresses]


def _retail_like_memory() -> FakeMemory:
    mem = FakeMemory()
    s7 = 0x00200004
    false_base = s7 - 4
    false_string = 0x00205004
    mem.write32(s7, s7)
    mem.write_goal_string(false_string, "#f")
    # OpenGOAL memory_dump_tool's #f probe reads base + 0xff38 + 4.
    mem.write32(false_base + ORIGINAL_SYM_TO_STRING_OFFSET + 4, false_string)

    process_type = 0x00500004
    trsqv_type = 0x00500104
    target_type = 0x00500204
    game_info_type = 0x00500304
    target_ptr = 0x00400004
    root_ptr = 0x00410004
    game_info_ptr = 0x00420004

    # process payload size 128 => raw allocated size 132 including the basic type tag.
    mem.write16(process_type + 8, 132)
    mem.write16(process_type + 10, 132)
    mem.write32(target_ptr - 4, target_type)
    mem.write32(root_ptr - 4, trsqv_type)
    mem.write32(game_info_ptr - 4, game_info_type)
    mem.write32(target_ptr + 128, root_ptr)

    # GOAL basic `trs` has a 16-byte basic header, followed by trans/rot/scale.
    # Keep scale at +48 as (1,1,1) to reproduce the live SCUS-97124 signature
    # that exposed the old bug: +48 was incorrectly decoded as transv.
    mem.write_f32(root_ptr + 12, 4096.0)
    mem.write_f32(root_ptr + 16, 8192.0)
    mem.write_f32(root_ptr + 20, 12288.0)
    mem.write_f32(root_ptr + 24, 1.0)
    mem.write_f32(root_ptr + 44, 1.0)
    mem.write_f32(root_ptr + 48, 1.0)
    mem.write_f32(root_ptr + 52, 1.0)
    mem.write_f32(root_ptr + 60, 2048.0)
    mem.write_f32(root_ptr + 64, 0.0)
    mem.write_f32(root_ptr + 68, -4096.0)
    mem.write_f32(root_ptr + 72, 1.0)

    mem.write_f32(game_info_ptr + 16, 5.0)
    mem.write_f32(game_info_ptr + 20, 12.0)
    mem.write_f32(game_info_ptr + 88, 2.0)
    mem.write_f32(game_info_ptr + 92, 1.0)

    symbol_values = {
        "*target*": target_ptr,
        "*game-info*": game_info_ptr,
        "target": target_type,
        "process": process_type,
        "trsqv": trsqv_type,
        "game-info": game_info_type,
    }
    table_start = s7 - 32768
    string_cursor = 0x00310004
    for index, (name, value) in enumerate(symbol_values.items()):
        sym = table_start + index * 8
        mem.write32(sym, value)
        mem.write32(sym + ORIGINAL_SYM_TO_STRING_OFFSET, string_cursor)
        mem.write_goal_string(string_cursor, name)
        string_cursor += 0x80
    return mem


def test_jak1_goal_symbols_self_resolve_without_absolute_addresses():
    resolver = Jak1GoalResolver(
        _retail_like_memory(),
        scan_start=0x001F0000,
        scan_end=0x00210000,
        scan_batch=4096,
    )
    state = resolver.snapshot()
    assert state["pine_schema_verified"] is True
    assert state["pine_semantic_schema"] == "jak1-goal-symbols-v2"
    assert state["power_cells"] == 1
    assert state["precursor_orbs"] == 12
    assert state["scout_flies"] == 2
    assert state["jak_x"] == 1.0
    assert state["jak_y"] == 2.0
    assert state["jak_z"] == 3.0
    assert state["jak_vx"] == 0.5
    assert state["jak_vy"] == 0.0
    assert state["jak_vz"] == -1.0
    assert state["pine_target_root_offset"] == 128


def test_symbol_map_exposes_named_runtime_objects():
    resolver = Jak1GoalResolver(
        _retail_like_memory(),
        scan_start=0x001F0000,
        scan_end=0x00210000,
        scan_batch=4096,
    )
    symbols = resolver.build_symbol_map()
    assert symbols["*target*"].value == 0x00400004
    assert symbols["*game-info*"].value == 0x00420004
    assert resolver.find_s7() == 0x00200004


def test_enable_pine_config_only_updates_emucore_and_backs_up(tmp_path):
    ini = tmp_path / "PCSX2.ini"
    ini.write_text(
        "[EmuCore]\nEnablePINE = false\nPINESlot = 28012\nSomeOtherSetting = 7\n\n"
        "[UI]\nEnablePINE = false\n",
        encoding="utf-8",
    )
    changed, backup = enable_pine_config(ini, port=28011)
    assert changed is True
    assert backup is not None and backup.exists()
    state = read_pine_config(ini)
    assert state.enabled is True
    assert state.port == 28011
    text = ini.read_text(encoding="utf-8")
    assert "SomeOtherSetting = 7" in text
    assert "[UI]\nEnablePINE = false" in text


def test_enable_pine_config_adds_missing_keys_to_emucore(tmp_path):
    ini = tmp_path / "PCSX2.ini"
    ini.write_text("[EmuCore]\nSomeOtherSetting = 7\n[UI]\nFoo = bar\n", encoding="utf-8")
    changed, _backup = enable_pine_config(ini, port=28011)
    assert changed is True
    state = read_pine_config(ini)
    assert state.enabled is True
    assert state.port == 28011


def _contact_session(monkeypatch):
    from ps2_autopilot import jak_contact_probe as probe

    mem = _retail_like_memory()
    moving_type = 0x00500404
    root = 0x00410004
    mem.write32(root - 4, moving_type)
    mem.write32(moving_type + 4, 0x00500104)
    mem.write32(root + probe.CSHAPE_MOVING_STATUS_OFFSET, probe.CSHAPE_ONGROUND)
    slot = 0x00200004 - 32768 + 6 * 8
    mem.write32(slot, moving_type)
    mem.write32(slot + ORIGINAL_SYM_TO_STRING_OFFSET, 0x00310404)
    mem.write_goal_string(0x00310404, "collide-shape-moving")
    mem.title = lambda: "Jak and Daxter"
    mem.game_id = lambda: "TEST"
    mem.uuid = lambda: "ABCD"
    mem.status = lambda: "running"
    created = []

    def factory(client):
        resolver = Jak1GoalResolver(client, scan_start=0x001F0000, scan_batch=4096)
        created.append(resolver)
        return resolver

    monkeypatch.setattr(probe, "Jak1GoalResolver", factory)
    return probe.JakContactSession(mem), mem, created


def _contact_sample(session, mem):
    return session.sample(mem, expected_game_id="TEST", expected_crc="ABCD")


def test_contact_session_reuses_discovery_but_refreshes_target_and_game_info(monkeypatch):
    session, mem, created = _contact_session(monkeypatch)
    cold = _contact_sample(session, mem)
    assert cold["pine_contact_cache_warm"] is False
    assert cold["jak_x"] == 1.0
    target, root, info = 0x00430004, 0x00440004, 0x00450004
    mem.write32(target - 4, 0x00500204)
    mem.write32(target + 128, root)
    mem.write32(root - 4, 0x00500404)
    mem.write_f32(root + 12, 16384.0)
    mem.write32(root + 0x110, 0)
    mem.write32(info - 4, 0x00500304)
    mem.write_f32(info + 92, 3.0)
    symbols = created[0].symbols
    mem.write32(symbols["*target*"].address, target)
    mem.write32(symbols["*game-info*"].address, info)
    warm = _contact_sample(session, mem)
    assert len(created) == 1
    assert warm["pine_contact_cache_warm"] is True
    assert warm["pine_contact_read_ms"] >= 0
    assert warm["jak_x"] == 4.0
    assert warm["power_cells"] == 3
    assert warm["jak_grounded"] is False
    assert warm["pine_target_root_ptr"] == warm["pine_contact_root_ptr"]


@pytest.mark.parametrize("change", ["anchor", "symbol-name", "identity", "paused", "ancestry"])
def test_contact_session_invalidates_cache_after_failed_validation(monkeypatch, change):
    from ps2_autopilot.jak_contact_probe import JakContactProbeError
    from ps2_autopilot.jak1_semantic import Jak1SemanticError

    session, mem, created = _contact_session(monkeypatch)
    _contact_sample(session, mem)
    if change == "anchor":
        mem.write32(created[0].s7, 0)
    elif change == "symbol-name":
        sym = created[0].symbols["*target*"]
        mem.write_goal_string(mem.read32(sym.address + ORIGINAL_SYM_TO_STRING_OFFSET), "other")
    elif change == "identity":
        mem.uuid = lambda: "OTHER"
    elif change == "paused":
        mem.status = lambda: "paused"
    else:
        mem.write32(0x00500404 + 4, 0x00500104)
        # Root remains valid trsqv but no longer descends from moving type.
        mem.write32(0x00410004 - 4, 0x00500104)
    with pytest.raises((JakContactProbeError, Jak1SemanticError)):
        _contact_sample(session, mem)
    assert session.resolver is None


def test_contact_session_rejects_identity_change_during_read(monkeypatch):
    from ps2_autopilot.jak_contact_probe import JakContactProbeError

    session, mem, created = _contact_session(monkeypatch)
    _contact_sample(session, mem)
    values = iter(["ABCD", "OTHER"])
    mem.uuid = lambda: next(values)
    with pytest.raises(JakContactProbeError, match="changed during read"):
        _contact_sample(session, mem)
    assert session.resolver is None


def test_contact_session_rejects_slot_mutation_during_read(monkeypatch):
    from ps2_autopilot.jak_contact_probe import JakContactProbeError

    session, mem, created = _contact_session(monkeypatch)
    _contact_sample(session, mem)
    original = created[0].snapshot
    def snapshot():
        result = original()
        mem.write32(created[0].symbols["*target*"].address, 0x00430004)
        return result
    monkeypatch.setattr(created[0], "snapshot", snapshot)
    with pytest.raises(JakContactProbeError, match="live GOAL symbol changed"):
        _contact_sample(session, mem)
    assert session.resolver is None


def test_live_snapshot_refreshes_relocated_target_and_game_info():
    mem = _retail_like_memory()
    resolver = Jak1GoalResolver(mem, scan_start=0x001F0000, scan_batch=4096)
    assert resolver.live_snapshot()["jak_x"] == 1.0
    target, root, info = 0x00430004, 0x00440004, 0x00450004
    mem.write32(target - 4, 0x00500204)
    mem.write32(target + 128, root)
    mem.write32(root - 4, 0x00500104)
    mem.write_f32(root + 16, 16384.)
    mem.write32(info - 4, 0x00500304)
    mem.write_f32(info + 92, 3.)
    mem.write32(resolver.symbols["*target*"].address, target)
    mem.write32(resolver.symbols["*game-info*"].address, info)
    state = resolver.live_snapshot()
    assert state["jak_x"] == 4.
    assert state["power_cells"] == 3
    assert state["pine_target_ptr"] == "0x00430004"


def test_live_snapshot_rejects_mid_read_slot_change(monkeypatch):
    from ps2_autopilot.jak1_semantic import Jak1SemanticError

    mem = _retail_like_memory()
    resolver = Jak1GoalResolver(mem, scan_start=0x001F0000, scan_batch=4096)
    resolver.live_snapshot()
    original = resolver.snapshot

    def snapshot():
        result = original()
        mem.write32(resolver.symbols["*target*"].address, 0x00430004)
        return result

    monkeypatch.setattr(resolver, "snapshot", snapshot)
    with pytest.raises(Jak1SemanticError, match="live GOAL symbol changed"):
        resolver.live_snapshot()
