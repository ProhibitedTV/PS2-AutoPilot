from ps2_autopilot.pine import PineClient, PineCommand, PineSnapshot, PineTelemetryBridge


def test_pine_client_exposes_reads_but_no_writes():
    client = PineClient()
    assert callable(client.read8)
    assert callable(client.read16)
    assert callable(client.read32)
    assert callable(client.read64)
    assert not hasattr(client, "write8")
    assert not hasattr(client, "write32")
    assert not hasattr(client, "savestate")


def test_pine_command_numbers_match_pcsx2_protocol():
    assert PineCommand.READ8 == 0
    assert PineCommand.READ16 == 1
    assert PineCommand.READ32 == 2
    assert PineCommand.READ64 == 3
    assert PineCommand.VERSION == 8
    assert PineCommand.TITLE == 0x0B
    assert PineCommand.GAME_ID == 0x0C
    assert PineCommand.UUID == 0x0D
    assert PineCommand.GAME_VERSION == 0x0E
    assert PineCommand.STATUS == 0x0F


def test_title_only_identity_is_diagnostic_when_no_ram_fields_exist():
    bridge = PineTelemetryBridge(
        {
            "enabled": True,
            "expected_title_contains": "jak and daxter",
            "fields": {},
        }
    )
    bridge.snapshot = PineSnapshot(game_title="Jak and Daxter: The Precursor Legacy")
    assert bridge._identity_verified() is True


def test_ram_fields_require_exact_id_or_crc_gate_not_title_alone():
    bridge = PineTelemetryBridge(
        {
            "enabled": True,
            "expected_title_contains": "jak and daxter",
            "fields": {"jak_x": {"address": "0x1000", "type": "f32"}},
        }
    )
    bridge.snapshot = PineSnapshot(game_title="Jak and Daxter: The Precursor Legacy")
    assert bridge._identity_verified() is False


def test_exact_id_can_unlock_configured_ram_fields():
    bridge = PineTelemetryBridge(
        {
            "enabled": True,
            "expected_game_ids": ["SCUS-TEST"],
            "expected_title_contains": "jak and daxter",
            "fields": {"jak_x": {"address": "0x1000", "type": "f32"}},
        }
    )
    bridge.snapshot = PineSnapshot(
        game_title="Jak and Daxter: The Precursor Legacy",
        game_id="SCUS-TEST",
    )
    assert bridge._identity_verified() is True


class _Client:
    def __init__(self):
        self.current_id = "TEST"
        self.current_crc = "ABCD"
        self.current_status = "running"
        self.fail = False
        self.manual_reads = 0
        self.closed = False

    def version(self): return "test"
    def title(self): return "Jak and Daxter"
    def game_id(self): return self.current_id
    def uuid(self): return self.current_crc
    def game_version(self): return "1"
    def status(self):
        if self.fail:
            raise OSError("disconnected")
        return self.current_status
    def read32(self, address):
        self.manual_reads += 1
        return 5
    def close(self):
        self.closed = True


def _bridge(monkeypatch, **config):
    from ps2_autopilot import pine

    created = []
    class Resolver:
        def __init__(self, client):
            self.calls = 0
            self.fail = False
            created.append(self)
        def live_snapshot(self):
            self.calls += 1
            if self.fail:
                raise pine.Jak1SemanticError("changed symbol")
            return {"pine_schema_verified": True, "jak_x": float(self.calls)}
    monkeypatch.setattr(pine, "Jak1GoalResolver", Resolver)
    bridge = PineTelemetryBridge({
        "enabled": True, "auto_jak1_symbols": True,
        "expected_game_ids": ["TEST"], **config,
    })
    bridge.client = _Client()
    return bridge, created


def test_production_bridge_reads_live_each_poll_not_cached_success(monkeypatch):
    bridge, created = _bridge(monkeypatch)
    assert bridge.poll(1.)["jak_x"] == 1.
    assert bridge.poll(1.1)["pine_sampled_at"] == 1.
    assert bridge.poll(1.25)["jak_x"] == 2.
    assert len(created) == 1


def test_schema_failure_drops_success_and_retries_after_backoff(monkeypatch):
    bridge, created = _bridge(monkeypatch, schema_retry_interval_seconds=2.)
    bridge.poll(1.)
    created[0].fail = True
    failure = bridge.poll(1.25)
    assert failure["pine_schema_verified"] is False
    assert "jak_x" not in failure
    assert bridge._jak1_resolver is None
    assert bridge.poll(1.5)["pine_schema_verified"] is False
    assert len(created) == 1
    assert bridge.poll(3.25)["jak_x"] == 1.
    assert len(created) == 2


def test_transport_failure_clears_semantics_and_resolver(monkeypatch):
    bridge, created = _bridge(monkeypatch)
    bridge.poll(1.)
    bridge.client.fail = True
    failure = bridge.poll(1.25)
    assert failure["pine_available"] is False
    assert failure["pine_verified"] is False
    assert failure["pine_stale"] is True
    assert "jak_x" not in failure
    assert bridge._jak1_resolver is None
    assert bridge.client.closed
    bridge.client.fail = False
    assert bridge.poll(3.25)["jak_x"] == 1.
    assert len(created) == 2


def test_auto_discovery_respects_configured_identity_and_running_state(monkeypatch):
    bridge, created = _bridge(monkeypatch, expected_crcs=["ABCD"])
    bridge.client.current_crc = "OTHER"
    assert bridge.poll(1.)["pine_schema_verified"] is False
    assert not created
    bridge.client.current_crc = "ABCD"
    assert bridge.poll(6.)["pine_schema_verified"] is True
    bridge.client.current_status = "paused"
    assert bridge.poll(6.25)["pine_schema_verified"] is False
    assert bridge._jak1_resolver is None
    bridge.client.current_status = "running"
    assert bridge.poll(6.5)["jak_x"] == 1.
    assert len(created) == 2


def test_auto_discovery_never_unlocks_manual_addresses_with_title_only(monkeypatch):
    bridge, created = _bridge(
        monkeypatch, expected_game_ids=[], expected_title_contains="jak and daxter",
        fields={"manual": 0x1000},
    )
    assert bridge.poll(1.)["pine_schema_verified"] is True
    assert bridge.poll(1.25)["pine_schema_verified"] is True
    assert bridge.client.manual_reads == 0
