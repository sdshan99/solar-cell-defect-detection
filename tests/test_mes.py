from src.detect import Detection
from src.mes import MESClient, build_payload


def test_build_payload_structure():
    dets = [Detection("crack", 0.9, (1, 2, 3, 4), 12)]
    payload = build_payload("CELL_001", "CRITICAL", dets)
    assert payload["cell_id"] == "CELL_001"
    assert payload["severity"] == "CRITICAL"
    assert payload["result"] == "FAIL"
    assert payload["defect_count"] == 1
    assert payload["defects"][0]["label"] == "crack"
    assert "timestamp" in payload


def test_build_payload_pass():
    payload = build_payload("CELL_002", "MINOR", [])
    assert payload["result"] == "PASS"
    assert payload["defect_count"] == 0


def test_disabled_client_does_not_send():
    client = MESClient(enabled=False)
    # Should return False (not sent) and never raise.
    assert client.send(build_payload("CELL_003", "OK", [])) is False


def test_unreachable_client_returns_false():
    # Nothing is listening on this port; send must fail gracefully.
    client = MESClient(host="127.0.0.1", port=59999, timeout=0.5, enabled=True)
    assert client.send(build_payload("CELL_004", "OK", [])) is False
