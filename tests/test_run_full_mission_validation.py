"""/agent/run_full_mission signs a mission for an unauthenticated caller,
so its body is the user's limits as far as the gateway is concerned.
Anything malformed or out of range must be refused before signing (#48)."""
import pytest
from fastapi.testclient import TestClient

from apps.api.agent import runner


@pytest.fixture
def client():
    from apps.api.main import app
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("body", [
    {"budget_inr": "abc"},
    {"budget_inr": "nan"},
    {"budget_inr": "inf"},
    {"budget_inr": 0},
    {"budget_inr": -500},
    {"budget_inr": 1e15},
    {"upsell_cap": "x"},
    {"upsell_cap": 1000},
    {"upsell_cap": 0.5},
    {"allowed_categories": 5},
    {"allowed_categories": []},
    {"allowed_categories": ["weapons"]},
])
def test_bad_mission_request_is_refused_before_signing(client, monkeypatch, body):
    signed = []
    monkeypatch.setattr("apps.api.issuer.issue_mission",
                        lambda **kw: signed.append(kw) or {})
    resp = client.post("/agent/run_full_mission", json=body)
    assert resp.status_code == 422
    assert resp.json()["detail"]["error"]["error_code"] == "INVALID_MISSION_REQUEST"
    assert signed == []


def test_valid_mission_request_is_signed_with_its_limits(client, monkeypatch):
    signed = []

    def fake_issue(**kw):
        signed.append(kw)
        return {"mission_id": kw["mission_id"]}

    async def fake_run(mission):
        return {"status": "ok"}

    monkeypatch.setattr("apps.api.issuer.issue_mission", fake_issue)
    monkeypatch.setattr(runner, "run_mission", fake_run)
    resp = client.post("/agent/run_full_mission", json={
        "budget_inr": 5000, "upsell_cap": 1.3, "allowed_categories": "books"})
    assert resp.status_code == 200
    assert signed[0]["budget_paise"] == 500000
    assert signed[0]["upsell_cap"] == 1.3
    assert signed[0]["allowed_categories"] == ("books",)


def test_missions_started_in_the_same_second_are_distinct(client, monkeypatch):
    """#49: an id is the key for spend, revocation and R6, so it must be unique."""
    import time as _time

    from apps.api import execution as ex

    signed = []
    monkeypatch.setattr(_time, "time", lambda: 1_800_000_000)
    monkeypatch.setattr("apps.api.issuer.issue_mission",
                        lambda **kw: signed.append(kw) or {"mission_id": kw["mission_id"]})

    async def fake_run(mission):
        return {"status": "ok"}

    monkeypatch.setattr(runner, "run_mission", fake_run)
    for _ in range(2):
        assert client.post("/agent/run_full_mission", json={}).status_code == 200
    a, b = signed[0]["mission_id"], signed[1]["mission_id"]
    assert a != b and a.startswith("MSN-UI-1800000000-")

    ex.open_execution(mission_id=a, proposal_hash="p", approve_seq=1, quote_id="q",
                      amount_paise=5000, currency="INR", idempotency_key="k-a",
                      provider="simulated")
    assert ex.committed_spend(a) == 5000
    assert ex.committed_spend(b) == 0
