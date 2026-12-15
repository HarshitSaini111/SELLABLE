"""#53: idle clients must not stay in the limiter forever, and a sweep
must never reset a client that is still inside its window."""
from apps.api import ratelimit


def test_idle_clients_are_evicted():
    for i in range(10_000):
        ratelimit.allow(f"10.0.{i // 256}.{i % 256}", bucket="attack", limit=5, now=0)
    for _ in range(ratelimit._SWEEP_EVERY):
        ratelimit.allow("x", bucket="attack", limit=10_000, now=10_000)
    assert len(ratelimit._buckets) == 1


def test_sweep_keeps_an_active_clients_count():
    for _ in range(5):
        ratelimit.allow("busy", bucket="attack", limit=5, now=100)
    for i in range(ratelimit._SWEEP_EVERY):
        ratelimit.allow(f"other-{i}", bucket="attack", limit=5, now=120)
    assert ratelimit.allow("busy", bucket="attack", limit=5, now=130) is False
