from fastapi.testclient import TestClient

from app.main import app
from app.routes.rate_limit import SlidingWindowRateLimiter
from app.services import translator

client = TestClient(app)
PAYLOAD = {"text": "Hello", "source_language": "en", "target_language": "fr"}


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_allows_limit_then_blocks_with_retry_after():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60, clock=clock)
    assert [limiter.hit("a") for _ in range(3)] == [None, None, None]
    clock.now = 10
    assert limiter.hit("a") == 50  # oldest request leaves the window at t=60


def test_window_slides():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60, clock=clock)
    limiter.hit("a")
    clock.now = 30
    limiter.hit("a")
    clock.now = 60  # first request has left the window
    assert limiter.hit("a") is None
    assert limiter.hit("a") is not None


def test_clients_are_counted_separately():
    limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=60, clock=FakeClock())
    assert limiter.hit("a") is None
    assert limiter.hit("b") is None
    assert limiter.hit("a") is not None


def test_idle_clients_are_forgotten():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=10, clock=clock, max_clients=2)
    limiter.hit("a")
    limiter.hit("b")
    clock.now = 20
    limiter.hit("c")  # over max_clients: idle "a" and "b" are dropped
    assert set(limiter._hits) == {"c"}


def test_endpoint_returns_429_with_retry_after(configure, monkeypatch):
    configure(rate_limit_enabled="true", rate_limit_requests=2, rate_limit_window_seconds=30)
    monkeypatch.setattr(translator, "_run_model", lambda pair, sentences: ["Bonjour"])

    assert client.post("/api/translate", json=PAYLOAD).status_code == 200
    assert client.post("/api/translate", json=PAYLOAD).status_code == 200
    blocked = client.post("/api/translate", json=PAYLOAD)

    assert blocked.status_code == 429
    retry_after = int(blocked.headers["Retry-After"])
    assert 1 <= retry_after <= 30
    assert blocked.json()["detail"] == f"Too many requests. Please try again in {retry_after} seconds."


def test_disabled_rate_limit_never_blocks(configure, monkeypatch):
    configure(rate_limit_enabled="false", rate_limit_requests=1)
    monkeypatch.setattr(translator, "_run_model", lambda pair, sentences: ["Bonjour"])
    for _ in range(5):
        assert client.post("/api/translate", json=PAYLOAD).status_code == 200


def test_other_endpoints_are_not_rate_limited(configure):
    configure(rate_limit_enabled="true", rate_limit_requests=1)
    for _ in range(5):
        assert client.get("/api/languages").status_code == 200
        assert client.get("/health").status_code == 200


def test_browser_can_read_retry_after_header(configure, monkeypatch):
    # Retry-After is not CORS-safelisted, so it must be exposed explicitly.
    configure(rate_limit_enabled="true", rate_limit_requests=1)
    monkeypatch.setattr(translator, "_run_model", lambda pair, sentences: ["Bonjour"])
    headers = {"Origin": "http://localhost:5173"}
    client.post("/api/translate", json=PAYLOAD, headers=headers)
    blocked = client.post("/api/translate", json=PAYLOAD, headers=headers)
    assert blocked.status_code == 429
    exposed = blocked.headers["access-control-expose-headers"].lower()
    assert "retry-after" in exposed
