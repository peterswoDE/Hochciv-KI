"""The online client within the server's limits per account (multiplayer-server
utils/account-limits.js), without a server.

    python -m tests.test_online_limits
"""
from __future__ import annotations

import logging
import sys
import time
import traceback
from types import SimpleNamespace

from hochciv_ki.online import limits as lm
from hochciv_ki.online.client import Account, Conn, LiveGame, Manager
from hochciv_ki.online.limits import Bucket, LimitError, Limits, refusal


def test_refusals_are_recognised():
    e = refusal({"error": "zu schnell", "code": "rate_limited", "retryAfter": 3})
    assert e.code == "rate_limited" and e.retry_after == 3.0
    assert refusal({"error": "x"}, 429).code == "rate_limited"
    assert refusal({"error": "Feld besetzt"}) is None
    assert refusal({"error": "x", "code": "suspended", "retryAfter": "3600"}).retry_after == 3600.0
    assert refusal("nope") is None


def test_bucket_waits_instead_of_running_dry():
    b = Bucket(1, 2)
    assert b.take() and b.take()
    assert b.delay() > 0.5
    assert b.take(max_wait=0.1) is False      # would wait about a second
    b.block(10)
    assert b.delay() > 9


def test_suspension_stops_every_request():
    acc = Account("http://x", token="t")
    sent = []
    acc.http = SimpleNamespace(request=lambda *a, **kw: sent.append(a))
    acc.limits.note(LimitError("gesperrt", "suspended", 3600))
    for call in (lambda: acc.get("/api/auth/me"), acc.login, acc.ensure_login):
        try:
            call()
            raise AssertionError("no LimitError")
        except LimitError as e:
            assert e.code == "suspended"
    assert not sent


def test_rest_refusal_becomes_a_limit_error():
    acc = Account("http://x", token="t")
    r = SimpleNamespace(status_code=403, headers={}, json=lambda: {"error": "gesperrt", "code": "suspended",
                                                                   "retryAfter": 120})
    acc.http = SimpleNamespace(request=lambda *a, **kw: r)
    try:
        acc.post("/api/auth/bot")
        raise AssertionError("no LimitError")
    except LimitError as e:
        assert e.code == "suspended"
    assert 60 < acc.limits.suspended_for() <= 120
    # a 429 without a code: the Retry-After header
    acc = Account("http://x", token="t")
    r = SimpleNamespace(status_code=429, headers={"Retry-After": "7"}, json=lambda: {"error": "zu viele"})
    acc.http = SimpleNamespace(request=lambda *a, **kw: r)
    try:
        acc.get("/api/async/abc")
        raise AssertionError("no LimitError")
    except LimitError as e:
        assert e.code == "rate_limited" and e.retry_after == 7.0
    assert acc.limits.calls.delay() > 6


def test_socket_slots():
    lim = Limits()
    for _ in range(lim.max_sockets):
        lim.open_socket(0)
    try:
        lim.open_socket(0)
        raise AssertionError("a fourth socket")
    except LimitError as e:
        assert e.code == "too_many_sockets"
    lim.close_socket()
    assert lim.socket_room() == 0             # the server still counts a closed one for a moment
    lim.sockets_closed[0] -= lm.SOCKET_GRACE + 1
    assert lim.socket_room() == 1
    lim.note(LimitError("zu viele", "too_many_sockets", 10))
    assert lim.socket_room() == 0


class Sock:
    def __init__(self, answers):
        self.answers, self.connected, self.sent = list(answers), True, []

    def call(self, event, data, timeout=30):
        self.sent.append(event)
        return self.answers.pop(0)


def conn(*answers):
    c = Conn(SimpleNamespace(acc=SimpleNamespace(limits=Limits()), brain=None), "test")
    c.sio = Sock(answers)
    return c


def test_a_rate_limited_move_is_sent_again():
    c = conn({"error": "zu schnell", "code": "rate_limited", "retryAfter": 0.01}, {"ok": True})
    assert c.call("async:action", {}) == {"ok": True}
    assert c.sio.sent == ["async:action", "async:action"]


def test_other_refusals_are_raised():
    c = conn({"error": "Feld besetzt"})
    try:
        c.call("async:action", {})
        raise AssertionError("no error")
    except LimitError:
        raise AssertionError("a refused move is no limit")
    except RuntimeError:
        pass
    c = conn({"error": "gesperrt", "code": "suspended", "retryAfter": 3600})
    try:
        c.call("async:action", {})
        raise AssertionError("no error")
    except LimitError as e:
        assert e.code == "suspended"
    try:                                       # nothing more is sent while suspended
        c.call("async:open", {})
        raise AssertionError("sent while suspended")
    except LimitError:
        assert c.sio.sent == ["async:action"]


def test_a_limit_is_no_rejected_move():
    refused = []
    brain = SimpleNamespace(next_actions=lambda *a: ("tech:a", [("research", {})]),
                            refuse=lambda *a: refused.append(a), version=None)
    c = conn()

    def send(typ, params):
        raise LimitError("zu schnell", "rate_limited", 1)
    assert c.play_turn({"cur": 0}, 0, "g", send, lambda: None, brain) is False
    assert not refused


def mgr(**kw):
    acc = SimpleNamespace(limits=Limits(), is_bot=True, name="bot", post=None)
    m = SimpleNamespace(acc=acc, brain=None, refused={}, settings={"join": {}, "greeting": ""}, **kw)
    m.refuse = lambda sid, minutes=30: m.refused.__setitem__(sid, minutes)
    return m


def answer(status, body):
    return SimpleNamespace(status_code=status, ok=status < 400, headers={"content-type": "application/json"},
                           json=lambda: body)


def test_a_refused_lobby_is_not_joined_again():
    m = mgr()
    m.acc.post = lambda *a, **kw: answer(403, {"error": "Der Host hat dich aus dieser Lobby entfernt."})
    g = LiveGame(m, lobby={"id": "L1", "joinCode": "ABC", "password": "p"})
    try:
        g.join()
        raise AssertionError("joined")
    except RuntimeError:
        pass
    assert "L1" in m.refused
    # "too many games" is the owner's bots: the lobby itself is fine
    m = mgr()
    m.acc.post = lambda *a, **kw: answer(400, {"error": "Die Bots dieses Besitzers …", "code": "too_many_games"})
    g = LiveGame(m, lobby={"id": "L2", "joinCode": "ABC", "password": "p"})
    try:
        g.join()
        raise AssertionError("joined")
    except LimitError as e:
        assert e.code == "too_many_games"
    assert "L2" not in m.refused


def test_live_games_keep_within_the_sockets():
    m = Manager.__new__(Manager)
    m.acc = SimpleNamespace(limits=Limits())
    m.rs = object()
    m.mm = SimpleNamespace(wanted=lambda: True)
    assert m.live_room([]) == 1
    assert m.live_room([object()]) == 0
    m.mm = SimpleNamespace(wanted=lambda: False)      # a match game runs: no queue socket
    assert m.live_room([object()]) == 1
    # a lobby the host's bot filter keeps us out of is never tried
    m.settings = {"join": {"maps": ["original"], "max_empires": 4}}
    m.refused, m.active = {}, lambda: []
    m.acc.is_bot = True
    s = {"status": "lobby", "playersCount": 1, "maxPlayers": 2, "mapKey": "0", "playerBots": True,
         "playerBotsForYou": False}
    assert m.lobby_fit(s) == ("bot filter", True)


def main():
    logging.basicConfig(level=logging.ERROR)
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    ok = 0
    for name, fn in tests:
        try:
            fn()
            ok += 1
            print("ok   ", name)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print("FAIL ", name)
    print(f"{ok} of {len(tests)} passed")
    return ok == len(tests)


if __name__ == "__main__":
    t0 = time.time()
    sys.exit(0 if main() else 1)
