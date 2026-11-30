"""Arena games (server async/ladder.js) in the online client, without a server.

    python -m tests.test_online_arena
"""
from __future__ import annotations

import logging
import sys
import traceback
from types import SimpleNamespace

from hochciv_ki.online.client import Manager, Rundenspiele, SETUP, is_arena
from hochciv_ki.online.limits import Limits

ARENA = {"id": "A1", "joinCode": "ARENA001", "status": "placement", "isHost": True, "round": 0,
         "config": {"mapKey": "plaettchen", "playerCount": 2, "kiCount": 0, "civMode": "random",
                    "isPublic": True, "arena": True, "arenaLadder": True},
         "seats": [{"name": "bot", "userId": "1"}, {"name": "Rival", "userId": "2"}]}


def rs(mine, settings=None):
    r = Rundenspiele.__new__(Rundenspiele)
    r.mine, r.arena_seen = list(mine), set()
    r.acc = SimpleNamespace(name="bot", limits=Limits())
    r.log = logging.getLogger("test")
    r.mgr = SimpleNamespace(settings=settings or {})
    return r


def test_arena_is_recognised():
    assert is_arena(ARENA)
    assert not is_arena({"config": {"mapKey": "plaettchen"}})
    assert not is_arena({})


def test_an_arena_game_is_not_hosted_by_the_bot():
    setup = dict(SETUP, id="async1", kind="async", mapKey="plaettchen", count=1, playerCount=2)
    r = rs([ARENA], {"host": {"setups": [setup]}})
    assert [(x["id"], n) for x, n in r.missing_hosted()] == [("async1", 1)]


def test_an_arena_game_is_logged_once():
    r = rs([ARENA])
    seen = []
    r.log = SimpleNamespace(info=lambda *a: seen.append(a))
    r.note_arena()
    r.note_arena()
    assert len(seen) == 1 and "Rival" in seen[0]


def test_an_arena_game_is_not_left():
    m = Manager.__new__(Manager)
    m.rs = SimpleNamespace(mine=[ARENA], command=lambda *a: (_ for _ in ()).throw(AssertionError("left")))
    try:
        m.leave("async", "A1")
        raise AssertionError("no error")
    except ValueError as e:
        assert "resigned" in str(e)


def test_the_arena_switch():
    sent = []

    def post(path, json=None):
        sent.append((path, json))
        return SimpleNamespace(status_code=200, ok=True, headers={"content-type": "application/json"},
                               json=lambda: {"arenaLadderOptIn": json["arenaLadderOptIn"]})
    m = Manager.__new__(Manager)
    m.acc = SimpleNamespace(is_bot=True, arena=False, post=post)
    assert m.set_arena(True) is True and m.acc.arena is True
    assert sent == [("/api/auth/bot/arena", {"arenaLadderOptIn": True})]
    # a server without the switch: say where to opt in instead
    m.acc.post = lambda *a, **kw: SimpleNamespace(status_code=404, ok=False, headers={}, json=dict)
    try:
        m.set_arena(False)
        raise AssertionError("no error")
    except ValueError as e:
        assert "website" in str(e) and m.acc.arena is True
    m.acc.is_bot = False
    try:
        m.set_arena(True)
        raise AssertionError("no error")
    except ValueError:
        pass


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
    sys.exit(0 if main() else 1)
