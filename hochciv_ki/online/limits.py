"""The server's limits per account, seen from the bot (multiplayer-server utils/account-limits.js,
docs/bots/writing-a-bot.md "Limits per account"). The server delays a call for up to 2 s when a
bucket is empty, else refuses it (REST 429 / socket ack {error, code, retryAfter}). Every refusal
is a strike; 30 strikes (fading one per 20 s) suspend a bot for an hour: no login, its sessions
end and its sockets are closed. So the bot keeps its own buckets a little below the server's
and waits instead of being refused:

    moves (async:action/place/draft/civdraft)  5/s, burst 30          -> 4/s, burst 25
    engine time of its moves (KI turns too)    10 s per minute, 30 s  -> estimated, wait while < 1 s
    game list GET /api/async                   6/min, a 304 is free   -> 4/min, burst 4, ETag
    other Rundenspiel calls (REST + async:*)   30/min                 -> 24/min, burst 24
    chat (chat:send, async:chat)               1 per 10 s             -> 1 per 11 s
    sockets at once                            3                      -> 3, a closed one counts 3 s more

This file is the same in hochciv_ki/online/ and hardcoded/online/.
"""
from __future__ import annotations

import collections
import threading
import time

SOCKETS = {"bot": 3, "user": 5, "guest": 20}   # sockets at once (a guest has no account limit)
SOCKET_GRACE = 3.0                # seconds until the server has seen a closed socket go
MOVES = frozenset(("async:action", "async:place", "async:draft", "async:civdraft"))
CHATS = frozenset(("async:chat", "chat:send"))
CODES = frozenset(("rate_limited", "engine_budget", "too_many_sockets", "suspended", "too_many_games"))


class LimitError(RuntimeError):
    """A refusal by a limit (or one the bot avoided itself). `code`: rate_limited,
    engine_budget, too_many_sockets, suspended, too_many_games; `retry_after` in seconds."""

    def __init__(self, msg, code, retry_after=None):
        super().__init__(msg)
        self.code = code
        self.retry_after = retry_after


def refusal(body, status=None):
    """A LimitError for a server answer (REST json or socket ack), or None."""
    if not isinstance(body, dict):
        return None
    code = body.get("code")
    if code not in CODES and status == 429:
        code = "rate_limited"
    if code not in CODES:
        return None
    try:
        retry = float(body.get("retryAfter")) if body.get("retryAfter") is not None else None
    except (TypeError, ValueError):
        retry = None
    return LimitError(str(body.get("error") or code), code, retry)


class Bucket:
    """A token bucket. `take` waits for a token; `delay` says how long that would be."""

    def __init__(self, rate, burst, need=1.0):
        self.rate, self.burst, self.need = float(rate), float(burst), float(need)
        self.tokens, self.at = float(burst), time.monotonic()
        self.lock = threading.Lock()

    def _fill(self):
        now = time.monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.at) * self.rate)
        self.at = now

    def delay(self):
        with self.lock:
            self._fill()
            return max(0.0, (self.need - self.tokens) / self.rate)

    def take(self, n=1.0, max_wait=None):
        """Take `n` tokens, waiting until there are enough. False (nothing taken) if that
        would be longer than `max_wait` seconds."""
        while True:
            with self.lock:
                self._fill()
                if self.tokens >= self.need:
                    self.tokens -= n
                    return True
                wait = (self.need - self.tokens) / self.rate
            if max_wait is not None and wait > max_wait:
                return False
            time.sleep(min(wait, 5.0))

    def spend(self, n):
        """Use `n` tokens after the fact (may go below zero: later takes wait)."""
        with self.lock:
            self._fill()
            self.tokens -= n

    def give(self, n=1.0):
        with self.lock:
            self._fill()
            self.tokens = min(self.burst, self.tokens + n)

    def block(self, seconds):
        """The server says: nothing for `seconds`."""
        with self.lock:
            self._fill()
            self.tokens = min(self.tokens, self.need - max(0.0, seconds) * self.rate)


class Limits:
    """The buckets, the socket count and the suspension of one account (shared by all its
    connections). `log` gets a line for every refusal the server sent."""

    def __init__(self, log=None):
        self.log = log
        self.moves = Bucket(4.0, 25)
        self.engine = Bucket(10 / 60, 30)
        self.list = Bucket(4 / 60, 4)
        self.calls = Bucket(24 / 60, 24)
        self.chat = Bucket(1 / 11, 1)
        self.chat.tokens = 0.0           # the server may still count a chat from before a restart
        self.lock = threading.Lock()
        self.suspended_until = 0.0       # time.time()
        self.max_sockets = SOCKETS["bot"]          # set by Account.login
        self.sockets_open = 0
        self.sockets_closed = collections.deque()   # monotonic times of recent closes
        self.sockets_blocked_until = 0.0            # monotonic
        self.rtt = None                  # shortest round trip of a move: the network part
        self.refusals = collections.Counter()

    # ------------------------------------------------------------ suspension
    def suspended_for(self):
        return max(0.0, self.suspended_until - time.time())

    def suspend(self, seconds):
        seconds = max(60.0, float(seconds or 3600))
        with self.lock:
            self.suspended_until = max(self.suspended_until, time.time() + seconds)
        if self.log:
            self.log.error("bot suspended by the server for %d min: waiting, no requests until then",
                           round(seconds / 60))

    def check(self):
        """Raise LimitError while the account is suspended (nothing is sent then)."""
        left = self.suspended_for()
        if left > 0:
            raise LimitError(f"suspended for {round(left)} s", "suspended", left)

    # ------------------------------------------------------------ refusals
    def note(self, err: LimitError, event=None):
        """A refusal by the server: remember what it tells us."""
        self.refusals[err.code] += 1
        if self.log:
            self.log.warning("limit %s%s: %s (retry after %s s)", err.code, f" on {event}" if event else "",
                             err, err.retry_after)
        retry = err.retry_after or 0
        if err.code == "suspended":
            self.suspend(retry or 3600)
        elif err.code == "engine_budget":
            self.engine.block(retry)
        elif err.code == "too_many_sockets":
            with self.lock:
                self.sockets_blocked_until = max(self.sockets_blocked_until, time.monotonic() + (retry or 10))
        elif err.code == "rate_limited" and event:
            bucket = self.bucket_of(event)
            if bucket:
                bucket.block(retry or 1)

    # ------------------------------------------------------------ calls
    def bucket_of(self, event):
        """The bucket of a socket event or REST path ('GET /api/async' is the list)."""
        if event in MOVES:
            return self.moves
        if event in CHATS:
            return self.chat
        if event == "GET /api/async":
            return self.list
        if event.startswith("async:") or "/api/async" in event:
            return self.calls
        return None

    def before(self, event, max_wait=None):
        """Wait for the tokens of `event` (and, for a move, until the engine budget is back).
        False if that would take longer than `max_wait`."""
        self.check()
        if event in MOVES:
            wait = self.engine.delay()
            if max_wait is not None and wait > max_wait:
                return False
            if wait > 0:
                if wait > 5 and self.log:
                    self.log.info("engine budget used up: waiting %d s", round(wait))
                time.sleep(wait)
        bucket = self.bucket_of(event)
        return bucket.take(max_wait=max_wait) if bucket else True

    def after_move(self, seconds):
        """A move took `seconds` from sending to its ack: what is beyond the network round trip
        was engine time (the KI turns it set off included) and comes off the budget."""
        if self.rtt is None or seconds < self.rtt:
            self.rtt = seconds
        else:
            self.rtt = min(seconds, self.rtt * 1.01 + 0.001)   # creeps up: a better route counts again
        self.engine.spend(max(0.0, seconds - self.rtt))

    # ------------------------------------------------------------ sockets
    def socket_room(self):
        """Sockets that may be opened now."""
        with self.lock:
            now = time.monotonic()
            while self.sockets_closed and now - self.sockets_closed[0] > SOCKET_GRACE:
                self.sockets_closed.popleft()
            if now < self.sockets_blocked_until:
                return 0
            return self.max_sockets - self.sockets_open - len(self.sockets_closed)

    def open_socket(self, timeout=30.0):
        """Take a socket slot, waiting up to `timeout` s. LimitError if none got free."""
        deadline = time.monotonic() + timeout
        while True:
            self.check()
            with self.lock:
                now = time.monotonic()
                while self.sockets_closed and now - self.sockets_closed[0] > SOCKET_GRACE:
                    self.sockets_closed.popleft()
                if now >= self.sockets_blocked_until and self.sockets_open + len(self.sockets_closed) < self.max_sockets:
                    self.sockets_open += 1
                    return
            if time.monotonic() >= deadline:
                raise LimitError(f"no socket free ({self.max_sockets} per account)", "too_many_sockets", 10)
            time.sleep(0.5)

    def close_socket(self):
        with self.lock:
            self.sockets_open = max(0, self.sockets_open - 1)
            self.sockets_closed.append(time.monotonic())
