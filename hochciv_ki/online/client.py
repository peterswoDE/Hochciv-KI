"""Online client: plays live games and Rundenspiele on a HochCiv multiplayer server, steered
from a small local control panel (panel.py).

    python -m hochciv_ki.online.client --config online.env --agent ckpt:checkpoints/v1.pt
    -> control panel on http://127.0.0.1:8765

online.env (git-ignored, KEY=VALUE):
    HOCHCIV_URL=https://hochciv.de
    HOCHCIV_TOKEN=hcbot_...        # bot account (account page, tab "Meine Bots")
or, for a regular account (only where bot accounts don't exist yet):
    HOCHCIV_USER=...
    HOCHCIV_PASSWORD=...

A bot account plays as a player-bot (multiplayer-server docs/reference/bot-accounts.md): it
only joins lobbies and Rundenspiele whose host allows player-bots and that have room for one,
and plays under its account name.

What it does is set in the panel (saved in runs/online-settings.json); the switches work
together:
  * join  – join public lobbies (up to N live games at once) and open Rundenspiele (up to M)
            that match the join filters (maps, empires, KI seats, ranked, turn timer, bot hosts)
  * host  – a list of setups (live lobby or Rundenspiel, map, empires, KI, ...), each kept
            open/running so many times
  * match – ranked matchmaking (bot accounts only: humans opt in to play bots), one game at
            a time, back in the queue after every game
  * games picked in the panel's game list are joined whatever the filters say
The bot always plays every game it is in: every mode (wonders, events, marathon with its
ability draft) with up to 8 empires; the join filters choose which of them it joins on its own.
It plays on the engine version the server runs (APP_VERSION of its js/data.js, checked again
every few minutes, so a deploy switches it over), joins no new Rundenspiele of an older engine,
but finishes those it is in, each on the rules it was started on (Brain.on).

Every move is computed by the local bridge worker on the server's state: the candidate the
agent picks is recorded as engine calls and sent as `action { type, params }`. Each live game
has its own socket (the server binds a socket to one game); Rundenspiele share one socket and
matchmaking has one while it queues. All of them share one Brain.

The server limits every account (limits.py has the numbers): moves, engine time, calls, chat,
sockets (a bot has 3) and games per owner. Every refusal is a strike; 30 of them suspend the
bot for an hour. So the client keeps below the limits instead of being refused: all requests
of the account wait for its own buckets (Limits), a live game takes its seat (REST) before it
opens a socket and only while a socket is free, a lobby that refused the bot is not tried again,
the game list is cached (ETag), and a refusal by a limit is waited out (retryAfter), never
counted as a rejected move. While suspended nothing is sent; then it logs in again. A socket is
opened only on a live login session (else the server takes it for a guest's).

The arena (server async/ladder.js): the server pairs bot accounts whose owner opted them in
(website: Meine Bots -> An der Arena für Rundenspiele teilnehmen) while the bot asked for its
game list in the last five minutes, which the Rundenspiele poll does every minute. An arena
game is a Rundenspiel for two on the tile map that both bots are seated in from the start; it
is played like any other, but counts neither as joined (max_async) nor as hosted (setups), and
it can only be resigned, not left.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import logging
import os
import queue
import re
import secrets
import threading
import time
from pathlib import Path

import requests
import socketio

from ..bridge import Bridge
from ..env import decode_obs
from ..eval import agent_factory
from . import civpick
from .limits import MOVES, SOCKETS, LimitError, Limits, refusal
from .positions import Positions

log = logging.getLogger("hochciv-ki")

GREETING = "Hallo! Ich bin HochCiv-KI, ein neuronales Netz (Bot). Viel Spaß!"
MAX_PLAYERS = 8
# map keys of live lobbies and Rundenspiele -> the map groups in the settings
MAP_GROUPS = {"0": "original", "1": "original", "original": "original",
              "random": "tiles", "plaettchen": "tiles", "eigene": "custom", "marathon": "marathon"}
HOST_MAPS = {"live": ("random", "0", "marathon"), "async": ("plaettchen", "0", "marathon")}
EVENT_MODES = ("off", "easy", "hard")
TURN_TIMES = (0, 60, 120, 180, 300, 600)
KI_LEVELS = ("leicht", "mittel", "schwer")
MAX_SETUPS = 12

SETUP = {"kind": "live", "count": 1, "mapKey": "random", "playerCount": 2, "kiCount": 0, "difficulty": "schwer",
         "turnTime": 180, "randomCivs": False, "civMode": "random", "isPublic": True, "playerBotLimit": None,
         "ranked": False, "wonders": False, "events": "off", "expCivs": False}
DEFAULTS = {
    "version": 2,
    "join": {
        "on": False,
        "live": True, "max_live": 1,         # live games joined at once
        "async": True, "max_async": 5,       # Rundenspiele joined at once
        "maps": ["tiles", "original", "custom", "marathon"],
        "min_empires": 2, "max_empires": MAX_PLAYERS,
        "ki": True,                          # games with KI seats
        "ranked": "any",                     # any | ranked | unranked
        "timer": False,                      # live: only lobbies with a turn timer
        "bot_hosts": True,                   # games hosted by other bots
        "wonders": True,                     # games with wonders
        "events": list(EVENT_MODES),         # event modes joined: off, easy, hard
        "exp_civs": True,                    # games with the experimental nations (v111+)
    },
    "host": {
        "on": False,
        "setups": [dict(SETUP, id="live1"), dict(SETUP, id="async1", kind="async", mapKey="plaettchen", count=0)],
        "start_after": 5,                    # live: start after so many minutes ...
        "min_players": 2,                    # ... with at least so many players
    },
    "match": False,                          # ranked matchmaking (bot accounts)
    "greeting": GREETING,
}


def read_env(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def fingerprint(state) -> int:
    """Changes with every applied action (resources, positions, logs, ...)."""
    return hash(json.dumps(state, sort_keys=True))


def is_arena(game: dict) -> bool:
    """A game of the arena (server async/ladder.js): the server seats two bots, nobody joins it."""
    cfg = game.get("config") or {}
    return bool(cfg.get("arena") or cfg.get("arenaLadder"))


def is_marathon(cfg: dict) -> bool:
    return bool(cfg.get("marathon") or cfg.get("mapKey") == "marathon" or (cfg.get("customMap") or {}).get("marathon"))


def event_mode(cfg: dict) -> str:
    return (cfg.get("eventMode") or "hard") if cfg.get("events") else "off"


def winners_of(over: dict | None, S: dict | None, me) -> dict | None:
    """Who won a finished game: the engine's S.over names the winning seats (indexes into
    S.players, as yourIndex). Humans and player-bots keep their name in the state, KI seats
    show their nation. None if the game didn't end with a result (left, kicked)."""
    over = over or {}
    ws = over.get("winners") or ([over["winner"]] if over.get("winner") is not None else [])
    if not ws:
        return None
    pl = (S or {}).get("players") or []

    def name(i):
        if not 0 <= i < len(pl):
            return f"seat {i + 1}"
        p = pl[i]
        return p.get("name") or ("KI " + str(p.get("civ") or "").capitalize()).strip()
    return {"winners": [name(i) for i in ws], "won": me in ws, "shared": len(ws) > 1}


def mode_label(cfg: dict) -> str:
    """Short text of the game options for the panel."""
    bits = []
    if is_marathon(cfg) and cfg.get("mapKey") != "marathon":
        bits.append("marathon rules")
    if cfg.get("wonders"):
        bits.append("wonders")
    if event_mode(cfg) != "off":
        bits.append("events " + event_mode(cfg))
    return ", ".join(bits)


def config_ok(cfg: dict, n_players=None, max_empires=MAX_PLAYERS) -> str | None:
    """Why a game configuration is outside what the AI plays (None = fine). Since v2 it plays
    every mode (wonders, events, marathon) with up to 8 empires."""
    if str(cfg.get("mapKey")) not in MAP_GROUPS and cfg.get("mapKey") is not None:
        return f"map {cfg.get('mapKey')}"
    n = n_players or cfg.get("playerCount") or cfg.get("humanCount")
    if n and n > max_empires:
        return f"{n} empires"
    return None


def join_filter(j: dict, cfg: dict, empires=None, ki=None, host_is_bot=False, live=True) -> str | None:
    """Why a game doesn't match the join filters of the settings (None = it does). Only for
    joining on its own: a game picked in the panel just has to be playable (config_ok)."""
    if MAP_GROUPS.get(str(cfg.get("mapKey"))) not in j["maps"]:
        return f"map {cfg.get('mapKey')}"
    if is_marathon(cfg) and "marathon" not in j["maps"]:
        return "marathon rules"
    if cfg.get("wonders") and not j["wonders"]:
        return "wonders"
    if cfg.get("expCivs") and not j.get("exp_civs", True):
        return "experimental nations"
    if event_mode(cfg) not in j["events"]:
        return "no events" if event_mode(cfg) == "off" else f"events {event_mode(cfg)}"
    n = empires or cfg.get("playerCount")
    if n and not j["min_empires"] <= n <= j["max_empires"]:
        return f"{n} empires"
    if ki is None:
        ki = cfg.get("kiCount") or 0
    if ki and not j["ki"]:
        return "KI seats"
    if j["ranked"] != "any" and bool(cfg.get("ranked")) != (j["ranked"] == "ranked"):
        return "ranked" if cfg.get("ranked") else "unranked"
    if live and j["timer"] and not cfg.get("turnTime"):
        return "no turn timer"
    if host_is_bot and not j["bot_hosts"]:
        return "hosted by a bot"
    return None


def _num(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


def host_empires(map_key):
    """Empires a hosted game may have on this map (as mapLimits in the engine)."""
    if map_key == "marathon":
        return 4, 4
    if map_key == "0":
        return 2, 4
    return 2, MAX_PLAYERS


def host_options(setup: dict) -> dict:
    """The game options of a host setup in the server's config fields."""
    ev = setup.get("events", "off")
    return {"wonders": bool(setup.get("wonders")), "events": ev != "off", "eventMode": ev if ev != "off" else "hard",
            "expCivs": exp_civs_on(setup)}


def exp_civs_on(cfg: dict) -> bool:
    """Whether a config plays with the experimental nations (v111+), as the server decides
    (utils/civdraft.js expCivsOn): switched on, tile or custom map, no marathon, not ranked."""
    free = str(cfg.get("mapKey")) in ("plaettchen", "random", "eigene")
    return bool(cfg.get("expCivs")) and free and not is_marathon(cfg) and not cfg.get("ranked")


def clean_setup(raw: dict, old: dict | None = None) -> dict:
    s = dict(SETUP, **(old or {}))
    s["id"] = str(raw.get("id") or s.get("id") or secrets.token_hex(3))[:12]
    if raw.get("kind") in HOST_MAPS:
        s["kind"] = raw["kind"]
    if raw.get("mapKey") in HOST_MAPS[s["kind"]]:
        s["mapKey"] = raw["mapKey"]
    if s["mapKey"] not in HOST_MAPS[s["kind"]]:
        s["mapKey"] = HOST_MAPS[s["kind"]][0]
    s["count"] = _num(raw.get("count", s["count"]), 0, 30 if s["kind"] == "async" else 8, s["count"])
    lo, hi = host_empires(s["mapKey"])
    s["playerCount"] = _num(raw.get("playerCount", s["playerCount"]), lo, hi, s["playerCount"])
    s["playerCount"] = max(lo, min(hi, s["playerCount"]))
    s["kiCount"] = min(_num(raw.get("kiCount", s["kiCount"]), 0, MAX_PLAYERS, 0), s["playerCount"] - 2)  # two humans
    if "wonders" in raw:
        s["wonders"] = bool(raw["wonders"])
    if "expCivs" in raw:
        s["expCivs"] = bool(raw["expCivs"])
    if raw.get("events") in EVENT_MODES:
        s["events"] = raw["events"]
    if raw.get("difficulty") in KI_LEVELS:
        s["difficulty"] = raw["difficulty"]
    if _num(raw.get("turnTime"), 0, 600, -1) in TURN_TIMES:
        s["turnTime"] = int(raw["turnTime"])
    if raw.get("civMode") in ("random", "fixed"):
        s["civMode"] = raw["civMode"]
    for k in ("randomCivs", "isPublic", "ranked"):
        if k in raw:
            s[k] = bool(raw[k])
    if s["ranked"]:
        s["difficulty"] = KI_LEVELS[-1]      # ranked: the KI plays on the hardest level (as the server does)
    if "playerBotLimit" in raw:
        v = raw["playerBotLimit"]
        s["playerBotLimit"] = None if v in (None, "", 0, "0") else _num(v, 1, 8, None)
    return s


def clean_settings(raw: dict, old: dict | None = None) -> dict:
    """Merge `raw` over `old` (or the defaults) and keep every value in range. `raw` may be
    partial; a given `host.setups` replaces the whole list."""
    s = json.loads(json.dumps(DEFAULTS))
    if old and old.get("version") == DEFAULTS["version"]:
        # settings saved before a key existed keep the key's default
        old = json.loads(json.dumps(old))
        s["join"].update(old.get("join") or {})
        s["host"].update(old.get("host") or {})
        s["host"]["setups"] = [clean_setup({}, x) for x in s["host"]["setups"]]
        s.update({k: v for k, v in old.items() if k not in ("join", "host")})
    raw = raw or {}
    j, rj = s["join"], raw.get("join") or {}
    for k in ("on", "live", "async", "ki", "timer", "bot_hosts", "wonders", "exp_civs"):
        if k in rj:
            j[k] = bool(rj[k])
    if isinstance(rj.get("events"), list):
        j["events"] = [m for m in EVENT_MODES if m in rj["events"]]
    j["max_live"] = _num(rj.get("max_live", j["max_live"]), 0, 8, j["max_live"])
    j["max_async"] = _num(rj.get("max_async", j["max_async"]), 0, 30, j["max_async"])
    j["min_empires"] = _num(rj.get("min_empires", j["min_empires"]), 2, MAX_PLAYERS, j["min_empires"])
    j["max_empires"] = _num(rj.get("max_empires", j["max_empires"]), j["min_empires"], MAX_PLAYERS, j["max_empires"])
    if isinstance(rj.get("maps"), list):
        j["maps"] = [m for m in DEFAULTS["join"]["maps"] if m in rj["maps"]]
    if rj.get("ranked") in ("any", "ranked", "unranked"):
        j["ranked"] = rj["ranked"]
    h, rh = s["host"], raw.get("host") or {}
    if "on" in rh:
        h["on"] = bool(rh["on"])
    h["start_after"] = _num(rh.get("start_after", h["start_after"]), 0, 120, h["start_after"])
    h["min_players"] = _num(rh.get("min_players", h["min_players"]), 2, MAX_PLAYERS, h["min_players"])
    if isinstance(rh.get("setups"), list):
        olds = {x["id"]: x for x in h["setups"]}
        h["setups"] = [clean_setup(x, olds.get(x.get("id"))) for x in rh["setups"][:MAX_SETUPS] if isinstance(x, dict)]
    if "match" in raw:
        s["match"] = bool(raw["match"])
    if isinstance(raw.get("greeting"), str):
        s["greeting"] = raw["greeting"].strip()[:300]
    return s


def setup_key(cfg: dict):
    """What tells hosted Rundenspiele of one setup apart from those of another."""
    n = cfg.get("playerCount")
    humans = cfg.get("humanCount") if cfg.get("humanCount") is not None else n - (cfg.get("kiCount") or 0)
    # a setup stores events as "off" / "easy" / "hard", the server's config as events + eventMode
    ev = cfg.get("events") if isinstance(cfg.get("events"), str) else event_mode(cfg)
    return str(cfg.get("mapKey")), n, humans, bool(cfg.get("ranked")), bool(cfg.get("wonders")), ev, exp_civs_on(cfg)


class Tagged(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return f"[{self.extra['tag']}] {msg}", kwargs


SEARCH_BUDGET = 15.0      # seconds of search per turn (search: agents)
KI_ROOT = Path(__file__).resolve().parents[2]


def server_version(url):
    """The engine version the server at `url` runs (APP_VERSION in its js/data.js), None if it
    can't be read."""
    try:
        r = requests.get(url.rstrip("/") + "/js/data.js", timeout=20)
        r.raise_for_status()
    except requests.RequestException as e:
        log.warning("engine version of %s unknown: %s", url, e)
        return None
    m = re.search(r"APP_VERSION\s*=\s*'([^']+)'", r.text)
    return m.group(1) if m else None


def engine_dir_of(version):
    """The local copy of engine `version`: the folders the server keeps it in, or a frozen copy."""
    server = KI_ROOT.parent / "multiplayer-server"
    for d in (server / f"HochCiv-{version}" / "js", server / "HochCiv" / "js", KI_ROOT / "runs" / "engines" / version):
        data = d / "data.js"
        if data.exists() and f"APP_VERSION = '{version}'" in data.read_text(encoding="utf-8"):
            return d
    raise RuntimeError(f"no local copy of engine {version}")


class Brain:
    """The local engine copy plus the agent. One turn = repeated (load, observe, act). Shared by
    all games: one decision at a time."""

    def __init__(self, agent_spec, engine_dir=None, device="auto", marathon_spec=None):
        self.bridge = Bridge(engine_dir)
        info = self.bridge.info()
        self.version, self.dims = info["version"], info["dims"]
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.device_count() else "cpu"
        self.device = device
        self.agent = agent_factory(agent_spec, device=device)()
        if getattr(self.agent, "needs_game", False) and self.agent.budget is None:
            # search: the shortest turn timer is 60 s, and one Brain serves every game
            self.agent.budget = SEARCH_BUDGET
        self.spec = agent_spec
        # marathon games (S.marathon) with another network: ppo28-30 got better everywhere else
        # but fell in 4p marathon (promote.py rule 5), so marathon stays on the production one
        self.marathon_spec = marathon_spec
        self.marathon_agent = None
        if marathon_spec and marathon_spec != agent_spec:
            self.marathon_agent = agent_factory(marathon_spec, device=device)()
            if getattr(self.marathon_agent, "needs_game", False) and self.marathon_agent.budget is None:
                self.marathon_agent.budget = SEARCH_BUDGET
        self.lock = threading.Lock()
        self.others = {}                 # engine version -> Brain on that engine's bridge
        self.current = self.version      # the version the server runs now (Manager.check_engine)

    def on(self, engine):
        """The Brain for a game of engine version `engine` (None, "current": the one the server
        runs now): same agent, same lock, the rules that game was started on. Raises if there
        is no local copy: wrong rules would only produce refused or bad moves."""
        if engine in (None, "current"):
            engine = self.current
        if engine == self.version:
            return self
        with self.lock:
            if engine not in self.others:
                brain = copy.copy(self)
                brain.bridge = Bridge(engine_dir_of(engine))
                brain.version = engine
                # same net, so the observation must have the same layout (features.js keeps it
                # fixed across engine versions); a different one would be decoded wrongly
                if brain.bridge.info()["dims"]["names"] != self.dims["names"]:
                    brain.bridge.close()
                    raise RuntimeError(f"engine {engine}: observation layout differs from {self.version}")
                self.others[engine] = brain
                log.info("loaded engine %s for its running games", engine)
            return self.others[engine]

    def close(self):
        for brain in self.others.values():
            brain.bridge.close()
        self.bridge.close()

    def next_actions(self, state, pi, key):
        """Server actions for the next decision of seat `pi` in game `key` (ends with endTurn
        when the turn is over)."""
        with self.lock:
            self.bridge.call("load", gid=1, state=state, pi=pi, key=key)
            obs = decode_obs(self.bridge.call("observe", gid=1), self.dims)
            agent = self.agent_for(state)
            if getattr(agent, "needs_game", False):
                a, _ = agent.act(obs, game=(self.bridge, 1))
            else:
                a, _ = agent.act(obs)
            res = self.bridge.call("step_online", gid=1, i=a)
        return obs.tags[a], [tuple(x) for x in res["actions"]]

    def agent_for(self, state):
        if self.marathon_agent is not None and (state or {}).get("marathon"):
            return self.marathon_agent
        return self.agent

    def refuse(self, key, tag):
        """The server refused candidate `tag` of game `key`: not offered again this turn."""
        with self.lock:
            self.bridge.call("refuse", gid=1, key=key, tag=tag)

    def end_actions(self, state, pi, key):
        """Server actions that end the turn of seat `pi` like the "end" candidate: armies out
        of the cities, open picks used, endTurn."""
        with self.lock:
            self.bridge.call("load", gid=1, state=state, pi=pi, key=key)
            end = len(self.bridge.call("candidates", gid=1)["cands"]) - 1
            res = self.bridge.call("step_online", gid=1, i=end)
        return [tuple(x) for x in res["actions"]]

    def place(self, plan, seat_idx, players, setup, seed):
        with self.lock:
            r = self.bridge.call("place", plan=plan, seatIdx=seat_idx, players=players, setup=setup, seed=seed)
        return r["o"], r["cell"]

    def draft_pick(self, draft, slot, name=None):
        """Marathon draft {V, D}: the ability to pick when the empire in lobby seat `slot` (or
        the one human empire called `name`) is the one to pick, else None. D.order indexes
        V.players (turn order)."""
        V, D = draft["V"], draft["D"]
        named = [i for i, p in enumerate(V["players"]) if name and p.get("name") == name and p.get("kind") == "human"]
        vi = named[0] if len(named) == 1 else \
            next((i for i, p in enumerate(V["players"]) if p.get("slot") == slot), None)
        if vi is None or D["at"] >= len(D["order"]) or D["order"][D["at"]] != vi:
            return None
        with self.lock:
            return self.bridge.call("draftPick", V=V, D=D, pi=vi)["id"]

    def roll_setup(self, players, seed, cfg):
        with self.lock:
            return self.bridge.call("rollSetup", cfg={"players": players, "seed": seed, "wonders": bool(cfg.get("wonders")),
                                                      "events": bool(cfg.get("events")), "eventMode": cfg.get("eventMode", "hard")})["setup"]


class Account:
    """The login (bot token, password, or none = guest) and its REST session."""

    def __init__(self, url, user=None, password=None, token=None, name=None):
        self.url = url.rstrip("/")
        self.user, self.password, self.token = user, password, token
        self.name = name
        self.is_bot = False          # logged in as a bot account (set by login)
        self.arena = None            # in the arena (server's arenaLadderOptIn); None = unknown
        self.http = requests.Session()
        self.lock = threading.Lock()  # the cookie jar is shared by all threads
        self.login_lock = threading.RLock()
        self.checked_at = 0.0        # when the session was last seen alive (ensure_login)
        self.limits = Limits(log)
        self.list_cache = None       # (etag, body, time) of GET /api/async
        self.list_lock = threading.Lock()

    def request(self, method, path, **kw):
        """A REST call within the limits: waits for the tokens of a Rundenspiel call, raises
        LimitError on a refusal by a limit (429, or 403 'suspended') and while suspended."""
        event = f"{method} {path}" if path == "/api/async" else path
        if self.limits.bucket_of(event) is not None:
            self.limits.before(event)
        else:
            self.limits.check()
        with self.lock:
            r = self.http.request(method, self.url + path, timeout=20, **kw)
        if r.status_code in (403, 429):
            try:
                body = r.json()
            except ValueError:
                body = {}
            if r.status_code == 429 and "retryAfter" not in body and r.headers.get("Retry-After"):
                body = dict(body, retryAfter=r.headers["Retry-After"])
            err = refusal(body, r.status_code)
            if err:
                self.limits.note(err, event)
                raise err
        return r

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, **kw):
        return self.request("POST", path, **kw)

    def async_list(self, max_age=0.0):
        """GET /api/async through a cache: a body younger than `max_age` s is used as it is,
        else the server is asked with If-None-Match (a 304 doesn't count against the limit)."""
        with self.list_lock:
            etag, body, at = self.list_cache or (None, None, 0.0)
            if body is not None and time.time() - at < max_age:
                return body
            r = self.get("/api/async", headers={"If-None-Match": etag} if etag and body is not None else {})
            if r.status_code == 304 and body is not None:
                self.limits.list.give()
            else:
                r.raise_for_status()
                body, etag = r.json(), r.headers.get("ETag")
            self.list_cache = (etag, body, time.time())
            return body

    def cookie(self):
        with self.lock:
            return "; ".join(f"{c.name}={c.value}" for c in self.http.cookies)

    def login(self):
        with self.login_lock:
            self._login()

    def _login(self):
        self.limits.check()
        if self.token:
            # no Origin header: the server's origin check lets non-browser bot logins through
            r = self.post("/api/auth/bot", headers={"Authorization": f"Bearer {self.token}"})
            if r.status_code in (401, 403):
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                raise RuntimeError(f"bot login refused: {body.get('error', r.status_code)}")
        elif self.user:
            r = self.post("/api/auth/login", json={"username": self.user, "password": self.password})
        else:
            self.name = self.name or "Gast"
            self.limits.max_sockets = SOCKETS["guest"]
            log.info("playing as guest %s", self.name)
            return
        r.raise_for_status()
        body = r.json()
        if not body.get("ok", True) or body.get("mfa") or body.get("needs"):
            raise RuntimeError(f"login needs more than a password: {body}")
        me = self.get("/api/auth/me").json()
        me = me.get("user") or me
        self.user = me.get("username", self.user)
        self.is_bot = me.get("accountType") == "bot"
        self.arena = me.get("arenaLadderOptIn")
        self.limits.max_sockets = SOCKETS["bot" if self.is_bot else "user"]
        if self.is_bot:
            self.name = self.user        # a player-bot plays under its account name
        self.name = self.name or self.user
        self.checked_at = time.time()
        log.info("logged in as %s (%s)", self.user, "bot account" if self.is_bot else "regular account")

    def check_login(self) -> bool:
        """Sessions expire, and a renewed token, a banned owner or a suspension end them: log in
        again (the bot login fails loudly when the token no longer works, with LimitError while
        the bot is suspended). True if it logged in again."""
        if not (self.token or self.user):
            return False
        with self.login_lock:
            r = self.get("/api/auth/me")
            if r.status_code != 401:
                self.checked_at = time.time()
                if r.status_code == 200 and self.is_bot:   # the owner may switch the arena on the website
                    me = r.json()
                    self.arena = (me.get("user") or me).get("arenaLadderOptIn", self.arena)
                return False
            log.warning("session ended, logging in again")
            self._login()
            return True

    def ensure_login(self, max_age=10.0):
        """Before a socket is opened: the session must be alive, or the server takes the socket
        for a guest's (a bot then sits in lobbies as a guest, can't chat and spoils ranked
        games). Checks at most every `max_age` s."""
        self.limits.check()
        if (self.token or self.user) and time.time() - self.checked_at > max_age:
            self.check_login()


class Conn:
    """One socket.io connection with an ordered event queue, handled in its own thread."""

    EVENTS = ("game:start", "state:update", "placement:start", "draft:update", "game:over", "session:kicked",
              "async:update", "match:found", "match:ready", "match:cancelled", "turn:timeout",
              "lobby:player:updated", "lobby:config:update", "session:rematch", "player:joined", "player:left",
              "civdraft:update", "state:rev")

    def __init__(self, mgr, tag):
        self.mgr, self.acc, self.brain = mgr, mgr.acc, mgr.brain
        self.log = Tagged(log, {"tag": tag})
        self.events: queue.Queue = queue.Queue()
        self.stash = []              # events put aside while waiting for an update
        self.sio = None
        self.closing = False         # closed on purpose: a disconnect is no reason to reconnect
        self.slot = False            # holds one of the account's sockets (Limits)
        self.socket_wait = 30.0      # how long connect waits for a free socket

    def positions(self, what, key, *args):
        """Positions.record / finish for game `key` (keys get the account name: two bots on
        one runs folder), if the Manager saves positions."""
        pos = getattr(self.mgr, "positions", None)
        if pos is not None and key is not None:
            getattr(pos, what)(f"{getattr(self.acc, 'name', None)}-{key}", *args)

    def connect(self, tries=4):
        """Open the socket. The first request may take a while on a slow network (engine.io's
        default timeout is 5 s): longer timeout, a few tries with a pause in between."""
        for attempt in range(1, tries + 1):
            try:
                return self._connect()
            except socketio.exceptions.ConnectionError as e:
                if attempt == tries:
                    raise
                self.log.warning("connect failed (%s), try %d of %d in %d s", e, attempt + 1, tries, 5 * attempt)
                time.sleep(5 * attempt)

    def _connect(self):
        # The session must be alive (else the socket is a guest's) and the account may have
        # only so many sockets (a socket over the limit is a strike).
        self.acc.ensure_login()
        if not self.slot:
            self.acc.limits.open_socket(self.socket_wait)
            self.slot = True
        try:
            self._open()
        except Exception:
            self.close()
            raise

    def _open(self):
        # No socket.io reconnect: it comes back without the login (the server then refuses a
        # bot's seat and its Rundenspiele). next_event reconnects with a fresh client instead.
        self.sio = sio = socketio.Client(reconnection=False, logger=False, engineio_logger=False, request_timeout=20)
        self.closing = False
        # engine.io handles every message in its own thread, so an ack could overtake the
        # broadcast of the previous action and the next decision would see a stale state.
        # Our handlers only queue events, so handling them in order in the read thread is safe.
        trigger = self.sio.eio._trigger_event

        def in_order(event, *args, **kw):
            if event == "message":
                kw["run_async"] = False
            return trigger(event, *args, **kw)
        self.sio.eio._trigger_event = in_order
        for ev in self.EVENTS:
            self.sio.on(ev, (lambda e: lambda data=None: self.events.put((e, data)))(ev))
        self.sio.on("disconnect", lambda *a: self.events.put(("disconnect", sio)))
        self.sio.on("connect", lambda: self.events.put(("connect", None)))
        # sent right before the server closes the socket: too many sockets, or suspended
        self.sio.on("limit", lambda data=None: self.on_limit(data))
        self.sio.connect(self.acc.url, headers={"Cookie": self.acc.cookie(), "Origin": self.acc.url},
                         transports=["polling", "websocket"], wait_timeout=20)

    def on_limit(self, data):
        err = refusal(data)
        if err:
            self.acc.limits.note(err, "socket")

    def close(self):
        self.closing = True
        try:
            if self.sio:
                self.sio.disconnect()
        except Exception:  # noqa: BLE001
            pass
        if self.slot:
            self.slot = False
            self.acc.limits.close_socket()

    def reconnect(self):
        self.close()
        self.connect()

    MOVE_TRIES = 4               # a move refused by a limit is sent again after retryAfter

    def call(self, event, data, timeout=30):
        """Send `event` and return the ack; RuntimeError when the server refuses it, LimitError
        when a limit does. Waits for the account's tokens first; a move or call refused by a
        rate limit or the engine budget is sent again after the time the server names."""
        if not self.sio or (not self.sio.connected and not self.closing):
            # the socket is gone without a disconnect event we act on (e.g. a reconnect that
            # failed half way): ask next_event to reconnect instead of failing every call
            self.events.put(("disconnect", self.sio))
        limits = self.acc.limits
        for attempt in range(1, self.MOVE_TRIES + 1):
            limits.before(event)
            t0 = time.monotonic()
            res = self.sio.call(event, data, timeout=timeout)
            if event in MOVES:
                limits.after_move(time.monotonic() - t0)
            if not (isinstance(res, dict) and res.get("error")):
                return res
            err = refusal(res)
            if not err:
                raise RuntimeError(f"{event}: {res['error']}")
            limits.note(err, event)
            if err.code not in ("rate_limited", "engine_budget") or event in ("chat:send", "async:chat") \
                    or attempt == self.MOVE_TRIES or (err.retry_after or 1) > 120:
                raise LimitError(f"{event}: {err}", err.code, err.retry_after)
            time.sleep(err.retry_after or 1)       # before() waits for the rest
        raise AssertionError("unreachable")

    def command(self, name, data=None):
        """Run `name` in this connection's thread (from the panel or the manager)."""
        self.events.put(("cmd:" + name, data))

    def next_event(self, timeout=2):
        ev, data = self.stash.pop(0) if self.stash else self.events.get(timeout=timeout)
        if ev == "disconnect" and data is self.sio and not self.closing:
            # the connection dropped (e.g. the server was busy past the ping timeout): log in
            # again if the session ended and open a fresh socket; its connect event follows
            self.log.warning("connection lost, reconnecting")
            try:
                self.reconnect()             # logs in again first if the session ended
            except Exception as e:  # noqa: BLE001 - try again later
                # suspended: no login before the suspension ends (every try would be refused)
                wait = 30.0
                if isinstance(e, LimitError):
                    wait = max(5.0, min(self.acc.limits.suspended_for() or e.retry_after or 30.0, 600.0))
                self.log.warning("reconnect failed (%s), next try in %d s", e, wait)
                time.sleep(wait)
                self.closing = False         # close() in the failed try: still meant to be online
                # _connect has already replaced self.sio: the retry must name the new socket,
                # or the check above ignores it and the client stays offline for good
                self.events.put((ev, self.sio))
        return ev, data

    def game_of(self, args):
        """The game a guarded call works on, for the log."""
        return None

    def guarded(self, fn, *args):
        try:
            return fn(*args)
        except LimitError as e:      # waits for the limit; the next poll or tick tries again
            game = self.game_of(args)
            self.log.warning("%s held back%s: %s", fn.__name__, f" ({game})" if game else "", e)
        except Exception:  # noqa: BLE001 - one bad turn must not stop the client
            game = self.game_of(args)
            self.log.exception("%s failed%s", fn.__name__, f" ({game})" if game else "")

    def take_update(self, ev, data):
        """Apply a state update without starting a turn. True if it was one."""
        return False

    def drain(self):
        """Take all queued state updates (the newest wins); other events wait in the stash."""
        while True:
            try:
                ev, data = self.events.get_nowait()
            except queue.Empty:
                return
            if not self.take_update(ev, data):
                self.stash.append((ev, data))

    @staticmethod
    def newer(new, old):
        """A state is never replaced by an older one (logSeq only grows)."""
        if not old or not new:
            return bool(new)
        return (new.get("logSeq") or 0) >= (old.get("logSeq") or 0)

    def play_turn(self, state, me, key, send, latest, brain=None):
        """Decide and send actions in game `key` until the turn is ended. `send(type, params)`
        raises on a rejected action; `latest()` returns the newest server state. False if the
        server refused to end the turn: the caller has to try again. `brain`: the one of the
        game's engine, if it has its own."""
        brain = brain or self.brain.on(None)
        self.positions("record", key, state, me, getattr(brain, "version", None))
        rejected, sent, tags = 0, 0, []
        for _ in range(80):
            tag, actions = brain.next_actions(state, me, key)
            tags.append(tag)
            ended = refused = False
            # "end" and the forced end after MAX_TURN_STEPS both drop the turn context
            ending = any(typ == "endTurn" for typ, _ in actions)
            for typ, params in actions:
                try:
                    send(typ, params)
                    sent += 1
                except LimitError as e:
                    # not the engine refusing the move: the account's limit. The turn goes on
                    # later (the next poll, or the live retry) on the same decision.
                    self.log.warning("%s: %s held back by a limit (%s), turn continues later", key, typ, e)
                    return False
                except RuntimeError as e:
                    rejected += 1
                    refused = True
                    cur = latest() or state
                    if os.environ.get("HOCHCIV_KI_DUMP"):
                        Path(os.environ["HOCHCIV_KI_DUMP"]).write_text(json.dumps(
                            {"state": cur, "decided_on": state, "action": [typ, params], "me": me, "error": str(e)}))
                    city = next((c for c in cur.get("cities", []) if c.get("id") == params.get("cityId")), None)
                    self.log.warning("%s: rejected %s %s (%s): %s [logSeq %s, cur %s, me %s, round %s, cities %s, city %s]",
                                     key, typ, params, tag, e, cur.get("logSeq"), cur.get("cur"), me, cur.get("round"),
                                     len(cur.get("cities", [])), city and {k: city.get(k) for k in ("grown", "freeUsed", "born", "pop", "owner")})
                    break
                ended = typ == "endTurn"
            if ended:
                self.log.info("%s: round %s, %d actions: %s", key, state.get("round"), sent, " ".join(tags))
                return True
            if refused and ending:       # "end" can't be excluded: deciding again would repeat it
                return self.force_end(latest() or state, me, key, send, brain)
            if refused:
                brain.refuse(key, tag)
            if rejected >= 5:
                self.log.warning("%s: too many rejected actions, ending the turn", key)
                return self.force_end(latest() or state, me, key, send, brain)
            state = latest() or state
            if state.get("over") or state["cur"] != me:
                return True
        return self.force_end(state, me, key, send, brain)

    def force_end(self, state, me, key, send, brain=None):
        """End the turn the regular way (a bare endTurn is refused while an army stands in a
        city). False if the server still refuses."""
        if state.get("over") or state["cur"] != me:
            return True
        for typ, params in (brain or self.brain.on(None)).end_actions(state, me, key):
            try:
                send(typ, params)
            except LimitError as e:
                self.log.warning("%s: turn not ended yet, held back by a limit: %s", key, e)
                return False
            except RuntimeError as e:
                self.log.warning("%s: turn not ended, %s %s refused: %s", key, typ, params, e)
                return False
        return True


class LiveGame(Conn):
    """One live game: joined from the public list, hosted by the bot, or from matchmaking."""

    DONE = ("over", "left", "failed")
    RETRY = 15                   # seconds until a turn the server didn't let us end is tried again

    def __init__(self, mgr, lobby=None, host_cfg=None, match=None, picked=False):
        """host_cfg: a setup from the settings (its id ties the game to the setup)."""
        self.id = secrets.token_hex(3)
        super().__init__(mgr, f"live {self.id}")
        self.kind = "host" if host_cfg else "match" if match else "join"
        self.lobby, self.host_cfg, self.match, self.picked = lobby, host_cfg, match, picked
        self.g = None                # {sessionId, password, clientId, yourIndex, players, cfg, state}
        self.setup_id = (host_cfg or {}).get("id")
        self.join_code = (lobby or {}).get("joinCode") or (match or {}).get("joinCode")
        self.phase = "connecting"    # lobby, placement, playing, over, left, failed
        self.note = ""
        self.result = None           # after game:over: {winners, won, shared} (winners_of)
        self.since = time.time()
        self.last_start_try = self.last_ping = 0.0
        self.connected = False       # the first connect event is the initial connection
        self.rebinds = 0             # failed seat bindings after reconnects in a row
        self.retry_at = 0.0          # when to try the turn again (0 = no need)
        self.last_state_request = 0.0
        self.limit_code = None       # the limit the game failed on (Manager.live_ended waits then)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name=f"live-{self.id}")

    def start(self):
        self.thread.start()
        return self

    def info(self):
        g = self.g or {}
        cfg, S = g.get("cfg") or {}, g.get("state") or {}
        return {"id": self.id, "kind": self.kind, "picked": self.picked, "setup": self.setup_id,
                "phase": self.phase, "note": self.note,
                "joinCode": self.join_code, "sessionId": g.get("sessionId"), "password": g.get("password"),
                "mapKey": cfg.get("mapKey"), "empires": cfg.get("playerCount"), "kiCount": cfg.get("kiCount"),
                "ranked": bool(cfg.get("ranked")), "mode": mode_label(cfg),
                "players": [p.get("name") for p in (g.get("players") or [])], "round": S.get("round"),
                "myTurn": bool(S) and not S.get("over") and S.get("cur") == g.get("yourIndex"),
                "result": self.result, "since": self.since}

    def leave(self, why=""):
        """Leave the game (in a running game the server lets the KI take over the seat)."""
        self.command("leave", why)

    # ---------------------------------------------------------------- thread
    def run(self):
        try:
            # the seat first (REST), then the socket: a refused join costs no socket
            if self.host_cfg:
                seat = self.open_lobby()
            elif self.match:
                seat = (self.match["sessionId"], self.match["password"], self.match["clientId"])
            else:
                seat = self.join()
            self.connect()
            self.enter(*seat)
            while self.phase not in self.DONE:
                try:
                    ev, data = self.next_event(2)
                    self.handle(ev, data)
                except queue.Empty:
                    pass
                if self.kind == "host" and self.phase == "lobby":
                    self.guarded(self.host_tick)
                # a turn the server didn't let us end (or a limit held back) is tried again
                if self.retry_at and time.time() >= self.retry_at:
                    self.guarded(self.live_turn)
        except LimitError as e:
            self.log.warning("live game given up: %s", e)
            self.phase, self.note, self.limit_code = "failed", str(e), e.code
        except Exception as e:  # noqa: BLE001
            self.log.exception("live game failed")
            self.phase, self.note = "failed", str(e)
        finally:
            self.close()
            self.done.set()
            self.mgr.live_ended(self)

    def join(self):
        """Take a seat in the lobby (REST). A refusal (full, started, the host's bot filter,
        kicked before) keeps the bot out of that lobby for a while."""
        s, client_id = self.lobby, secrets.token_hex(16)
        r = self.acc.post("/api/sessions/join", json={
            "joinCode": s["joinCode"], "password": s["password"],
            "player": {"name": self.acc.name, "clientId": client_id, "civ": "random", "ability": "random"}})
        if r.status_code != 200:
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if body.get("code") == "too_many_games":   # the owner's bots: not this lobby's fault
                raise LimitError(f"join refused: {body.get('error')}", "too_many_games", 900)
            if s.get("id") and r.status_code < 500:
                self.mgr.refuse(s["id"], 120)
            raise RuntimeError(f"join refused: {body.get('error', r.status_code)}")
        return r.json()["sessionId"], s["password"], client_id

    def open_lobby(self):
        client_id = secrets.token_hex(16)
        keys = ("mapKey", "playerCount", "kiCount", "difficulty", "turnTime", "randomCivs", "isPublic", "playerBotLimit", "ranked")
        cfg = dict({k: self.host_cfg[k] for k in keys if k in self.host_cfg}, **host_options(self.host_cfg),
                   noKi=False, playerBots=True, seed=secrets.randbelow(2 ** 31))
        cfg["ranked"] = bool(cfg.get("ranked"))
        r = self.acc.post("/api/sessions", json={
            "config": cfg, "host": {"name": self.acc.name, "clientId": client_id, "civ": "random", "ability": "random"}})
        if r.status_code not in (200, 201):
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if body.get("code") == "too_many_games":   # 5 open lobbies / 20 new an hour per owner
                raise LimitError(f"lobby not created: {body.get('error')}", "too_many_games", 900)
            raise RuntimeError(f"lobby not created: {body.get('error', r.status_code)}")
        b = r.json()
        self.join_code = b.get("joinCode")
        self.log.info("hosting lobby %s (%s, %s empires, %s KI%s)", self.join_code, cfg.get("mapKey"),
                      cfg.get("playerCount"), cfg.get("kiCount"), ", ranked" if cfg["ranked"] else "")
        return b["sessionId"], b["password"], client_id

    def enter(self, session_id, password, client_id):
        ack = self.call("session:connect", {"sessionId": session_id, "password": password, "clientId": client_id})
        self.g = {"sessionId": session_id, "password": password, "clientId": client_id,
                  "players": ack.get("players"), "cfg": ack.get("gameConfig") or {}, "lobbyIndex": ack.get("playerIndex")}
        self.phase = "lobby" if ack.get("status", "lobby") == "lobby" else "playing"
        if self.kind == "join":
            # the public list doesn't show the whole configuration: check it now
            players, hi = ack.get("players") or [], ack.get("hostIndex", 0)
            host_is_bot = 0 <= hi < len(players) and bool(players[hi].get("botAccount"))
            cfg = self.g["cfg"]
            why = config_ok(cfg) or (None if self.picked else join_filter(self.mgr.settings["join"], cfg, host_is_bot=host_is_bot))
            if why:
                self.mgr.refuse(session_id)
                self.drop("left", f"lobby: {why}")
                return
        self.log.info("in lobby %s (seat %s)", session_id, ack.get("playerIndex"))
        if self.phase == "lobby":
            self.guarded(self.live_choose_civ)
        # a bot may chat once in 10 s: no greeting rather than a refusal (a strike)
        if self.mgr.settings["greeting"] and self.acc.limits.chat.delay() == 0:
            try:
                self.call("chat:send", {"kind": "text", "text": self.mgr.settings["greeting"]})
            except Exception as e:  # noqa: BLE001
                self.log.info("greeting not sent: %s", e)

    def drop(self, phase, why):
        if why:
            self.log.info("leaving: %s", why)
        self.phase, self.note = phase, why or self.note
        # leaving = dropping the socket (the server removes a disconnected lobby player)
        self.close()

    def host_tick(self):
        """A hosted lobby starts when it is full, or after `start_after` minutes with at least
        `min_players` (the free seats become KI). Pings keep the lobby from timing out."""
        st, now = self.mgr.settings["host"], time.time()
        cfg = self.g["cfg"]
        humans = len(self.g.get("players") or [])
        need = (cfg.get("playerCount") or 2) - (cfg.get("kiCount") or 0)
        waited = now - self.since >= st["start_after"] * 60
        if (humans >= need or (waited and humans >= min(st["min_players"], need))) and humans >= 2 \
                and now - self.last_start_try > 20:
            self.last_start_try = now
            try:
                self.call("game:start", {})
                self.log.info("started with %d players", humans)
            except RuntimeError as e:
                self.note = str(e)
                self.log.warning("start: %s", e)
        if now - self.last_ping > 240:
            self.last_ping = now
            self.call("lobby:player:update", {})

    def handle(self, ev, data):
        if ev == "cmd:leave":
            self.drop("left", data or "left by the panel")
        elif ev in ("game:start", "state:update") and self.g:
            if ev == "game:start":
                self.g["yourIndex"] = data["yourIndex"]
                self.g["state"] = data["state"]
                self.g["rev"] = data.get("rev")
                self.phase = "playing"
            else:
                self.take_update(ev, data)
            self.drain()                      # act on the newest state only
            self.guarded(self.live_turn)
        elif ev == "placement:start" and self.g:
            self.phase = "placement"
            self.guarded(self.live_place, data)
        elif ev == "draft:update" and self.g and data:
            self.phase = "draft"
            self.guarded(self.live_draft, data)
        elif ev in ("player:joined", "player:left") and self.g and data:
            self.g["players"] = data.get("players", self.g.get("players"))
        elif ev == "civdraft:update" and self.g and data:
            self.phase = "civdraft"
            self.guarded(self.live_civdraft, data)
        elif ev == "lobby:player:updated" and self.g:
            self.g["players"] = data if isinstance(data, list) else data.get("players", data)
            if self.phase == "lobby":
                self.guarded(self.live_choose_civ)
        elif ev == "lobby:config:update" and self.g:
            self.g["cfg"] = data
            self.g.pop("civ_bad", None)            # e.g. the experimental nations switched on or off
            why = config_ok(data)
            if why and self.kind != "host":
                self.mgr.refuse(self.g["sessionId"])
                self.drop("left", f"lobby changed to {why}")
            elif self.phase == "lobby":
                self.guarded(self.live_choose_civ)
        elif ev in ("game:over", "session:kicked"):
            why = (data or {}).get("how") or (data or {}).get("reason") or ev
            self.log.info("game ended: %s", why)
            if ev == "game:over" and self.g:
                self.result = winners_of(data, self.g.get("state"), self.g.get("yourIndex"))
                if self.result:
                    self.log.info("winner: %s (%s)", " and ".join(self.result["winners"]),
                                  "won" if self.result["won"] else "lost")
                self.positions("finish", self.g.get("sessionId"), (self.result or {}).get("won"))
            elif self.g:
                self.positions("finish", self.g.get("sessionId"), None)
            self.drop("over" if ev == "game:over" else "left", why)
        elif ev == "connect" and not self.connected:
            self.connected = True
        elif ev == "connect" and self.g:
            # reconnect: bind the seat again. socket.io's own reconnect can come back without
            # the login (the server then refuses a bot seat): check the login and open a fresh
            # socket with the current cookie; its connect event binds the seat again.
            try:
                self.call("session:connect", {"sessionId": self.g["sessionId"], "password": self.g["password"],
                                              "clientId": self.g["clientId"]})
                self.rebinds = 0
            except RuntimeError as e:
                self.rebinds += 1
                if self.rebinds > 3:
                    raise
                self.log.warning("seat not bound again (%s): fresh connection", e)
                self.acc.check_login()
                self.reconnect()
        elif ev == "turn:timeout":
            self.log.warning("turn timed out")
        elif ev == "state:rev" and self.g and data:
            # the heartbeat (every 15 s): another rev than our last state = an update we missed
            if self.g.get("rev") is not None and data.get("rev") != self.g.get("rev"):
                self.guarded(self.request_state)

    def request_state(self):
        """Ask for the full state again (the server sends it as a state:update with resync)."""
        now = time.time()
        if now - self.last_state_request < 5:
            return
        self.last_state_request = now
        self.call("state:request", {})

    def live_place(self, data):
        g = self.g
        me = g["lobbyIndex"]
        if me not in [s["idx"] for s in data.get("queue", [])] and me not in data.get("queue", []):
            return
        players = [{"civ": p.get("civ"), "kind": p.get("kind", "human"), "ability": p.get("ability", "basis")}
                   for p in (g.get("players") or [])]
        cfg = data.get("cfg") or g["cfg"]
        brain = self.brain.on(None)
        setup = brain.roll_setup(players, data["seed"], cfg)
        o, cell = brain.place(data["plan"], me, players, setup, data["seed"])
        self.call("placement:action", {"o": o, "cell": cell})
        self.log.info("placed start tile o=%s cell=%s", o, cell)

    def live_choose_civ(self):
        """Lobby with free choice (civMode fixed): take the strongest nation (civ_pref.json) that
        nobody else has and the lobby offers. Runs again on every lobby change; once the bot sits
        on its choice it sends nothing."""
        g = self.g
        if not g or civpick.civ_mode(g.get("cfg")) != "fixed" or not isinstance(g.get("players"), list):
            return
        players = g["players"]
        me = next((p for p in players if p.get("name") == self.acc.name), None)
        if me is None:
            me = next((p for p in players if p.get("index") == g.get("lobbyIndex")), None)
        if me is None:
            return
        others = {p.get("civ") for p in players if p is not me} - set(civpick.RANDOM)
        bad = g.setdefault("civ_bad", set())
        for civ, ab in civpick.ranked_civs(marathon=civpick.is_marathon(g.get("cfg"))):
            if civ in others or civ in bad:
                continue
            if me.get("civ") == civ and me.get("ability") == ab:
                return
            try:
                # the server resets the ability with a new nation (sessions.updatePlayer)
                if me.get("civ") != civ:
                    self.call("lobby:player:update", {"civ": civ})
                    me["civ"], me["ability"] = civ, "basis"
                if ab != "basis":
                    self.call("lobby:player:update", {"ability": ab})
            except RuntimeError as e:          # not offered in this lobby (experimental nation)
                bad.add(civ)
                self.log.debug("nation %s refused: %s", civ, e)
                continue
            me["civ"], me["ability"] = civ, ab
            self.log.info("nation %s (%s)", civ, ab)
            return

    def live_civdraft(self, data):
        """Nation draft: pick the strongest entry left when it is our turn."""
        seats = data.get("seats") or []
        me = next((s.get("index") for s in seats if s.get("name") == self.acc.name), self.g.get("lobbyIndex"))
        if data.get("cur") is None or data.get("cur") != me:
            return
        pick = civpick.draft_pick(data)
        if pick:
            self.call("civdraft:pick", {"id": pick[0], "ability": pick[1]})
            self.log.info("nation draft: %s%s", pick[0], f" ({pick[1]})" if pick[1] else "")

    def live_draft(self, draft):
        pick = self.brain.on(None).draft_pick(draft, self.g["lobbyIndex"], self.acc.name)
        if pick:
            self.call("draft:pick", {"id": pick})
            self.log.info("drafted %s", pick)

    def game_of(self, args):
        return (self.g or {}).get("sessionId")

    def live_turn(self):
        self.retry_at = 0.0
        g = self.g
        S, me = g["state"], g.get("yourIndex", -1)
        if S.get("over") or me is None or me < 0 or S["cur"] != me:
            return

        def send(typ, params):
            # live: the server acks, then broadcasts the new state (nothing on errors). Now and
            # then it also sends the unchanged state again (safety net), so wait for an update
            # that differs from the state before the action; if none comes, ask for the state.
            before = fingerprint(self.g["state"])
            self.call("action", {"type": typ, "params": params})
            if not self.wait_event("state:update", changed_from=before, quiet=True):
                self.guarded(self.request_state)
                self.wait_event("state:update", timeout=5, changed_from=before)
        if not self.play_turn(S, me, g["sessionId"], send, lambda: self.g and self.g["state"]):
            self.retry_at = time.time() + self.RETRY

    def take_update(self, ev, data):
        if ev == "state:update" and self.g:
            if self.newer(data["state"], self.g.get("state")):
                self.g["state"] = data["state"]
                if data.get("rev") is not None:
                    self.g["rev"] = data["rev"]
            return True
        return False

    def wait_event(self, kind, timeout=10, changed_from=None, quiet=False):
        """Wait for a `kind` update (that changed the state); other events wait in the stash.
        True if it came."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                ev, data = self.events.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                break
            if ev == kind and self.take_update(ev, data):
                if changed_from is None or fingerprint(self.g["state"]) != changed_from:
                    return True
                continue
            if not self.take_update(ev, data):
                self.stash.append((ev, data))
        if not quiet:
            self.log.warning("no %s within %ss", kind, timeout)
        return False


class Rundenspiele(Conn):
    """All Rundenspiele on one socket: plays every turn that is due, and joins or hosts new
    games as the mode says. The server keeps a socket in the room of the game it opened last
    only, so a game gets its updates only while it is the open one; updates of another game
    can still be on their way when a game is opened."""

    def __init__(self, mgr):
        super().__init__(mgr, "rundenspiele")
        self.mine, self.open = [], []    # from the last GET /api/async
        self.opened = None               # id of the Rundenspiel opened last on this socket
        self.current = None              # id of the Rundenspiel played now
        self.views = {}                  # id -> newest view
        self.refused = {}                # id -> why the server refused us
        self.last_poll = 0.0
        self.host_retry = 0.0            # no new hosting attempt before this time
        self.join_retry = 0.0            # no new join before this time (the owner's games are full)
        self.arena_seen = set()          # arena games already logged
        self.thread = threading.Thread(target=self.run, daemon=True, name="rundenspiele")

    POLL_EVERY = 60              # seconds between looks at the game list (the server's advice)

    def run(self):
        while True:
            try:
                self.connect()
                break
            except Exception as e:  # noqa: BLE001 - e.g. suspended at the start: wait for it
                wait = min(self.acc.limits.suspended_for() or 60, 600)
                self.log.warning("not connected (%s), next try in %d s", e, wait)
                time.sleep(wait)
        while True:
            try:
                ev, data = self.next_event(2)
                self.handle(ev, data)
            except queue.Empty:
                pass
            if time.time() - self.last_poll > self.POLL_EVERY and not self.acc.limits.suspended_for():
                self.guarded(self.poll)

    def handle(self, ev, data):
        if ev == "cmd:poll":
            self.guarded(self.poll)
        elif ev == "cmd:join":
            self.guarded(self.join, data, True)
            self.guarded(self.poll)
        elif ev == "cmd:leave":
            r = self.acc.post(f"/api/async/{data}/leave")
            self.log.info("left Rundenspiel %s: %s", data, r.status_code)
            self.guarded(self.poll)
        elif ev == "cmd:reconnect":
            self.guarded(self.reconnect)
        elif ev == "connect":
            # a new socket has no game opened: the poll opens the due ones again
            self.opened = None
            self.views = {}
            self.guarded(self.poll)
        elif ev == "async:update" and data:
            self.accept(data)
            gid = data.get("id")
            if gid == self.opened:
                self.guarded(self.turn, gid)
            elif gid:                    # not in its room: no updates would follow the actions
                self.guarded(self.open_game, gid)

    def fit(self, s):
        """(why, hard) for the open Rundenspiel `s`: hard = it can't be joined or played at
        all, else only the join filters are against it. why None = fine."""
        if s.get("engine") and s["engine"] not in (self.brain.on(None).version, "current"):
            return f"engine {s['engine']}", True
        cfg = s.get("config") or {}
        seats = s.get("seats") or []
        why = config_ok(cfg, len(seats)) or ("full" if not s.get("freeSeats") else None) \
            or ("no player-bots" if self.acc.is_bot and not cfg.get("playerBots") else None) \
            or ("bot filter" if self.acc.is_bot and s.get("playerBotsForYou") is False else None)
        if why:
            return why, True
        if s.get("id") in self.refused:
            return self.refused[s["id"]], False
        host = seats[cfg["startPlayer"]] if isinstance(cfg.get("startPlayer"), int) and cfg["startPlayer"] < len(seats) else {}
        n = cfg.get("playerCount") or len(seats)
        return join_filter(self.mgr.settings["join"], cfg, empires=n, ki=n - (cfg.get("humanCount") or n),
                           host_is_bot=bool(host.get("botAccount")), live=False), False

    def poll(self):
        self.last_poll = time.time()
        lst = self.acc.async_list()           # also keeps the bot "there" for the arena's pairing
        self.mine, self.open = lst.get("mine", []), lst.get("open", [])
        self.note_arena()
        for s in lst.get("ended") or []:        # finished since: lost ones keep their positions
            if s.get("id") is not None:
                self.positions("finish", s["id"], s.get("won"))
        st = self.mgr.settings
        j = st["join"]
        joined_one = created = False
        if j["on"] and j["async"] and time.time() >= self.join_retry:
            joined = sum(1 for s in self.mine if not s.get("isHost") and not is_arena(s))
            for s in self.open:
                if joined >= j["max_async"] or time.time() < self.join_retry:
                    break
                if not self.fit(s)[0] and self.join(s["id"]):
                    joined += 1
                    joined_one = True
        if st["host"]["on"] and time.time() >= self.host_retry:
            for setup, missing in self.missing_hosted():
                for _ in range(missing):
                    if not self.host(setup):
                        break
                    created = True
                if time.time() < self.host_retry:
                    break
        if created or joined_one:            # the new games, before missing_hosted counts again
            self.mine = self.acc.async_list().get("mine", self.mine)
        ids = {s.get("id") for s in self.mine}
        self.views = {k: v for k, v in self.views.items() if k in ids}
        due = [s for s in self.mine if s.get("yourTurn")]
        if due:
            self.log.info("due: %s", ", ".join(f"{s.get('joinCode')} ({s.get('status')}, round {s.get('round')})" for s in due))
        for s in due:
            self.guarded(self.open_game, s["id"])

    CIV_REFUSALS = ("Unbekannte Nation.", "Diese Nation ist schon vergeben.", "Unbekannte Fähigkeit.")

    def civ_choices(self, game):
        """[(civ, ability)] to try when joining Rundenspiel `game` (its summary), best first,
        "random" last. Only civMode fixed lets the bot choose; on a fixed map the free seats
        already have their nations."""
        game = game or {}
        cfg = game.get("config") or {}
        if civpick.civ_mode(cfg) != "fixed":
            return [("random", "random")]
        seats = game.get("seats") or []
        ranked = civpick.ranked_civs(marathon=civpick.is_marathon(cfg))
        free = [s.get("civ") for s in seats if s.get("kind") == "human" and not s.get("userId")]
        taken = {s.get("civ") for s in seats if s.get("userId")}
        if free and all(free):
            ranked = [x for x in ranked if x[0] in free]
        ranked = [x for x in ranked if x[0] not in taken]
        return ranked[:5] + [("random", "random")]

    GAMES_FULL_WAIT = 900        # seconds without joining/hosting after "too many games"

    def join(self, gid, picked=False, game=None):
        game = game or next((s for s in self.open if s.get("id") == gid), None)
        err = None
        # every try is a call (30 a minute): the best three nations at most, then random
        choices = self.civ_choices(game)
        choices = choices[:3] + choices[-1:] if len(choices) > 4 else choices
        try:
            for civ, ab in choices:
                r = self.acc.post(f"/api/async/{gid}/join", json={"civ": civ, "ability": ab})
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                if r.ok and not body.get("error"):
                    self.log.info("joined Rundenspiel %s%s as %s", gid, " (picked)" if picked else "", civ)
                    return True
                err = body.get("error") or r.status_code
                if body.get("code") == "too_many_games":
                    # the owner's bots together have enough games: not this game's fault
                    self.join_retry = time.time() + self.GAMES_FULL_WAIT
                    self.log.info("no Rundenspiel joined for %d min: %s", self.GAMES_FULL_WAIT // 60, err)
                    return False
                if civ == "random" or err not in self.CIV_REFUSALS:
                    break
        except LimitError as e:
            self.join_retry = time.time() + max(60.0, e.retry_after or 60.0)
            self.log.warning("no Rundenspiel joined for now: %s", e)
            return False
        if r.status_code < 500:
            self.refused[gid] = f"refused: {err}"    # e.g. no room for another player-bot
        self.log.info("Rundenspiel %s refused us: %s", gid, err)
        return False

    def note_arena(self):
        """Log the arena games the server put the bot in (once each)."""
        for s in self.mine:
            if is_arena(s) and s.get("id") not in self.arena_seen:
                self.arena_seen.add(s.get("id"))
                me = self.acc.name
                rival = [x.get("name") for x in s.get("seats") or [] if x.get("name") and x.get("name") != me]
                self.log.info("arena game %s against %s (%s, round %s)", s.get("joinCode") or s.get("id"),
                              ", ".join(rival) or "?", s.get("status"), s.get("round"))

    def missing_hosted(self):
        """[(setup, how many more to host)] for the Rundenspiel setups. Hosted games belong to
        the first setup with their map, empires and humans that still has room."""
        setups = [x for x in self.mgr.settings["host"]["setups"] if x["kind"] == "async" and x["count"] > 0]
        have = {x["id"]: 0 for x in setups}
        for g in self.mine:
            if not g.get("isHost") or is_arena(g):     # the arena's games are the server's
                continue
            key = setup_key(g.get("config") or {})
            for x in setups:
                if setup_key(x) == key and have[x["id"]] < x["count"]:
                    have[x["id"]] += 1
                    break
        return [(x, x["count"] - have[x["id"]]) for x in setups if have[x["id"]] < x["count"]]

    def host(self, setup):
        keys = ("mapKey", "playerCount", "kiCount", "difficulty", "civMode", "isPublic", "playerBotLimit", "ranked")
        cfg = dict({k: setup.get(k) for k in keys}, **host_options(setup), playerBots=True)
        cfg["ranked"] = bool(cfg["ranked"])
        civ, ab = self.civ_choices({"config": cfg})[0]
        try:
            for civ, ab in ([(civ, ab)] if civ == "random" else [(civ, ab), ("random", "random")]):
                r = self.acc.post("/api/async", json={"config": cfg, "civ": civ, "ability": ab})
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                if (r.ok and not body.get("error")) or body.get("code") == "too_many_games":
                    break               # a nation this game doesn't offer: host on "random"
        except LimitError as e:
            self.host_retry = time.time() + max(60.0, e.retry_after or 60.0)
            self.log.warning("Rundenspiel not created for now: %s", e)
            return False
        if not r.ok or body.get("error"):
            # the owner's bots have enough open or new games: wait longer (that is no strike)
            self.host_retry = time.time() + (self.GAMES_FULL_WAIT if body.get("code") == "too_many_games" else 600)
            self.mgr.note = f"Rundenspiel not created: {body.get('error') or r.status_code}"
            self.log.warning(self.mgr.note)
            return False
        self.log.info("hosting Rundenspiel %s (code %s)", body.get("id"), body.get("joinCode"))
        return True

    def game_of(self, args):
        return args[0] if args else None

    def open_game(self, gid):
        res = self.call("async:open", {"id": gid})
        self.opened = gid
        self.accept(res["view"])
        self.turn(gid)

    def accept(self, view):
        """Keep the newest view per game. Views without a state (setup, placement) follow each
        other in order; a state never goes back (logSeq) and is never replaced by no state."""
        old = (self.views.get(view.get("id")) or {}).get("state")
        if not old or self.newer(view.get("state"), old):
            self.views[view.get("id")] = view

    def take_update(self, ev, data):
        if ev == "async:update" and data and self.current == data.get("id"):
            self.accept(data)
            return True
        return False

    def turn(self, gid):
        """Play game `gid` on its newest view; updates of other games wait in the stash."""
        self.current = gid
        try:
            self.stash = [e for e in self.stash if not self.take_update(*e)]
            self.drain()
            self.act(gid)
        finally:
            self.current = None

    def act(self, gid):
        view = self.views.get(gid) or {}
        brain = self.brain.on(view.get("engine"))
        if view.get("status") == "placement" and view.get("placement") and not view["placement"].get("placed"):
            pl = view["placement"]
            o, cell = brain.place(pl["plan"], view["mySlot"], pl["players"], pl.get("setup"), 1)
            self.call("async:place", {"id": gid, "o": o, "cell": cell})
            self.log.info("%s: placed start tile", gid)
            return
        if view.get("status") == "civdraft" and view.get("civdraft"):
            cd = view["civdraft"]
            if cd.get("cur") is not None and cd.get("cur") == view.get("mySlot"):
                pick = civpick.draft_pick(cd)
                if pick:
                    self.call("async:civdraft", {"id": gid, "pick": pick[0], "ability": pick[1]})
                    self.log.info("%s: nation draft %s%s", gid, pick[0], f" ({pick[1]})" if pick[1] else "")
            return
        if view.get("status") == "draft" and view.get("draft"):
            pick = brain.draft_pick(view["draft"], view["mySlot"])
            if pick:
                self.call("async:draft", {"id": gid, "abilityId": pick})
                self.log.info("%s: drafted %s", gid, pick)
            return
        S, me = view.get("state"), view.get("myIndex", -1)
        if view.get("status") != "playing" or not S or S.get("over") or me < 0 or S["cur"] != me or view.get("hold"):
            return

        def send(typ, params):
            # Rundenspiele broadcast the new view before the ack: it is already queued
            self.call("async:action", {"id": gid, "type": typ, "params": params})
            self.drain()
        if self.play_turn(S, me, gid, send, lambda: (self.views.get(gid) or {}).get("state"), brain):
            self.log.info("%s: turn played (round %s)", gid, S.get("round"))


class Matchmaker(Conn):
    """Ranked matchmaking: in the queue while the mode is "match" and no match game runs. Its
    socket is open only then (a bot has 3 sockets: the match game needs this one's)."""

    def __init__(self, mgr):
        super().__init__(mgr, "matchmaking")
        self.queued = False
        self.waiting = None
        self.socket_wait = 5.0       # no free socket: try again later rather than wait here
        self.next_try = 0.0
        self.thread = threading.Thread(target=self.run, daemon=True, name="matchmaking")

    def wanted(self):
        return bool(self.mgr.settings["match"]) and self.acc.is_bot \
            and not any(g.kind == "match" for g in self.mgr.active())

    def online(self):
        return self.slot and self.sio is not None and not self.closing

    def run(self):
        while True:
            want = self.wanted()
            if want and not self.online() and time.time() >= self.next_try:
                try:
                    self.connect()
                except Exception as e:  # noqa: BLE001 - no socket free, suspended, offline
                    wait = min(max(self.acc.limits.suspended_for(), 30.0), 600.0)
                    self.log.info("matchmaking not connected (%s), next try in %d s", e, wait)
                    self.next_try = time.time() + wait
            elif not want and self.online():
                if self.queued:
                    self.guarded(self.leave_queue)
                self.queued = False
                self.close()
                self.log.info("matchmaking socket closed")
            try:
                ev, data = self.next_event(2)
                self.handle(ev, data)
            except queue.Empty:
                pass
            if self.wanted() and self.online() and not self.queued:
                self.guarded(self.join_queue)

    def join_queue(self):
        res = self.call("match:join", {})
        self.queued = True
        self.log.info("%s", "match pending" if res.get("pending") else f"in the queue ({res.get('queued')} waiting)")

    def leave_queue(self):
        self.queued = False
        self.call("match:leave", {})
        self.log.info("left the queue")

    def handle(self, ev, data):
        if ev == "match:found":
            self.log.info("match found: %s", ", ".join(p.get("name", "?") for p in data.get("players", [])))
            self.call("match:accept", {"matchId": data["matchId"]})
        elif ev == "match:ready":
            self.mgr.start_live(match=data)
            self.guarded(self.leave_queue)
        elif ev == "match:cancelled":
            self.log.info("match cancelled: %s", (data or {}).get("reason"))
            if not (data or {}).get("requeued"):
                self.queued = False
        elif ev == "connect":
            self.queued = False          # the queue entry belongs to the old socket
        elif ev == "cmd:reconnect":
            self.guarded(self.reconnect)


class LogBuffer(logging.Handler):
    def __init__(self, n=300):
        super().__init__()
        self.lines = collections.deque(maxlen=n)
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))

    def emit(self, record):
        self.lines.append(self.format(record))


class Manager:
    """Settings, modes and all connections. tick() runs in the main thread."""

    def __init__(self, acc: Account, brain: Brain, settings_path=None, settings=None):
        self.acc, self.brain = acc, brain
        self.path = Path(settings_path) if settings_path else None
        saved = {}
        if self.path and self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.settings = clean_settings(settings or saved)
        self.lock = threading.RLock()
        self.live: list[LiveGame] = []
        self.refused = {}                # session id -> until when we don't join it again
        self.note = ""
        self.last_lobby_poll = self.last_host_try = self.last_auth_check = self.last_engine_check = 0.0
        self.rs = self.mm = None
        self.logs = LogBuffer()
        log.addHandler(self.logs)
        self.positions = None            # Positions: the bot's states, lost games for training

    ENGINE_CHECK_EVERY = 300     # seconds between looks at the server's engine version

    def check_engine(self):
        """Play on the engine the server runs: after a deploy new games use the new rules (the
        running Rundenspiele keep theirs). A version without a local copy keeps the old one."""
        self.last_engine_check = time.time()
        version = server_version(self.acc.url)
        brain = self.brain
        if not version or version == brain.current:
            return
        try:
            brain.on(version)
        except RuntimeError as e:
            log.error("the server runs engine %s, staying on %s: %s", version, brain.current, e)
            return
        log.info("the server runs engine %s (was %s): new games use it", version, brain.current)
        brain.current = version

    def start(self):
        """Log in and open the Rundenspiele and matchmaking connections."""
        self.check_engine()
        while True:
            try:
                self.acc.login()
                break
            except LimitError as e:
                wait = min(max(self.acc.limits.suspended_for(), 60.0), 600.0)
                log.warning("login held back (%s), next try in %d s", e, wait)
                time.sleep(wait)
        if not self.acc.is_bot:
            self.settings["match"] = False
        self.last_auth_check = time.time()
        if self.acc.token or self.acc.user:
            self.rs = Rundenspiele(self)
            self.rs.thread.start()
        if self.acc.is_bot:
            self.mm = Matchmaker(self)
            self.mm.thread.start()

    def run(self):
        self.start()
        while True:
            self.guarded_tick()
            time.sleep(3)

    def guarded_tick(self):
        try:
            self.tick()
        except Exception:  # noqa: BLE001
            log.exception("tick failed")

    # ---------------------------------------------------------------- live games
    def active(self):
        with self.lock:
            return [g for g in self.live if not g.done.is_set()]

    def start_live(self, **kw):
        g = LiveGame(self, **kw)
        with self.lock:
            self.live.append(g)
            ended = [x for x in self.live if x.done.is_set()]
            for x in ended[:-20]:        # keep the last 20 finished games for the panel
                self.live.remove(x)
        return g.start()

    def live_ended(self, g):
        if g.phase != "failed":
            return
        # "too many games" is the owner's bots together: nothing new for a while (no strike);
        # other limits: a short pause; any other failure of a hosted lobby: don't hammer
        wait = 900 if g.limit_code == "too_many_games" else 120 if g.limit_code else 60
        if g.kind == "host":
            self.note = g.note
            self.last_host_try = time.time() + wait
        elif g.kind == "join" and g.limit_code:
            self.last_lobby_poll = time.time() + wait

    def live_room(self, active):
        """Sockets left for live games: the account's, less Rundenspiele, matchmaking (while
        it queues) and the live games running."""
        used = (1 if self.rs else 0) + (1 if self.mm and self.mm.wanted() else 0) + len(active)
        return self.acc.limits.max_sockets - used

    def refuse(self, session_id, minutes=30):
        self.refused[session_id] = time.time() + minutes * 60

    def lobby_fit(self, s):
        """(why, hard) for the public lobby `s`: hard = it can't be joined, else only the join
        filters are against it. why None = fine. The list shows only the map and the human
        seats; the rest of the configuration is checked after joining (LiveGame.enter)."""
        j = self.settings["join"]
        if s.get("status") != "lobby":
            return "running", True
        if any(g.g and g.g.get("sessionId") == s.get("id") for g in self.active()):
            return "joined", True
        if s.get("playersCount", 0) >= s.get("maxPlayers", 0):
            return "full", True
        if str(s.get("mapKey")) not in MAP_GROUPS:
            return f"map {s.get('mapKey')}", True
        if self.acc.is_bot and not s.get("playerBots"):
            return "no player-bots", True
        if self.acc.is_bot and s.get("playerBotsFree") == 0:
            return "no room for bots", True
        if self.acc.is_bot and s.get("playerBotsForYou") is False:
            return "bot filter", True
        if s.get("maxPlayers", 0) > MAX_PLAYERS:
            return f"{s['maxPlayers']} seats", True
        if self.refused.get(s.get("id"), 0) > time.time():
            return "left before", False
        if MAP_GROUPS[str(s.get("mapKey"))] not in j["maps"]:
            return f"map {s.get('mapKey')}", False
        if s.get("maxPlayers", 0) > j["max_empires"]:
            return f"{s['maxPlayers']} seats", False
        return None, False

    def public_lobbies(self):
        return self.acc.get("/api/public-sessions").json()

    def tick(self):
        now, st = time.time(), self.settings
        if self.acc.limits.suspended_for():
            return                       # suspended: every request would be refused
        if now - self.last_auth_check > 600:
            self.last_auth_check = now
            if self.acc.check_login():
                for c in (self.rs, self.mm):
                    if c:
                        c.command("reconnect")
        if now - self.last_engine_check > self.ENGINE_CHECK_EVERY:
            self.check_engine()
        active = self.active()
        j, h = st["join"], st["host"]
        joined = [g for g in active if g.kind == "join"]
        room = self.live_room(active)
        if j["on"] and j["live"] and len(joined) < j["max_live"] and room > 0 and now - self.last_lobby_poll > 15:
            self.last_lobby_poll = now
            for s in self.public_lobbies():
                if not self.lobby_fit(s)[0]:
                    self.start_live(lobby=s)
                    room -= 1
                    break
        # hosted live games: per setup, so many open or running; lobbies nobody needs any
        # more (hosting off, setup removed, fewer wanted) are closed
        setups = {x["id"]: x for x in h["setups"] if x["kind"] == "live"}
        for sid in {g.setup_id for g in active if g.kind == "host"} | set(setups):
            mine = [g for g in active if g.kind == "host" and g.setup_id == sid]
            want = setups[sid]["count"] if h["on"] and sid in setups else 0
            waiting = [g for g in mine if g.phase in ("connecting", "lobby")]
            for g in waiting[max(0, want - (len(mine) - len(waiting))):]:
                g.leave("no longer hosted")
            if len(mine) < want and room > 0 and now - self.last_host_try > 20:
                self.last_host_try = now
                self.start_live(host_cfg=dict(setups[sid]))
                room -= 1

    # ---------------------------------------------------------------- panel API
    def status(self):
        rs = self.rs
        return {
            "account": {"name": self.acc.name, "isBot": self.acc.is_bot, "url": self.acc.url},
            "engine": self.brain.on(None).version, "agent": self.brain.spec
            + (f" (marathon: {self.brain.marathon_spec})" if getattr(self.brain, "marathon_agent", None) else ""),
            "settings": self.settings, "note": self.note,
            "live": [g.info() for g in reversed(self.live)],
            "rundenspiele": [{"id": s.get("id"), "joinCode": s.get("joinCode"), "status": s.get("status"),
                              "empires": (s.get("config") or {}).get("playerCount"),
                              "ranked": bool((s.get("config") or {}).get("ranked")),
                              "mode": mode_label(s.get("config") or {}),
                              "isHost": s.get("isHost"), "arena": is_arena(s),
                              "round": s.get("round"), "yourTurn": s.get("yourTurn"),
                              "waitingFor": s.get("waitingFor"), "mapKey": (s.get("config") or {}).get("mapKey"),
                              "players": [x.get("name") or ("KI" if x.get("kind") == "ki" else "–") for x in s.get("seats") or []]}
                             for s in (rs.mine if rs else [])],
            "queued": bool(self.mm and self.mm.queued),
            "arena": self.acc.arena,
            "log": list(self.logs.lines)[-80:],
        }

    def game_lists(self):
        lobbies = []
        for s in self.public_lobbies():
            if s.get("status") != "lobby":
                continue
            why, hard = self.lobby_fit(s)
            lobbies.append({"id": s.get("id"), "joinCode": s.get("joinCode"), "host": s.get("hostName"),
                            "mapKey": s.get("mapKey"), "players": s.get("playersCount"), "seats": s.get("maxPlayers"),
                            "playerBots": s.get("playerBots"), "why": why, "hard": hard})
        games = []
        if self.rs:
            for s in self.acc.async_list(max_age=60).get("open", []):
                cfg = s.get("config") or {}
                why, hard = self.rs.fit(s)
                games.append({"id": s.get("id"), "joinCode": s.get("joinCode"), "mapKey": cfg.get("mapKey"),
                              "mode": mode_label(cfg),
                              "status": s.get("status"), "empires": cfg.get("playerCount"),
                              "free": len(s.get("freeSeats") or []), "round": s.get("round"),
                              "host": next((x.get("name") for x in s.get("seats") or [] if x.get("userId")), None),
                              "playerBots": cfg.get("playerBots"), "why": why, "hard": hard})
        return {"lobbies": lobbies, "rundenspiele": games}

    def join(self, kind, gid):
        if kind == "live":
            s = next((x for x in self.public_lobbies() if x.get("id") == gid), None)
            if not s:
                raise ValueError("lobby not found")
            why, hard = self.lobby_fit(s)
            if hard:
                raise ValueError(why)
            self.refused.pop(gid, None)
            self.start_live(lobby=s, picked=True)
        elif kind == "async" and self.rs:
            self.rs.refused.pop(gid, None)
            self.rs.command("join", gid)
        else:
            raise ValueError("unknown game kind")

    def leave(self, kind, gid):
        if kind == "live":
            g = next((x for x in self.active() if x.id == gid), None)
            if not g:
                raise ValueError("game not found")
            g.leave("left by the panel")
        elif kind == "async" and self.rs:
            if any(s.get("id") == gid and is_arena(s) for s in self.rs.mine):
                raise ValueError("an arena game can only be resigned, not left")
            self.rs.command("leave", gid)
        else:
            raise ValueError("unknown game kind")

    def set_arena(self, on):
        """Take the bot into the arena or out of it (the server's flag, as the owner's switch
        under Meine Bots: the server pairs it while it polls its game list)."""
        if not self.acc.is_bot:
            raise ValueError("the arena is for bot accounts only")
        r = self.acc.post("/api/auth/bot/arena", json={"arenaLadderOptIn": bool(on)})
        if r.status_code == 404:
            raise ValueError("this server has no arena switch for bots yet: opt in on the website (Meine Bots)")
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if not r.ok:
            raise ValueError(f"arena not switched: {body.get('error') or r.status_code}")
        self.acc.arena = bool(body.get("arenaLadderOptIn", on))
        log.info("arena %s", "on: paired with other bots while it polls" if self.acc.arena else "off")
        return self.acc.arena

    def update_settings(self, raw):
        new = clean_settings(raw, self.settings)
        if new["match"] and not self.acc.is_bot:
            raise ValueError("matchmaking is for bot accounts only")
        self.settings = new
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(new, indent=2), encoding="utf-8")
        log.info("settings saved (join %s, host %s, matchmaking %s)", *("on" if x else "off" for x in
                 (new["join"]["on"], new["host"]["on"], new["match"])))
        if self.rs:
            self.rs.command("poll")
        return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="online.env")
    ap.add_argument("--agent", default="teacher")
    ap.add_argument("--settings", default="runs/online-settings.json", help="where the panel settings are saved")
    ap.add_argument("--port", type=int, default=8765, help="control panel on http://127.0.0.1:PORT")
    ap.add_argument("--no-panel", action="store_true", help="run with the saved settings, no control panel")
    ap.add_argument("--open", action="store_true", help="open the control panel in the browser")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="where a ckpt: network runs (auto: the GPU if there is one)")
    ap.add_argument("--marathon-agent", default=None,
                    help="network for marathon games (e.g. the production one when --agent is weaker there)")
    ap.add_argument("--positions", default="runs/online_positions",
                    help="save the bot's positions here, lost games for train_ppo --loss-dir ('' = off)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    env = read_env(args.config)
    # the engine the server runs; without a local copy (or unreadable) the default one, and
    # Manager.check_engine tries again
    version, engine_dir = server_version(env["HOCHCIV_URL"]), None
    try:
        engine_dir = version and engine_dir_of(version)
    except RuntimeError as e:
        log.error("%s, starting on the default engine", e)
    brain = Brain(args.agent, engine_dir=engine_dir, device=args.device, marathon_spec=args.marathon_agent)
    log.info("engine %s, agent %s on %s%s", brain.version, args.agent, brain.device,
             f", marathon games: {args.marathon_agent}" if brain.marathon_agent else "")
    acc = Account(env["HOCHCIV_URL"], env.get("HOCHCIV_USER"), env.get("HOCHCIV_PASSWORD"),
                  token=env.get("HOCHCIV_TOKEN"), name=env.get("HOCHCIV_NAME"))
    mgr = Manager(acc, brain, args.settings)
    if args.positions:
        mgr.positions = Positions(args.positions)
        mgr.positions.prune()
    if not args.no_panel:
        from .panel import serve
        serve(mgr, args.port, open_browser=args.open)
    mgr.run()


if __name__ == "__main__":
    threading.current_thread().name = "main"
    main()
