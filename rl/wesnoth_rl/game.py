"""Runs one game of Wesnoth and exchanges observations and actions with it.

    with Game("Two_Brothers", "01_Rooting_Out_a_Mage") as game:
        while (request := game.next_request()) is not None:
            game.reply(my_policy(request))
        print(game.result)

After a victory, game.next_scenario() goes on with the campaign, with the gold and units that are left. The next
scenario can also be kept with game.save_start(path) and played later, as often as you like, with Game(..., start=path).
"""
import errno
import gzip
import hashlib
import json
import os
import re
import select
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .goals import current_goals
from .memory import Memory
from .notebook import named_places

ROOT = Path(__file__).resolve().parent.parent.parent
ADDONS = ROOT / "rl" / "addon"
EASIER = json.loads((ROOT / "rl" / "goals" / "easier.json").read_text())  # scenarios that can start closer to the goal


class GameError(RuntimeError):
    """The game crashed, hung or could not be started."""


def _lua(value):
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "{" + ",".join(_lua(v) for v in value) + "}"
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}={_lua(v)}" for k, v in value.items()) + "}"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return str(int(value))


def read_stats(message):
    """Lua cannot tell an empty table from an empty list. Some helper units that dialogs create cannot move anywhere."""
    for key in ("move_cost", "defense"):
        message[key] = message[key] or {}
    return message


def words(text):
    return re.findall(r"\w+", text.lower())


# For watching: a window of this size, and "Accelerated moves" switched on.
# At this size Wesnoth draws everything at 2x. tile_size (default 72) zooms the map out, so hexes appear at about 1.4x.
# It is rounded to one of the zoom_levels in data/game_config.cfg. Drawing at 1x with font_scale=150 cuts off text.
GUI_PREFERENCES = """\
fullscreen=no
maximized=no
xresolution=3200
yresolution=2000
tile_size=52
turbo=yes
turbo_speed=4
"""


def make_user_dir(settings, gui=False):
    """A throw-away Wesnoth profile with our add-ons, so that your own settings and saves are never touched."""
    user_dir = Path(tempfile.mkdtemp(prefix="wesnoth-rl-"))
    addons = user_dir / "data" / "data" / "add-ons"
    shutil.copytree(ADDONS, addons)
    settings_file = addons / "rl_bridge" / "settings.lua"
    settings_file.write_text(("return " + _lua(settings)).ljust(200))
    os.utime(settings_file, (0, 0))  # Wesnoth rebuilds its cache when the size or age of files changes
    (user_dir / "config").mkdir()
    (user_dir / "config" / "preferences").write_text(
        'sp_modifications="rl_bridge"\nsave_replays=yes\nauto_save_max=1\n' + (GUI_PREFERENCES if gui else "turbo=no\n"))
    return user_dir


def _shared_cache(campaign, difficulty):
    """Where games of one campaign get Wesnoth's parsed data files from, or None.

    Games never use this directory directly: two games writing to one cache can corrupt it."""
    if any(f"id={campaign}\n" in main.read_text() for main in ADDONS.glob("*/_main.cfg")):
        return None  # Wesnoth does not find the scenarios of an add-on campaign when started with a copied cache
    newest = max(p.stat().st_mtime_ns for p in ADDONS.rglob("*"))
    key = hashlib.sha256(f"{ROOT}/{campaign}/{difficulty}/{newest}".encode()).hexdigest()[:16]
    return Path(os.environ.get("WESNOTH_CACHE", Path(tempfile.gettempdir()) / "wesnoth-rl-cache")) / key


def _publish_cache(user_dir, shared):
    if shared is None or shared.exists():
        return
    shared.parent.mkdir(parents=True, exist_ok=True)
    copy = Path(tempfile.mkdtemp(prefix="new-", dir=shared.parent))
    shutil.copytree(user_dir / "cache", copy, dirs_exist_ok=True)
    try:
        copy.rename(shared)
    except OSError:  # another game was faster
        shutil.rmtree(copy, ignore_errors=True)


def command(user_dir, exe=None):
    exe = exe or os.environ.get("WESNOTH_EXE") or ROOT / "build" / "wesnoth"
    return [str(exe), "--data-dir", str(ROOT), "--userdata-dir", str(user_dir / "data"),
            "--userconfig-dir", str(user_dir / "config"),
            "--usercache-dir", str(user_dir / "cache"),
            "--no-log-to-file", "--nosound", "--nobanner"]


def _facts(start):
    """The file next to a start that says which scenario it is and what has been said before."""
    return Path(f"{start}.json")


def watch_replay(path, story=False, linger=5):
    """Plays a saved replay in the normal game. Returns `linger` seconds after it is over, or when the window is closed.

    Without `story`, messages of the story appear as chat lines instead of windows that wait for a click."""
    user_dir = make_user_dir({"mode": "watch", "story": story}, gui=True)
    try:
        saves = user_dir / "data" / "saves"
        saves.mkdir(parents=True)
        shutil.copy(path, saves / "replay.gz")
        with subprocess.Popen(command(user_dir) + ["--load", "replay.gz", "--with-replay"], stdout=subprocess.PIPE,
                              env={**os.environ, "WESNOTH_AUTOPLAY_REPLAY": "1"}) as process:
            try:
                for line in process.stdout:
                    if line.startswith(b"RL "):
                        message = json.loads(line[3:])
                        print(f"  {message['result']} on turn {message['turn']}", flush=True)
                        try:
                            process.wait(linger)
                        except subprocess.TimeoutExpired:
                            pass
                        break
            finally:
                process.terminate()
    finally:
        shutil.rmtree(user_dir, ignore_errors=True)


class Game:
    """mode "policy": we choose the actions. mode "record": the built-in AI plays, we watch."""

    def __init__(self, campaign, scenario, mode="policy", *, exe=None, gui=False, delay_ms=0,
                 audit=False, replay_to=None, timeout=60, on_message=None, ease=0, start=None,
                 difficulty=None, notebook=None):
        """`ease`: from 0, the real start, to 100, the start closest to the goal. Only for scenarios in EASIER.
        `start`: a file from save_start() of an earlier game that won the scenario before this one.
        `difficulty`: from 1, the first one in the campaign menu. None is what Wesnoth calls "NORMAL", also in campaigns
        without that difficulty: there it is whatever their files do when no other difficulty is set. In Two Brothers
        that is the same as 2, "Challenging". With `start`, the difficulty is that of the earlier game.
        `notebook`: a Notebook of this scenario. It is up to the caller to save it after the game."""
        self.key = f"{campaign}/{scenario}"
        self.mode, self.gui, self.timeout = mode, gui, timeout
        self.replay_to, self.on_message = replay_to, on_message
        self.map, self.unit_stats, self.recruit_stats = None, {}, {}
        self.memory, self.notebook = Memory(), notebook
        self.start = self.result = self.last_result = self.replay = None
        self.heard = set()  # every word of the story so far, also from the scenarios before this one
        self._buffer, self._waiting = b"", False

        if start:
            facts = json.loads(_facts(start).read_text())
            if facts["scenario"] != self.key:
                raise ValueError(f"{start} is a start of {facts['scenario']}, not of {self.key}")
            self.heard, difficulty = set(facts["heard"]), facts["difficulty"]
        self.difficulty = difficulty
        settings = {"mode": mode, "gui": gui, "delay_ms": delay_ms, "audit": audit}
        if ease:
            settings.update(easier=EASIER[self.key], ease=ease)
        self.dir = make_user_dir(settings, gui)
        self._pipe = self.dir / "data" / "data" / "add-ons" / "rl_bridge" / "pipe.lua"
        os.mkfifo(self._pipe)
        self._cache = _shared_cache(campaign, difficulty)
        if self._cache and self._cache.exists():
            shutil.copytree(self._cache, self.dir / "cache")
        cmd = command(self.dir, exe)
        if start:
            saves = self.dir / "data" / "saves"
            saves.mkdir()
            shutil.copy(start, saves / "start.gz")
            cmd += ["--load", "start.gz"]
        else:
            cmd += ["--campaign", campaign, "--campaign-scenario", scenario, "--campaign-skip-story"]
            if difficulty:
                cmd += ["--campaign-difficulty", str(difficulty)]
        if not gui:
            # --nogui alone is refused. With -m the campaign starts first, but a saved game would never be loaded.
            cmd += ["--nogui", *(["--plugin", str(ADDONS / "idle_plugin.lua")] if start else ["-m"])]
        # Goals are matched against the English text.
        env = dict(os.environ, LANG="C.UTF-8", LANGUAGE="en_US")
        self._stderr = open(self.dir / "stderr.log", "wb")
        self._process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self._stderr, env=env)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read_line(self, timeout):
        """One line of output; None on timeout. Raises GameError if the game has gone."""
        fd, deadline = self._process.stdout.fileno(), time.monotonic() + timeout
        while b"\n" not in self._buffer:
            ready, _, _ = select.select([fd], [], [], max(0, deadline - time.monotonic()))
            if not ready:
                return None
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                raise GameError(f"{self.key}: Wesnoth stopped (exit code {self._process.wait()})\n{self.log_tail()}")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        return line

    def _next_message(self):
        """Reads one message, remembers what it says and returns it."""
        while True:
            # A person watching may take their time with dialogs.
            line = self._read_line(24 * 3600 if self.gui else self.timeout)
            if line is None:
                raise GameError(f"{self.key}: no answer for {self.timeout} s\n{self.log_tail()}")
            if line.startswith(b"RL "):
                break
        message = json.loads(line[3:])
        if self.on_message:
            self.on_message(message)
        kind = message["t"]
        if kind == "error":
            raise GameError(f"{self.key}: {message['message']}")
        if kind == "start":
            self.start = message
            _publish_cache(self.dir, self._cache)
        elif kind == "map":
            self.map = message
        elif kind == "stats":
            self.unit_stats[message["id"]] = read_stats(message)
        elif kind == "recruit":
            self.recruit_stats[message["type"]] = message
        elif kind == "died":
            self.memory.died(message["id"])
        elif kind == "heard":
            self.heard.update(words(message["message"]))
        elif kind == "res":
            self.last_result = message
        elif kind == "end":
            self.result = message
            self._collect_replay()
        return message

    def next_request(self):
        """The next observation or choice that needs a reply, or None when the scenario is over."""
        if self._waiting:
            raise GameError("reply() first")
        while self.result is None:
            message = self._next_message()
            if message["t"] == "choice" or message["t"] == "obs" and not message.get("demo"):
                self._waiting = True
                seen = message if message["t"] == "obs" else message["state"]
                seen["goals"] = current_goals(self.key, seen, self.map, self.unit_stats)
                seen["out_of_sight"] = self.memory.recall(seen)
                seen["named_places"] = named_places(seen, self.map, self.memory.visited)
                if self.notebook:
                    seen["notebook"] = self.notebook.look(seen, self.map)
                return message
        return None

    def reply(self, action):
        """`action` is ("move", x1, y1, x2, y2), ("attack", x1, y1, x2, y2[, weapon]), ("recruit", type, x, y),
        ("recall", unit id, x, y), ("stop", x, y) to end the moves of one unit, ("menu", id, x, y) for a right-click
        action of the scenario, or ("end",); for a choice, the number of the option, from 1."""
        if not self._waiting:
            raise GameError("nothing to reply to")
        self._waiting = False
        text = ("return " + _lua([action] if isinstance(action, int) else action)).encode()
        deadline = time.monotonic() + self.timeout
        while True:  # a plain open() would block forever if the game had died
            try:
                fd = os.open(self._pipe, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError as error:
                if error.errno != errno.ENXIO:
                    raise
            if self._process.poll() is not None or time.monotonic() > deadline:
                raise GameError(f"{self.key}: Wesnoth no longer reads actions\n{self.log_tail()}")
            time.sleep(0.0001)
        with open(fd, "wb") as pipe:
            pipe.write(text)

    def next_scenario(self):
        """After a victory: goes on with the next scenario of the campaign. False if there is none."""
        if not self.result or self.result["result"] != "victory":
            raise GameError("only a victory leads to the next scenario")
        if self.result["next"] in ("", "null"):
            return False
        self.key = f"{self.key.split('/')[0]}/{self.result['next']}"
        self.map, self.unit_stats, self.recruit_stats, self.memory, self.notebook = None, {}, {}, Memory(), None
        self.start = self.result = self.last_result = self.replay = None
        return True

    def save_start(self, path):
        """After next_scenario(): keeps the start of the new scenario, with the gold and the units that were carried over,
        and what has been said so far. Works until the first reply()."""
        while self.start is None:
            if self._next_message()["t"] in ("choice", "obs", "end"):
                raise GameError(f"{self.key}: asked for something before the start")
        # Wesnoth writes this save just before the scenario starts.
        saves = [p for p in self.dir.glob("data/saves/**/*.gz") if "replay" not in p.name.lower()]
        newest = max(saves, key=lambda p: p.stat().st_mtime_ns)
        with gzip.open(newest, "rt", errors="replace") as f:
            if f'next_scenario="{self.key.split("/")[1]}"' not in f.read():
                raise GameError(f"{self.key}: {newest.name} is not the start of this scenario")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _facts(path).write_text(json.dumps({"scenario": self.key, "difficulty": self.difficulty, "heard": sorted(self.heard)}))
        shutil.copy(newest, f"{path}.new")
        os.replace(f"{path}.new", path)

    def _collect_replay(self):
        """Wesnoth writes the replay shortly after the scenario ends."""
        if not self.replay_to:
            return
        deadline = time.monotonic() + (3600 if self.gui else 20)
        while time.monotonic() < deadline:
            for path in self.dir.glob("data/saves/**/*eplay*.gz"):
                try:
                    data = gzip.decompress(path.read_bytes())
                except (EOFError, OSError):
                    continue  # still being written
                if b"[/replay]" in data:
                    Path(self.replay_to).parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(path, self.replay_to)  # not to find it again after the next scenario
                    self.replay = str(self.replay_to)
                    return
            if self._process.poll() is not None:
                break
            time.sleep(0.05)

    def log_tail(self, lines=15):
        self._stderr.flush()
        text = (self.dir / "stderr.log").read_text(errors="replace")
        return "\n".join(text.splitlines()[-lines:])

    def errors(self):
        """Different errors Wesnoth logged, without time stamps. Missing graphics don't count."""
        text = (self.dir / "stderr.log").read_text(errors="replace")
        found = {line.split(" error ", 1)[1] for line in text.splitlines() if " error " in line}
        return sorted(e for e in found if not e.startswith(("halo:", "display:")))

    def close(self):
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        self._process.stdout.close()
        self._stderr.close()
        shutil.rmtree(self.dir, ignore_errors=True)
