"""Runs one game of Wesnoth and exchanges observations and actions with it.

    with Game("Two_Brothers", "01_Rooting_Out_a_Mage") as game:
        while (request := game.next_request()) is not None:
            game.reply(my_policy(request))
        print(game.result)
"""
import errno
import gzip
import hashlib
import json
import os
import select
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .goals import current_goals
from .memory import Memory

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


def watch_replay(path):
    """Opens a saved replay in the normal game and returns when the window is closed."""
    user_dir = make_user_dir({"mode": "off"}, gui=True)
    try:
        saves = user_dir / "data" / "saves"
        saves.mkdir(parents=True)
        shutil.copy(path, saves / "replay.gz")
        subprocess.run(command(user_dir) + ["--load", "replay.gz", "--with-replay"])
    finally:
        shutil.rmtree(user_dir, ignore_errors=True)


class Game:
    """mode "policy": we choose the actions. mode "record": the built-in AI plays, we watch."""

    def __init__(self, campaign, scenario, mode="policy", *, exe=None, gui=False, delay_ms=0,
                 audit=False, replay_to=None, timeout=60, on_message=None, ease=0, difficulty=None):
        """`ease`: from 0, the real start, to 100, the start closest to the goal. Only for scenarios in EASIER.
        `difficulty`: from 1, the first one in the campaign menu. None is what Wesnoth calls "NORMAL"; its place in the menu
        and its name differ between campaigns."""
        self.key = f"{campaign}/{scenario}"
        self.mode, self.gui, self.timeout = mode, gui, timeout
        self.replay_to, self.on_message = replay_to, on_message
        self.map, self.unit_stats, self.recruit_stats = None, {}, {}
        self.memory = Memory()
        self.start = self.result = self.last_result = self.replay = None
        self._buffer, self._waiting = b"", False

        settings = {"mode": mode, "gui": gui, "delay_ms": delay_ms, "audit": audit}
        if ease:
            settings.update(easier=EASIER[self.key], ease=ease)
        self.dir = make_user_dir(settings, gui)
        self._pipe = self.dir / "data" / "data" / "add-ons" / "rl_bridge" / "pipe.lua"
        os.mkfifo(self._pipe)
        self._cache = _shared_cache(campaign, difficulty)
        if self._cache and self._cache.exists():
            shutil.copytree(self._cache, self.dir / "cache")
        cmd = command(self.dir, exe) + ["--campaign", campaign, "--campaign-scenario", scenario, "--campaign-skip-story"]
        if difficulty:
            cmd += ["--campaign-difficulty", str(difficulty)]
        if not gui:
            cmd += ["--nogui", "-m"]  # without -m, --nogui stops before the campaign starts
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

    def next_request(self):
        """The next observation or choice that needs a reply, or None when the game is over."""
        if self._waiting:
            raise GameError("reply() first")
        while self.result is None:
            # A person watching may take their time with dialogs.
            line = self._read_line(24 * 3600 if self.gui else self.timeout)
            if line is None:
                raise GameError(f"{self.key}: no answer for {self.timeout} s\n{self.log_tail()}")
            if not line.startswith(b"RL "):
                continue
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
                self.unit_stats[message["id"]] = message
            elif kind == "recruit":
                self.recruit_stats[message["type"]] = message
            elif kind == "died":
                self.memory.died(message["id"])
            elif kind == "res":
                self.last_result = message
            elif kind == "choice" or kind == "obs" and not message.get("demo"):
                self._waiting = True
                if kind == "obs":
                    message["goals"] = current_goals(self.key, message, self.map)
                    message["out_of_sight"] = self.memory.recall(message)
                return message
            elif kind == "end":
                self.result = message
                self._collect_replay()
        return None

    def reply(self, action):
        """`action` is ("move", x1, y1, x2, y2), ("attack", x1, y1, x2, y2[, weapon]), ("recruit", type, x, y),
        ("recall", unit id, x, y), ("stop", x, y) to end the moves of one unit, or ("end",); for a choice, the number of the option, from 1."""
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
                    shutil.copy(path, self.replay_to)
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
