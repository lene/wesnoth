# Playing Wesnoth from Python

Lets a Python program play the human side of Wesnoth campaign scenarios, without graphics for training or in the
normal game for watching. Based on Wesnoth 1.18.8. Linux only.

## Build

Run all of these from the top folder of the repository, not from `rl`. On Ubuntu 24.04:

    git checkout claude/project-thread-isbexi
    sudo apt-get install cmake ninja-build g++ gettext libboost-all-dev libsdl2-dev libsdl2-image-dev \
        libsdl2-mixer-dev libvorbis-dev libpango1.0-dev libcairo2-dev libfontconfig1-dev \
        libcurl4-openssl-dev libssl-dev libreadline-dev
    git submodule update --init src/modules/lua
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_SERVER=OFF -DENABLE_CAMPAIGN_SERVER=OFF \
        -DENABLE_TESTS=OFF -DENABLE_NLS=OFF
    ninja -C build

This leaves the game in `build/wesnoth`. If you see "does not appear to contain CMakeLists.txt", you are in the wrong
folder.

Playing needs only Python's standard library. Training, and playing with a trained network, need PyTorch:

    python3 -m venv ~/wesnoth-venv && ~/wesnoth-venv/bin/pip install numpy torch

The Python code uses `build/wesnoth`; set `WESNOTH_EXE` to use another one. It never
touches your own Wesnoth settings or saves.

## Use

From the top folder of the repository:

    cd rl
    python3 play.py Two_Brothers/01_Rooting_Out_a_Mage                      # random moves, no graphics
    python3 play.py Two_Brothers/01_Rooting_Out_a_Mage --gui --delay 300    # watch in the normal game
    python3 play.py Two_Brothers/01_Rooting_Out_a_Mage --record out.jsonl   # record the built-in AI
    python3 play.py --watch replay.gz                                       # watch a saved replay
    python3 check.py --games 100 --out /tmp/check                           # many games, checked for hidden-unit leaks
    python3 benchmark.py --out result.json                                  # speed, and how often the built-in AI wins
    python3 -m unittest discover -s tests

Watching opens a 3200x2000 window, zoomed out one step, with accelerated moves at 4x. The game's own Preferences change this for one session;
`GUI_PREFERENCES` in `wesnoth_rl/game.py` changes the defaults.

`wesnoth_rl/random_policy.py` is the smallest example of a policy: it gets a request and returns an action.

### Training

Use the Python that has PyTorch:

    python3 train.py out/tiny --scenarios RL_Test/rl_tiny --rounds 120      # stops and continues without losing progress
    python3 train.py out/tiny --evaluate 200                                # win rate of the latest network
    python3 play.py RL_Test/rl_tiny --policy out/tiny/latest.pt --gui       # watch it play

To start from a copy of the built-in AI instead of from nothing:

    python3 record.py out/recordings --games 1000                           # the built-in AI plays the training scenarios
    python3 imitate.py out/imitation out/recordings                         # learn to predict its moves
    python3 train.py out/better --start out/imitation/latest.pt --sharpness 1.5 --progress 0 \
        --rate 1e-4 --entropy 0.003 --games 192 --passes 2 --batch 512 --scenarios Two_Brothers/01_Rooting_Out_a_Mage

A scenario is played on the difficulty Wesnoth calls NORMAL, unless its name ends in `@` and a number: `The_South_Guard/01_Born_to_the_Banner@3` is
the third one in the campaign menu. This needs a game built from this branch.

With `--easier`, the scenarios in `goals/easier.json` start closer to their goal, or with fewer or weaker enemies. The start moves back to the real one as
the bot wins more. `log.jsonl` shows these games separately, and one game in eight always uses the real start.

`RL_Test/rl_tiny` is a tiny made-up battle that only serves to find bugs in the training code.

`aws/run.py` runs `benchmark.py` on one AWS spot machine and terminates it afterwards. `aws/iam-policy.json` holds the
permissions it needs.

### Training on AWS

`aws/infrastructure.yaml` is a CloudFormation template for region eu-west-3. It creates a bucket for the progress and an
Auto Scaling group that replaces the machine when AWS takes it back. Then:

    aws/group.py start tiny -- --scenarios RL_Test/rl_tiny --rounds 120
    aws/group.py start better --network out/better/latest.pt -- --progress 0 ...  # goes on from a network made here
    aws/group.py status --log 2000
    aws/group.py fetch out/tiny
    aws/group.py stop

Limits on the cost: at most one machine, spot only, at most $0.20 per hour, and AWS stops the group two days after the
start at the latest. `aws/worker.py`, which runs on the machine, stops the group earlier when training is finished, after
three starts in a row without a finished round, and when no end date is set.

## How it works

The add-on `addon/rl_bridge` prints what the side can see as JSON on stdout. It then waits for the answer on a named pipe.
`wesnoth_rl/game.py` is the other end; `bridge.lua` lists the messages.

- **Observation:** terrain, items and labels on the map, visible units, reachable hexes, possible attacks with the odds that the attack window shows, gold, recruits,
  recall list, villages, time of day now and in the next five turns, and fog. Units come with their abilities, weapon
  specials and loyalty. Unit stats come separately and only when they change.
- **Goals:** `goals/scenarios.json` maps the objectives shown on screen to goals such as "defeat", "reach" or "keep alive".
  Objectives not listed there arrive with type "unknown".
- **Choices:** story choices, other dialogs and level-ups arrive as a list of options.
- **Memory:** `wesnoth_rl/memory.py` keeps where enemies were seen last, until the side sees them again or sees them die.
- **Danger:** for every hex a unit can move to or attack from, the network sees which visible enemies could strike there
  next turn, and how much damage they would do on average.
- **Network:** `wesnoth_rl/encode.py` turns an observation into numbers. Units and terrain are described by their stats,
  never by name. A network saved before some inputs existed still loads, and plays as before until it has learned to
  use them. `wesnoth_rl/network.py` scores every legal action.
- **Learning:** `train.py` uses PPO. The reward is winning or losing, plus changes in progress towards the goal.
- **Recordings:** each action of the built-in AI is preceded by what the side could see at that moment.

## Changes to the engine

- `src/scripting/lua_team.cpp`: `proxy_controller` lets an AI play a side that still counts as human. If the side were
  set to "ai", Wesnoth would report wins as defeats.
- `src/ai/actions.cpp`, `src/ai/default/ca.cpp`: an "ai action" event before each AI action, for the recordings.
- `src/actions/advancement.cpp`: such a side chooses its own level-ups instead of always getting the first option.
- `src/game_initialization/playcampaign.cpp`: without graphics, replays are saved after defeats too.

## Known gaps

- Later scenarios started directly lack the veterans and gold a player would bring.
- Right-click menu actions that some scenarios add are not available to the program.
- When the built-in AI is recorded, its answers to dialogs are random and are not in the recording.
- The network does not learn story choices and level-ups yet. It picks those at random.
- `--seed` only fixes the random policy. Wesnoth's own dice still differ between games.
- Recruit options come without movement costs, defense or resistances. Those are known once a unit is on the map.
