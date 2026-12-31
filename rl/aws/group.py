#!/usr/bin/env python3
"""Start, watch and stop training on AWS. Set up aws/infrastructure.yaml first.

  aws/group.py start tiny -- --scenarios RL_Test/rl_tiny --rounds 120     ends after two days at the latest
  aws/group.py start big --machine c8g.8xlarge -- ...                     32 cores instead of 16
  aws/group.py start big --learn-on-gpu -- ...                            16 cores play while a small GPU machine learns
  aws/group.py change big --add A/1 --drop B/2                            other scenarios, while it goes on (with --learn-on-gpu)
  aws/group.py status
  aws/group.py fetch out/tiny
  aws/group.py stop
  aws/group.py --group wesnoth-ai-2 ...                                   the same for a second stack, see Name in infrastructure.yaml
"""
import argparse
import itertools
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

GROUP, GPU_GROUP, REGION = "wesnoth-ai", "wesnoth-ai-gpu", "eu-west-3"
MAX_HOURS = 48
GOALS = Path(__file__).resolve().parent.parent / "goals"


def use(name):
    """Makes everything here work with the groups of another stack."""
    global GROUP, GPU_GROUP
    GROUP, GPU_GROUP = name, f"{name}-gpu"


def aws(*args):
    # One host name for all buckets, because access can be limited by host.
    config = tempfile.NamedTemporaryFile("w", suffix=".ini")
    config.write("[default]\ns3 =\n  addressing_style = path\n")
    config.flush()
    done = subprocess.run(["aws", "--region", REGION, "--output", "json", *args], capture_output=True, text=True,
                          env={**os.environ, "AWS_CONFIG_FILE": config.name})
    if done.returncode:
        raise SystemExit(f"aws {args[0]} {args[1]}: {done.stderr.strip()}")
    return json.loads(done.stdout or "{}")


def group(name=None):
    name = name or GROUP
    found = aws("autoscaling", "describe-auto-scaling-groups", "--auto-scaling-group-names", name)["AutoScalingGroups"]
    if not found:
        raise SystemExit(f"there is no group {name}: create or update the stack from aws/infrastructure.yaml first")
    return found[0]


def groups():
    """Those that exist. The one that learns comes first, because it can start the one that plays."""
    return [g["AutoScalingGroupName"] for g in sorted(aws(
        "autoscaling", "describe-auto-scaling-groups", "--auto-scaling-group-names", GROUP, GPU_GROUP)["AutoScalingGroups"],
        key=lambda g: g["AutoScalingGroupName"] != GPU_GROUP)]


def set_machines(name, count):
    aws("autoscaling", "set-desired-capacity", "--auto-scaling-group-name", name, "--desired-capacity", str(count))


def bucket_of(info):
    return next(t["Value"] for t in info["Tags"] if t["Key"] == "bucket")


def read(bucket, key):
    with tempfile.NamedTemporaryFile() as file:
        found = aws("s3api", "list-objects-v2", "--bucket", bucket, "--prefix", key).get("Contents", [])
        if not any(o["Key"] == key for o in found):
            return None
        aws("s3api", "get-object", "--bucket", bucket, "--key", key, file.name)
        return Path(file.name).read_bytes()


def write(bucket, key, data):
    with tempfile.NamedTemporaryFile() as file:
        file.write(data)
        file.flush()
        aws("s3api", "put-object", "--bucket", bucket, "--key", key, "--body", file.name)


def ends(name):
    actions = aws("autoscaling", "describe-scheduled-actions", "--auto-scaling-group-name", name)
    return next((a["StartTime"] for a in actions["ScheduledUpdateGroupActions"] if a["ScheduledActionName"] == "end"), None)


def machine_types(info):
    return [o["InstanceType"] for o in info["MixedInstancesPolicy"]["LaunchTemplate"]["Overrides"]]


def choose_machine(bucket, wanted, seconds=90):
    """Asks the function ChooseMachine in infrastructure.yaml for another machine type and waits until it is set."""
    if machine_types(group()) == [wanted]:
        return
    write(bucket, f"machine-type/{wanted}", b"")
    tries = time.monotonic() + seconds
    while machine_types(group()) != [wanted]:
        if time.monotonic() > tries:
            raise SystemExit(f"the machine type is still {machine_types(group())}, not starting. Is {wanted} in MachineTypes of "
                             f"the stack? The log group /aws/lambda/{GROUP}-choose-machine says more")
        time.sleep(3)


def start(args):
    info = group()
    used = [GROUP, GPU_GROUP] if args.learn_on_gpu else [GROUP]
    if any(group(name)["DesiredCapacity"] for name in groups()):
        raise SystemExit("training is already running")
    if not 0 < args.hours <= MAX_HOURS:
        raise SystemExit(f"--hours must be at most {MAX_HOURS}")
    bucket = bucket_of(info)
    choose_machine(bucket, args.machine)
    end = (datetime.now(timezone.utc) + timedelta(hours=args.hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    # The end date first: without it, no machine may start.
    for name in used:
        group(name)
        aws("autoscaling", "put-scheduled-update-group-action", "--auto-scaling-group-name", name,
            "--scheduled-action-name", "end", "--start-time", end, "--desired-capacity", "0")
        if not ends(name):
            raise SystemExit("AWS did not store the end date, not starting")
    if args.network:
        if read(bucket, f"runs/{args.name}/latest.pt"):
            raise SystemExit(f"{args.name} already has a network, choose another name")
        write(bucket, f"runs/{args.name}/latest.pt", args.network.read_bytes())
    if args.starts:
        write(bucket, f"runs/{args.name}/starts.tar", args.starts.read_bytes())
    run = {"name": args.name, "branch": args.branch, "arguments": args.arguments}
    if args.learn_on_gpu:
        learner = {**run, "arguments": [*args.arguments, "--play-at", f"s3://{bucket}/runs/{args.name}"]}
        write(bucket, "learner.json", json.dumps(learner).encode())
        write(bucket, f"runs/{args.name}/attempts-player", b"0")
        write(bucket, f"runs/{args.name}/over", b"")
        write(bucket, f"runs/{args.name}/plan.json", b"")  # what change has asked for earlier: the scenarios given now count
        run.update(program="player.py", arguments=[])
    write(bucket, "run.json", json.dumps(run).encode())
    write(bucket, f"runs/{args.name}/attempts", b"0")
    for name in used:
        set_machines(name, 1)
    print("started", args.name, "- ends at the latest", end)


def status(args):
    bucket = bucket_of(group())
    for name in groups():
        info = group(name)
        print(name, "| machines wanted:", info["DesiredCapacity"], "of at most", info["MaxSize"], "| type:", *machine_types(info), "| end date:", ends(name))
        for i in info["Instances"]:
            print(" ", i["InstanceId"], i["InstanceType"], i["AvailabilityZone"], i["LifecycleState"])
        for a in aws("autoscaling", "describe-scaling-activities", "--auto-scaling-group-name", name,
                     "--max-items", "5")["Activities"]:
            print(" ", a["StartTime"], a["StatusCode"], a["Description"], a.get("StatusMessage", "")[:200])
    run = read(bucket, "run.json")
    if run:
        run = json.loads(run)
        print("run:", run["name"], *run["arguments"])
        log = read(bucket, f"runs/{run['name']}/log.jsonl")
        print(*(log or b"no finished round yet").decode().splitlines()[-3:], sep="\n")
        attempts = read(bucket, f"runs/{run['name']}/attempts")
        print("starts without a finished round:", (attempts or b"0").decode())
        for whose in ("", "-player") if args.log else ():
            print((read(bucket, f"runs/{run['name']}/machine{whose}.log") or b"").decode()[-args.log:])


def change(args):
    """Another choice of scenarios for a run with --learn-on-gpu, while it goes on."""
    bucket = bucket_of(group())
    learner = json.loads(read(bucket, "learner.json") or b"{}")
    if learner.get("name") != args.name:
        raise SystemExit(f"{args.name} is not the last run with --learn-on-gpu in {GROUP}")
    old = json.loads(read(bucket, f"runs/{args.name}/plan.json") or b"{}")
    if not old:
        given = learner["arguments"][learner["arguments"].index("--scenarios") + 1:]
        old = {"scenarios": list(itertools.takewhile(lambda a: not a.startswith("--"), given)), "levels": {}}
    levels = {**old["levels"], **{s: int(level) for s, _, level in (given.rpartition("=") for given in args.level)}}
    goals, easier = (json.loads((GOALS / f"{name}.json").read_text()) for name in ("scenarios", "easier"))
    scenarios = [s for s in dict.fromkeys([*old["scenarios"], *args.add]) if s not in args.drop]
    if wrong := [s for s in args.drop if s not in old["scenarios"]] + [s for s in args.add if s.partition("@")[0] not in goals]:
        raise SystemExit(f"not in the run, or without goals in goals/scenarios.json: {', '.join(wrong)}")
    if not scenarios:
        raise SystemExit("no scenario would be left")
    if args.starts:  # before the plan, because the training looks for the plan first
        write(bucket, f"runs/{args.name}/plan-starts.tar", args.starts.read_bytes())
    write(bucket, f"runs/{args.name}/plan.json", json.dumps(
        {"scenarios": scenarios, "levels": {s: v for s, v in levels.items() if s in scenarios}, "goals": goals, "easier": easier}).encode())
    print("in two or three rounds the games will be from:", *scenarios, sep="\n  ")


def stop(args):
    for name in groups():
        set_machines(name, 0)
    while any(group(name)["Instances"] for name in groups()):
        time.sleep(10)
    print("stopped, no machine left")


def fetch(args):
    bucket = bucket_of(group())
    name = args.directory.name
    args.directory.mkdir(parents=True, exist_ok=True)
    for o in aws("s3api", "list-objects-v2", "--bucket", bucket, "--prefix", f"runs/{name}/").get("Contents", []):
        if "/" in o["Key"][len(f"runs/{name}/"):]:  # games on their way between two machines
            continue
        target = args.directory / o["Key"].rsplit("/", 1)[1]
        aws("s3api", "get-object", "--bucket", bucket, "--key", o["Key"], str(target))
        print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default=GROUP, help="the Name of the stack to use")
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("start")
    p.add_argument("name")
    p.add_argument("--hours", type=float, default=MAX_HOURS, help="AWS stops the group after this time")
    p.add_argument("--machine", default="c7g.4xlarge", help="one of MachineTypes in infrastructure.yaml: 2xlarge has 8 cores, "
                                                            "4xlarge 16, 8xlarge 32. Training uses as many as there are")
    p.add_argument("--learn-on-gpu", action="store_true", help="--machine only plays, a second machine with a graphics card learns")
    p.add_argument("--branch", default="claude/project-thread-isbexi")
    p.add_argument("--network", type=Path, help="begin with this file, made by train.py --start ... --rounds 0")
    p.add_argument("--starts", type=Path, help="begin with these starts of later scenarios: a .tar file with a directory "
                                               "\"starts\", as fetch gets it. The run needs --starts out/NAME/starts too")
    p.add_argument("arguments", nargs="*", help="for train.py")
    p.set_defaults(run=start)
    p = commands.add_parser("status")
    p.add_argument("--log", type=int, default=0, metavar="CHARACTERS", help="also show the end of the machine's log")
    p.set_defaults(run=status)
    commands.add_parser("stop").set_defaults(run=stop)
    p = commands.add_parser("change", help="train other scenarios without stopping, with the files in goals/ of this computer")
    p.add_argument("name")
    p.add_argument("--add", nargs="+", default=[], metavar="SCENARIO")
    p.add_argument("--drop", nargs="+", default=[], metavar="SCENARIO")
    p.add_argument("--level", nargs="+", default=[], metavar="SCENARIO=LEVEL", help="where easier starts begin instead of 100")
    p.add_argument("--starts", type=Path, help="starts for new scenarios, a .tar file as for start")
    p.set_defaults(run=change)
    p = commands.add_parser("fetch")
    p.add_argument("directory", type=Path, help="its last part is the name of the run")
    p.set_defaults(run=fetch)
    args = parser.parse_args()
    use(args.group)
    args.run(args)


if __name__ == "__main__":
    main()
