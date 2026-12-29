#!/usr/bin/env python3
"""Start one spot machine, run benchmark.py on it, print the result and terminate it.

  aws/run.py c7g.4xlarge --region eu-west-3 --minutes 60 -- --speed-games 40 --win-games 0
  aws/run.py g4dn.xlarge --script gpu.sh --minutes 40       gpu_speed.py on a machine with a graphics card

Needs the AWS CLI and the permissions in aws/iam-policy.json. The machine terminates itself after
--minutes even if this script is interrupted.
"""
import argparse
import base64
import gzip
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
UBUNTU = "099720109477"  # Canonical's AWS account


def aws(region, *args):
    done = subprocess.run(["aws", "--region", region, "--output", "json", "ec2", *args], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"aws ec2 {args[0]}: {done.stderr.strip()}")
    return json.loads(done.stdout) if done.stdout.strip() else None


def console(region, instance):
    text = aws(region, "get-console-output", "--instance-id", instance, "--latest").get("Output", "")
    # other boot messages can end up on the same line
    return re.findall(r"WRL ([^\r\n]*)", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("type")
    parser.add_argument("--region", default="eu-west-3")
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--branch", default="claude/project-thread-isbexi")
    parser.add_argument("--zone", help="such as eu-west-3a; default is the cheapest one")
    parser.add_argument("--out")
    parser.add_argument("--script", default="machine.sh", help="what the machine does, a file in this directory")
    parser.add_argument("arguments", nargs="*", help="for benchmark.py or gpu_speed.py")
    args = parser.parse_args()

    arch = "arm64" if re.match(r"[a-z]+\d+g", args.type) else "amd64"
    images = aws(args.region, "describe-images", "--owners", UBUNTU, "--filters",
                 f"Name=name,Values=ubuntu/images/hvm-ssd*/ubuntu-noble-24.04-{arch}-server-*")["Images"]
    image = max(images, key=lambda i: i["CreationDate"])
    script = (HERE / args.script).read_text().replace("@MINUTES@", str(args.minutes)) \
        .replace("@BRANCH@", args.branch).replace("@ARGUMENTS@", " ".join(args.arguments))
    # Spot prices differ a lot between the zones of one region.
    prices = aws(args.region, "describe-spot-price-history", "--instance-types", args.type,
                 "--product-descriptions", "Linux/UNIX",
                 "--start-time", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))["SpotPriceHistory"]
    prices = [p for p in prices if args.zone in (None, p["AvailabilityZone"])]
    cheapest = min(prices, key=lambda p: float(p["SpotPrice"]))
    print(f"{args.type} in {cheapest['AvailabilityZone']}: ${cheapest['SpotPrice']}/h", file=sys.stderr)
    # The access policy requires the project tag. Everything AWS creates for the machine gets both tags.
    tags = "Tags=[{Key=wesnoth,Value=1},{Key=project,Value=wesnoth-ai}]"
    tagged = [f"ResourceType={kind},{tags}"
              for kind in ("instance", "volume", "network-interface", "spot-instances-request")]
    started = aws(args.region, "run-instances", "--image-id", image["ImageId"], "--instance-type", args.type,
                  "--count", "1", "--placement", f"AvailabilityZone={cheapest['AvailabilityZone']}", "--user-data", script,
                  "--instance-initiated-shutdown-behavior", "terminate",
                  "--instance-market-options", "MarketType=spot,SpotOptions={SpotInstanceType=one-time}",
                  "--block-device-mappings",
                  json.dumps([{"DeviceName": image["RootDeviceName"],
                               "Ebs": {"VolumeSize": 30, "VolumeType": "gp3", "DeleteOnTermination": True}}]),
                  "--tag-specifications", *tagged)
    instance = started["Instances"][0]["InstanceId"]
    print("started", instance, file=sys.stderr, flush=True)
    begun, seen = time.time(), 0
    try:
        while time.time() - begun < args.minutes * 60:
            time.sleep(30)
            lines = console(args.region, instance)
            for line in lines[seen:]:
                if not line.startswith("RESULT"):
                    print(f"{(time.time() - begun) / 60:.0f} min: {line}", file=sys.stderr, flush=True)
            seen = max(seen, len(lines))
            if "END" in lines:
                data = "".join(line[len("RESULT "):] for line in lines if line.startswith("RESULT "))
                result = json.loads(gzip.decompress(base64.b64decode(data)))
                result.update(type=args.type, minutes=round((time.time() - begun) / 60, 1),
                              zone=cheapest["AvailabilityZone"], dollars_per_hour=float(cheapest["SpotPrice"]))
                text = json.dumps(result, indent=1)
                print(text)
                if args.out:
                    Path(args.out).write_text(text)
                return
            if any(line.startswith("FAILED") for line in lines):
                raise SystemExit("\n".join(lines))
            state = aws(args.region, "describe-instances", "--instance-ids", instance)["Reservations"][0]["Instances"][0]
            if state["State"]["Name"] not in ("pending", "running"):
                raise SystemExit(f"machine is gone: {state.get('StateReason', {}).get('Message')}")
        raise SystemExit("no result in time")
    finally:
        aws(args.region, "terminate-instances", "--instance-ids", instance)
        print("terminated", instance, file=sys.stderr)


if __name__ == "__main__":
    main()
