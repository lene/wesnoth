"""Checks of the machine's side of AWS training against a simulated AWS. Needs PyTorch, moto[server] and boto3."""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import unittest.mock
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from moto import mock_aws
from moto.server import ThreadedMotoServer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "aws"))
FAST = ["--games", "4", "--channels", "16", "--blocks", "1", "--workers", "2"]


class WorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadedMotoServer(port=0)
        cls.server.start()
        cls.log = tempfile.NamedTemporaryFile("w")
        cls.log.write("the log")
        cls.log.flush()
        os.environ.update(AWS_ENDPOINT_URL="http://%s:%s" % cls.server.get_host_and_port(), AWS_DEFAULT_REGION="eu-west-3",
                          AWS_ACCESS_KEY_ID="x", AWS_SECRET_ACCESS_KEY="x", BUCKET="test-bucket", GROUP="wesnoth-ai",
                          NO_PROXY="127.0.0.1,0.0.0.0,localhost", WORKER_LOG=cls.log.name)
        cls.worker = importlib.import_module("worker")
        cls.worker.REPOSITORY = Path(tempfile.mkdtemp())  # so that nothing is found on "disk" at the next start
        (cls.worker.REPOSITORY / "rl").symlink_to(Path(__file__).resolve().parent.parent)
        cls.worker.tag_spot_request = lambda: None
        cls.s3, cls.scaling = boto3.client("s3"), boto3.client("autoscaling")
        cls.s3.create_bucket(Bucket="test-bucket", CreateBucketConfiguration={"LocationConstraint": "eu-west-3"})
        cls.scaling.create_launch_configuration(LaunchConfigurationName="l", ImageId="ami-12345678", InstanceType="t3.nano")
        cls.scaling.create_auto_scaling_group(AutoScalingGroupName="wesnoth-ai", LaunchConfigurationName="l", MinSize=0,
                                              MaxSize=1, DesiredCapacity=0, AvailabilityZones=["eu-west-3a"])

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def start(self, name, arguments, end=True):
        for old in self.scaling.describe_scheduled_actions()["ScheduledUpdateGroupActions"]:
            self.scaling.delete_scheduled_action(AutoScalingGroupName=old["AutoScalingGroupName"],
                                                 ScheduledActionName=old["ScheduledActionName"])
        if end:
            self.scaling.put_scheduled_update_group_action(
                AutoScalingGroupName="wesnoth-ai", ScheduledActionName="end", DesiredCapacity=0,
                StartTime=datetime.now(timezone.utc) + timedelta(hours=48))
        self.scaling.set_desired_capacity(AutoScalingGroupName="wesnoth-ai", DesiredCapacity=1)
        self.s3.put_object(Bucket="test-bucket", Key="run.json", Body=json.dumps({"name": name, "arguments": arguments}))

    def wanted(self):
        return self.scaling.describe_auto_scaling_groups()["AutoScalingGroups"][0]["DesiredCapacity"]

    def get(self, key):
        return self.s3.get_object(Bucket="test-bucket", Key=key)["Body"].read()

    def rounds(self, name):
        return [json.loads(line)["round"] for line in self.get(f"runs/{name}/log.jsonl").splitlines()]

    def run_worker(self):
        self.worker.main(prepare=lambda bucket: None, wait=0.2)

    def clear_disk(self, name):
        shutil.rmtree(self.worker.REPOSITORY / "rl" / "out" / name)

    def test_one_machine_plays_and_another_learns(self):
        self.scaling.create_auto_scaling_group(AutoScalingGroupName="wesnoth-ai-gpu", LaunchConfigurationName="l", MinSize=0,
                                               MaxSize=1, DesiredCapacity=1, AvailabilityZones=["eu-west-3a"])
        self.start("t0", [])
        self.scaling.put_scheduled_update_group_action(
            AutoScalingGroupName="wesnoth-ai-gpu", ScheduledActionName="end-gpu", DesiredCapacity=0,
            StartTime=datetime.now(timezone.utc) + timedelta(hours=48))
        for file, run in (("run.json", {"program": "player.py", "arguments": ["--workers", "2", "--wait", "0.5"]}),
                          ("learner.json", {"arguments": ["--rounds", "3", "--play-at", "s3://test-bucket/runs/t0", *FAST]})):
            self.s3.put_object(Bucket="test-bucket", Key=file, Body=json.dumps({"name": "t0", **run}))
        self.scaling.set_desired_capacity(AutoScalingGroupName="wesnoth-ai", DesiredCapacity=0)  # the learner has to start it
        code = f"import worker; worker.REPOSITORY = worker.Path({str(self.worker.REPOSITORY)!r}); " \
               "worker.tag_spot_request = lambda: None; worker.main(prepare=lambda bucket: None, wait=0.2)"
        learner = subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent / "aws",
                                   env={**os.environ, "GROUP": "wesnoth-ai-gpu", "RUN": "learner.json", "PLAYERS": "wesnoth-ai"})
        self.addCleanup(learner.kill)
        end = time.monotonic() + 60
        while not self.wanted():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.2)
        self.run_worker()
        self.assertEqual(learner.wait(60), 0)
        self.assertEqual([g["DesiredCapacity"] for g in self.scaling.describe_auto_scaling_groups()["AutoScalingGroups"]], [0, 0])
        self.assertEqual(self.rounds("t0"), [1, 2, 3])
        for name in ("attempts", "attempts-player"):
            self.assertEqual(self.get(f"runs/t0/{name}"), b"0")
        for name in ("machine.log", "machine-player.log"):
            self.assertEqual(self.get(f"runs/t0/{name}"), b"the log")
        self.scaling.delete_auto_scaling_group(AutoScalingGroupName="wesnoth-ai-gpu", ForceDelete=True)
        self.clear_disk("t0")

    def test_scenarios_can_change_during_a_run(self):
        group = importlib.import_module("group")
        files = {"learner.json": json.dumps({"name": "t5", "arguments": ["--starts", "s", "--scenarios", "A/1", "B/1@3", "--rounds", "9"]}).encode()}
        run = Namespace(name="t5", add=["RL_Test/rl_tiny@1"], drop=["A/1"], level=["RL_Test/rl_tiny@1=50"], starts=None)
        with unittest.mock.patch.multiple(group, group=lambda: None, bucket_of=lambda info: "b", read=lambda b, key: files.get(key),
                                 write=lambda b, key, data: files.update({key: data})):
            group.change(run)
            group.change(Namespace(name="t5", add=["RL_Test/rl_second"], drop=[], level=[], starts=None))
            plan = json.loads(files["runs/t5/plan.json"])
            self.assertEqual(plan["scenarios"], ["B/1@3", "RL_Test/rl_tiny@1", "RL_Test/rl_second"])
            self.assertEqual(plan["levels"], {"RL_Test/rl_tiny@1": 50})
            self.assertIn("RL_Test/rl_tiny", plan["goals"])
            for wrong in {"name": "t6"}, {"add": ["A/unknown"]}, {"drop": ["A/2"]}:
                with self.assertRaises(SystemExit):
                    group.change(Namespace(**{**vars(run), "drop": [], **wrong}))
            self.assertEqual(json.loads(files["runs/t5/plan.json"]), plan)

    def test_finishes_and_continues_on_an_empty_machine(self):
        self.start("t1", ["--rounds", "1", *FAST])
        self.run_worker()
        self.assertEqual((self.wanted(), self.rounds("t1")), (0, [1]))
        self.assertEqual(self.get("runs/t1/machine.log"), b"the log")
        self.clear_disk("t1")  # as on a new machine
        self.start("t1", ["--rounds", "2", *FAST])
        self.run_worker()
        self.assertEqual((self.wanted(), self.rounds("t1")), (0, [1, 2]))
        self.clear_disk("t1")

    def test_starts_of_later_scenarios_survive(self):
        directory = self.worker.REPOSITORY / "rl" / "out" / "t4"
        kept = directory / "starts" / "RL_Test" / "rl_second" / "a.gz"
        kept.parent.mkdir(parents=True)
        kept.write_bytes(b"a save")
        Path(f"{kept}.json").write_text("{}")
        self.start("t4", ["--rounds", "0", *FAST])
        self.run_worker()
        self.clear_disk("t4")
        self.start("t4", ["--rounds", "0", *FAST])
        self.run_worker()
        self.assertEqual((kept.read_bytes(), Path(f"{kept}.json").read_text()), (b"a save", "{}"))
        self.clear_disk("t4")

    def test_gives_up_after_three_failed_starts(self):
        self.start("t2", ["--no-such-option"])
        self.run_worker()
        self.assertEqual((self.wanted(), self.get("runs/t2/attempts")), (0, b"3"))
        self.clear_disk("t2")

    def test_does_not_start_without_end_date(self):
        self.start("t3", ["--rounds", "1", *FAST], end=False)
        self.run_worker()
        self.assertEqual(self.wanted(), 0)
        self.assertNotIn("Contents", self.s3.list_objects_v2(Bucket="test-bucket", Prefix="runs/t3/"))



class ChooseMachineTest(unittest.TestCase):
    """The function in infrastructure.yaml, on a group like the one in there."""

    def test_changes_the_type_and_nothing_else(self):
        text = (Path(__file__).resolve().parent.parent / "aws" / "infrastructure.yaml").read_text()
        code = textwrap.dedent(re.search(r"ZipFile: \|\n((?: {10}.*\n|\n)+)", text)[1])
        with mock_aws(), unittest.mock.patch.dict(os.environ, GROUP="wesnoth-ai", ALLOWED="c7g.4xlarge,c8g.8xlarge",
                                                  AWS_DEFAULT_REGION="eu-west-3", AWS_ACCESS_KEY_ID="x", AWS_SECRET_ACCESS_KEY="x"):
            os.environ.pop("AWS_ENDPOINT_URL", None)
            boto3.client("ec2").create_launch_template(LaunchTemplateName="template", LaunchTemplateData={
                "ImageId": "ami-12345678", "InstanceType": "c7g.4xlarge"})
            scaling = boto3.client("autoscaling")
            scaling.create_auto_scaling_group(
                AutoScalingGroupName="wesnoth-ai", MinSize=0, MaxSize=1, DesiredCapacity=1, AvailabilityZones=["eu-west-3a"],
                MixedInstancesPolicy={
                    "LaunchTemplate": {"LaunchTemplateSpecification": {"LaunchTemplateName": "template", "Version": "1"},
                                       "Overrides": [{"InstanceType": "c7g.4xlarge"}]},
                    "InstancesDistribution": {"OnDemandBaseCapacity": 0, "OnDemandPercentageAboveBaseCapacity": 0,
                                              "SpotAllocationStrategy": "price-capacity-optimized", "SpotMaxPrice": "0.20"}})

            def look():
                group = scaling.describe_auto_scaling_groups()["AutoScalingGroups"][0]
                policy = group["MixedInstancesPolicy"]
                return ([o["InstanceType"] for o in policy["LaunchTemplate"].pop("Overrides")], policy["InstancesDistribution"],
                        policy["LaunchTemplate"]["LaunchTemplateSpecification"]["Version"], group["MaxSize"],
                        group["DesiredCapacity"], [i["InstanceId"] for i in group["Instances"]])

            function = {}
            exec(code, function)
            before = look()
            for wanted, expected in (("p5.48xlarge", "c7g.4xlarge"), ("", "c7g.4xlarge"), ("c8g.8xlarge", "c8g.8xlarge")):
                function["handler"]({"Records": [{"s3": {"object": {"key": f"machine-type/{wanted}"}}}]}, None)
                self.assertEqual(look(), ([expected], *before[1:]))
        self.assertEqual(before[1]["SpotMaxPrice"], "0.20")


if __name__ == "__main__":
    unittest.main()
