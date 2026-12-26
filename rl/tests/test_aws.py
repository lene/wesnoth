"""Checks of the machine's side of AWS training against a simulated AWS. Needs PyTorch, moto[server] and boto3."""
import importlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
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
            self.scaling.delete_scheduled_action(AutoScalingGroupName="wesnoth-ai",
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


if __name__ == "__main__":
    unittest.main()
