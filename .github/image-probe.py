"""Use local synthetic datasets and real tiny containers. No paid model calls."""
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

root = Path(os.environ["RUNNER_TEMP"]) / "swebench-cli"
root.mkdir()
dataset = root / "instances"
dataset.mkdir()
instances = [
    {"instance_id": "example__one", "problem_statement": "Report the image", "image_name": "alpine:3.21"},
    {"instance_id": "example__two", "problem_statement": "Report the image", "image_name": "busybox:1.37"},
]
(dataset / "train.json").write_text(json.dumps(instances))
full = "minisweagent.environments.docker.DockerEnvironment"
command = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT; if test -f /etc/alpine-release; then echo alpine; else echo busybox; fi"
turn = {"role": "assistant", "content": "Check the system", "extra": {"actions": [{"command": command}], "cost": 0.0}}


def run(label, single, spec, configured):
    config = {
        "model": {"model_name": "deterministic", "model_class": "deterministic", "outputs": [turn]},
        "environment": {"cwd": "/", "interpreter": ["sh", "-c"], "run_args": ["--network", "none"], "container_timeout": "180"},
    }
    if configured:
        config["environment"]["image"] = "busybox:1.37"
    config_path = root / f"{label}.yaml"
    config_path.write_text(yaml.safe_dump(config))
    output = root / (f"{label}.traj.json" if single else label)
    args = ["--subset", str(dataset), "--split", "train", "-c", "swebench.yaml", "-c", str(config_path),
            "--environment-class", spec, "-o", str(output)]
    if single:
        args.extend(["--instance", "example__one", "--yolo", "--exit-immediately"])
    module = "minisweagent.run.benchmarks." + ("swebench_single" if single else "swebench")
    result = subprocess.run([sys.executable, "-m", module, *args], cwd=root,
                            env={**os.environ, "MSWEA_GLOBAL_CONFIG_DIR": str(root / "config")},
                            text=True, capture_output=True, timeout=85)
    logs = result.stdout + result.stderr
    assert config_path.read_text() == yaml.safe_dump(config)
    if result.returncode:
        assert single and spec == full and not configured and "DockerEnvironmentConfig" in logs and "Field required" in logs and "image" in logs, logs[-1800:]
        print("IMAGE_PROBE", label, "DockerEnvironmentConfig image required", flush=True)
        return "missing"
    if single:
        result = json.loads(output.read_text())["info"]
        assert result["exit_status"] == "Submitted", result["exit_status"]
        print("IMAGE_PROBE", label, result["submission"].strip(), flush=True)
        return result["submission"].strip()
    preds = json.loads((output / "preds.json").read_text())
    values = [preds[i["instance_id"]]["model_patch"].strip() for i in instances]
    print("IMAGE_PROBE", label, "submitted", values, flush=True)
    return values


fixed = sys.argv[1] == "fixed"
assert run("short", True, "docker", False) == "alpine"
assert run("qualified", True, full, False) == ("alpine" if fixed else "missing")
assert run("two-short", False, "docker", True) == ["alpine", "busybox"]
assert run("two-qualified", False, full, True) == (["alpine", "busybox"] if fixed else ["busybox", "busybox"])
