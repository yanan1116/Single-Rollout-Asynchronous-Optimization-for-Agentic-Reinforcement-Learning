"""--container_servers: each episode's AppWorld server in its own docker container (user, 2026-11-06).

Why: in the base->DS run on .16 (2026-11-06) one episode's server answered every /execute only at the 300 s
timeout for 1.5 h, and at 04:36 the host ran out of memory; the kernel killed the training actor (the largest
process) and the run died. A bare server process has no limits. In a container it has a memory cap and a
process cap, so a policy program that runs away kills only its own server: that episode fails and is retried.

The server is unchanged: the same `appworld serve environment` command from the same venv and root, both
bind-mounted at their host paths, run as the host user on the host network (same ports, same files). Only the
limits differ. The container is never started with --rm, so stop() can read OOMKilled before removing it.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path

from appworld_react.episode import AppWorldServer

#: Every server container carries this label; launchers remove leftovers with
#: docker rm -f $(docker ps -aq --filter label=reef-sao-appworld-server).
LABEL = "reef-sao-appworld-server"


def python_home(venv: Path) -> Path:
    """The uv interpreter the venv links to (pyvenv.cfg `home`), as a directory to mount."""
    for line in (venv / "pyvenv.cfg").read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home":
            return Path(value.strip()).parent
    raise RuntimeError(f"{venv}/pyvenv.cfg names no home interpreter")


class ContainerAppWorldServer(AppWorldServer):
    """AppWorldServer in a container named NAME, capped at MEMORY (docker size, no swap) and PIDS processes."""

    def __init__(self, port: int, root: Path, venv: Path, log: Path, name: str, image: str, memory: str,
                 pids: int) -> None:
        super().__init__(port, root, venv, log)
        self.name, self.image, self.memory, self.pids = name, image, memory, pids
        self.oom_killed = False

    def start(self, ready_timeout_s: float = 240.0) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=60)  # left by a killed driver
        mounts = [f"{self.root}:{self.root}", f"{self.venv.parent}:{self.venv.parent}:ro",
                  f"{python_home(self.venv)}:{python_home(self.venv)}:ro"]
        command = ["docker", "run", "--name", self.name, "--label", LABEL, "--network", "host", "--init",
                   "--memory", self.memory, "--memory-swap", self.memory, "--pids-limit", str(self.pids),
                   "--user", f"{os.getuid()}:{os.getgid()}",
                   "-e", f"APPWORLD_ROOT={self.root}", "-e", f"APPWORLD_CACHE={self.root / '.cache'}",
                   "-e", "HOME=/tmp", "-e", "NO_PROXY=localhost,127.0.0.1", "-e", "no_proxy=localhost,127.0.0.1"]
        for mount in mounts:
            command += ["-v", mount]
        command += [self.image, str(self.venv / "bin" / "appworld"), "serve", "environment",
                    "--port", str(self.port), "--root", str(self.root), "--no-show-usage"]
        self.proc = subprocess.Popen(command, stdout=self.log.open("ab"), stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        deadline = time.monotonic() + ready_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"appworld container {self.name} exited: {self.log.read_text()[-1500:]}")
            with socket.socket() as probe:
                probe.settimeout(1.0)
                if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                    return
            time.sleep(1.0)
        raise RuntimeError(f"appworld container {self.name} never became reachable on port {self.port}")

    def stop(self) -> None:
        """Record whether the kernel killed the server for memory, then remove the container (idempotent)."""
        inspected = subprocess.run(["docker", "inspect", "-f", "{{json .State.OOMKilled}}", self.name],
                                   capture_output=True, text=True, timeout=60)
        if inspected.returncode == 0:
            self.oom_killed = self.oom_killed or json.loads(inspected.stdout)
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=60)
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=20)
