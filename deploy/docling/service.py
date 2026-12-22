"""POSIX private socket supervisor. Each slot has one separately bounded converter."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import signal
import struct
import sys
import tempfile
from pathlib import Path

import psutil

from context_runtime.ingest.docling import MAX_INPUT, MAX_OUTPUT, MODELS


def verify(root, model):
    manifest = Path(__file__).resolve().parents[2] / "benchmarks/docling_v2"
    name = "standard.sha256" if model == "standard" else "weights.sha256"
    hashes = []
    for line in (manifest / name).read_text(encoding="utf-8").splitlines():
        if model == "standard":
            digest, path = line.split()
            file = root / path
        else:
            arm, path, digest = line.split()
            if arm != model:
                continue
            file = root / "vlm" / ("ibm-granite--granite-docling-v2-" + arm) / path
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("artifact mismatch")
        hashes.append(digest)
    if not hashes:
        raise ValueError("no model artifacts")
    return hashlib.sha256("".join(hashes).encode()).hexdigest()


class Slot:
    def __init__(self, args, identity):
        self.args = args
        self.identity = identity
        self.proc = None
        self.guard = None
        self.home = None
        self.over = False

    async def stop(self):
        if self.guard:
            self.guard.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.guard
            self.guard = None
        if self.proc:
            if self.proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
            # Drain a paused pipe even if its consumer was cancelled mid-frame.
            try:
                async with asyncio.timeout(5):
                    while await self.proc.stdout.read(65536):
                        pass
                    await self.proc.wait()
            finally:
                self.proc = None
                if self.home:
                    self.home.cleanup()
                    self.home = None
        elif self.home:
            self.home.cleanup()
            self.home = None

    async def monitor(self):
        try:
            parent = psutil.Process(self.proc.pid)
        except psutil.Error:
            if self.proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
            return
        while self.proc.returncode is None:
            try:
                rss = parent.memory_info().rss
                for child in parent.children(recursive=True):
                    with contextlib.suppress(psutil.NoSuchProcess):
                        rss += child.memory_info().rss
                if rss > self.args.memory_mib * 2**20:
                    self.over = True
                    os.killpg(parent.pid, signal.SIGKILL)
                    return
            except (psutil.Error, ProcessLookupError):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(parent.pid, signal.SIGKILL)
                return
            await asyncio.sleep(0.05)

    async def start(self):
        await self.stop()
        self.over = False
        self.home = tempfile.TemporaryDirectory()
        env = dict(
            PATH="/usr/bin:/bin",
            HOME=self.home.name,
            TMPDIR=self.home.name,
            LANG="en_US.UTF-8",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            OMP_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
        )
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).resolve().with_name("convert.py")),
            str(self.args.root),
            self.args.model,
            str(self.args.pages),
            str(MAX_OUTPUT),
            self.identity,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
            cwd=self.home.name,
            start_new_session=True,
        )
        self.guard = asyncio.create_task(self.monitor())

    async def convert(self, raw):
        if not self.proc or self.proc.returncode is not None:
            await self.start()
        self.proc.stdin.write(struct.pack("!I", len(raw)) + raw)
        await self.proc.stdin.drain()
        (size,) = struct.unpack("!I", await self.proc.stdout.readexactly(4))
        if not 0 < size <= MAX_OUTPUT:
            raise ValueError
        data = await self.proc.stdout.readexactly(size)
        if json.loads(data)["status"] != "ok":
            await self.stop()
        return data


async def serve(args, identity):
    queue = asyncio.Queue()
    slots = [Slot(args, identity) for _ in range(args.jobs)]
    for slot in slots:
        queue.put_nowait(slot)
    active = set()

    async def handle(reader, writer):
        task = asyncio.current_task()
        active.add(task)
        slot = None
        try:
            try:
                async with asyncio.timeout(args.seconds):
                    length, index = struct.unpack("!IB", await reader.readexactly(5))
                    if index != MODELS.index(args.model):
                        payload = b'{"status":"model_mismatch"}'
                    elif length > MAX_INPUT or length < 5:
                        payload = b'{"status":"limit"}'
                    else:
                        slot = queue.get_nowait()
                        writer.write(struct.pack("!I", 0))
                        await writer.drain()
                        raw = await reader.readexactly(length)
                        if not raw.startswith(b"%PDF-"):
                            raise ValueError
                        job = asyncio.create_task(slot.convert(raw))
                        closed = asyncio.create_task(reader.read(1))
                        try:
                            await asyncio.wait([closed, job], return_when=asyncio.FIRST_COMPLETED)
                            if closed.done():
                                raise ConnectionAbortedError
                            payload = job.result()
                        finally:
                            closed.cancel()
                            job.cancel()
                            await asyncio.gather(job, closed, return_exceptions=True)
            except asyncio.QueueEmpty:
                payload = b'{"status":"busy"}'
            except TimeoutError:
                if slot:
                    await slot.stop()
                payload = b'{"status":"timeout"}'
            except (EOFError, OSError, ValueError, KeyError, TypeError):
                if slot:
                    await slot.stop()
                payload = b'{"status":"limit"}' if slot and slot.over else b'{"status":"failed"}'
            writer.write(struct.pack("!I", len(payload)) + payload)
            await asyncio.wait_for(writer.drain(), args.seconds)
        except (OSError, asyncio.CancelledError):
            writer.transport.abort()
        finally:
            if slot:
                queue.put_nowait(slot)
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), 1)
            except (TimeoutError, OSError, asyncio.CancelledError):
                writer.transport.abort()
            finally:
                active.discard(task)

    done = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, done.set)
    path = args.socket
    if path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o077:
        raise ValueError("socket directory must be private and owned by this user")
    if os.path.lexists(path):
        raise FileExistsError(path)
    server = await asyncio.start_unix_server(handle, path=str(path), backlog=args.jobs + 1)
    try:
        await done.wait()
    finally:
        server.close()
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)
        try:
            await asyncio.gather(*(slot.stop() for slot in slots))
            await asyncio.wait_for(server.wait_closed(), 3)
        finally:
            path.unlink(missing_ok=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--socket", required=True, type=Path)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--memory-mib", type=int, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--pages", type=int, default=8)
    p.add_argument("--seconds", type=float, default=45)
    args = p.parse_args()
    args.root = args.root.resolve(strict=True)
    if not (
        1 <= args.jobs <= 8
        and 1 <= args.pages <= 64
        and 0 < args.seconds <= 600
        and 0 < args.memory_mib * args.jobs * 2**20 <= psutil.virtual_memory().available * 0.75
    ):
        p.error("invalid limits or insufficient free memory")
    asyncio.run(serve(args, verify(args.root, args.model)))


if __name__ == "__main__":
    main()
