"""POSIX supervisor regression checks. Run in the optional worker environment."""

import asyncio
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import service


class Cleanup(unittest.IsolatedAsyncioTestCase):
    async def test_paused_pipe(self):
        slot = service.Slot(None, None)
        slot.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import os;os.write(1,b'x'*(8<<20))",
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        await slot.proc.stdout.readexactly(1)
        await asyncio.sleep(0.15)
        await asyncio.wait_for(slot.stop(), 3)
        self.assertIsNone(slot.proc)

    async def test_exit_before_attach(self):
        slot = service.Slot(None, None)
        slot.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "pass", stdout=asyncio.subprocess.PIPE, start_new_session=True
        )
        await slot.proc.wait()
        with patch.object(psutil, "Process", side_effect=psutil.NoSuchProcess(1)):
            await slot.monitor()
        await slot.stop()
        self.assertIsNone(slot.proc)

    async def test_nonreader(self):
        async def reply(slot, raw):
            return b"x" * (8 << 20)

        with (
            tempfile.TemporaryDirectory(dir="/tmp") as tmp,
            patch.object(service.Slot, "convert", reply),
        ):
            path = Path(tmp) / "test.sock"
            args = SimpleNamespace(seconds=30, jobs=1, socket=path, model="500m")
            task = asyncio.create_task(service.serve(args, "test"))
            for _ in range(100):
                if path.exists():
                    break
                await asyncio.sleep(0.01)
            reader, writer = await asyncio.open_unix_connection(str(path))
            writer.write(b"\0\0\0\5\0%PDF-")
            await reader.readexactly(8)
            await asyncio.sleep(0.1)
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.wait_for(task, 4)
            writer.close()
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
