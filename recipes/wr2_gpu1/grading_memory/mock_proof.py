"""Companion to the CPU-only proof which stubs CUDA but not NVML."""
from pathlib import Path
import runpy,asyncio
proof=runpy.run_path(str(Path(__file__).resolve().parent.parent/'idle_gm2_20261230_staged'/'worker_proof.py'))
proof['pool']._process_gpu_bytes=lambda uuid:708837376
if __name__=='__main__':asyncio.run(proof['proof']())
