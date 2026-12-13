"""One-command resumable pipeline: data, training of a planned job list, val evaluation, speed benchmark, hand-off zip."""

from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
RAW = ROOT / "data" / "raw" / "RDD_SPLIT"
PROC = ROOT / "data" / "processed" / "rdd4_v1"
MARKER = ROOT / "data" / "processed" / "rdd4_v1.verified.json"
LOGS = ROOT / "runs" / "logs"
HANDOFF = ROOT / "handoff"
KAGGLE_DATASET = "aliabdelmenam/rdd-2022"
SOURCE_THRESHOLDS = "China_Drone=12,China_MotorBike=12,United_States=12,India=10,Japan=10,Norway=8,Czech=8"
SPLITS = ("train", "val", "test")
PRESET = "A5_default"
EPOCHS = 100
TEMP_LIMIT_C = 85
TEMP_STRIKES = 3
TEMP_INTERVAL_S = 60
MIN_VRAM_GB = 12.0
GPU_BUSY_RETRIES = 6
GPU_BUSY_WAIT_S = 60
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
EXIT_FAILED, EXIT_OVERHEAT, EXIT_PAUSED, EXIT_INTERRUPTED = 1, 3, 4, 130
WINDOWS = platform.system() == "Windows"


@dataclass(frozen=True)
class Job:
    base: str
    model: str
    preset: str = PRESET
    seed: int = 0
    speed: bool = True


@dataclass(frozen=True)
class Plan:
    jobs: tuple[Job, ...]
    log_stem: str
    package: bool


ABLATION_FAMILIES = ("mosaic", "geo", "hsv", "flip")

PLANS = {
    "capacity": Plan((Job("A5_v8s_s0", "yolov8s.pt"), Job("A5_yolo11n_s0", "yolo11n.pt")), "pipeline", True),
    "ablation": Plan(
        (Job("A5_v8n_s1", "yolov8n.pt", seed=1, speed=False),
         Job("A5_v8n_s2", "yolov8n.pt", seed=2, speed=False),
         *(Job(f"A5_no_{f}_v8n_s0", "yolov8n.pt", preset=f"A5_no_{f}", speed=False) for f in ABLATION_FAMILIES),
         *(Job(f"B0_plus_{f}_v8n_s0", "yolov8n.pt", preset=f"B0_plus_{f}", speed=False) for f in ABLATION_FAMILIES),
         Job("A5_v8s_s0_b16", "yolov8s.pt"),
         Job("A5_yolo11n_s0_b16", "yolo11n.pt")),
        "pipeline_ablation", False),
}


class Pipeline:
    def __init__(self, smoke: bool, plan: str = "capacity", stop_at: datetime | None = None,
                 temp_limit: float = TEMP_LIMIT_C) -> None:
        self.smoke = smoke
        self.plan_name = plan
        self.plan = PLANS[plan]
        self.jobs = self.plan.jobs
        self.stop_at = stop_at
        self.temp_limit = temp_limit
        self.prefix = "smoke_" if smoke else ""
        self.log_path = LOGS / f"{self.prefix}{self.plan.log_stem}.log"
        self.state_path = LOGS / f"{self.prefix}{self.plan.log_stem}_state.json"
        self.smi = find_smi()
        self.monitor: GpuMonitor | None = None
        self.failures: list[str] = []
        self.warnings: list[str] = []
        self.started = datetime.now()
        self.t0 = time.time()

    def name(self, job: Job) -> str:
        return self.prefix + job.base

    def say(self, msg: str = "", console: bool = True) -> None:
        text = msg.encode("ascii", "replace").decode("ascii")
        if console:
            print(text, flush=True)
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            for line in (text.splitlines() or [""]):
                f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {line}\n")

    def state(self) -> dict:
        if self.state_path.is_file():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def add_timing(self, key: str, seconds: float) -> None:
        st = self.state()
        entry = st.setdefault("timings", {}).setdefault(key, {"seconds": 0.0, "sessions": 0})
        entry["seconds"] = round(entry["seconds"] + seconds, 1)
        entry["sessions"] += 1
        entry["last_finished"] = datetime.now().isoformat(timespec="seconds")
        self.state_path.write_text(json.dumps(st, indent=2), encoding="utf-8")


def find_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for cand in (Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
                 Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"):
        if cand.is_file():
            return str(cand)
    return None


def smi_query(smi: str | None, fields: str) -> list[str] | None:
    if not smi:
        return None
    try:
        out = subprocess.run([smi, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return [x.strip() for x in lines[0].split(",")] if lines else None


def to_float(x: str | None) -> float | None:
    try:
        return float(x) if x is not None else None
    except ValueError:
        return None


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    return env


def fmt_dur(seconds: float) -> str:
    s = int(max(seconds, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


WSL_AWAKE_PS = ("Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint "
                "SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState([uint32]2147483649); "
                "while ($true) { Start-Sleep -Seconds 60 }")


def is_wsl() -> bool:
    return platform.system() == "Linux" and "microsoft" in platform.release().lower()


@contextlib.contextmanager
def keep_awake():
    kernel32 = ctypes.windll.kernel32 if WINDOWS else None
    helper: subprocess.Popen | None = None
    if kernel32 is not None:
        kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
        kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    elif is_wsl() and shutil.which("powershell.exe"):
        with contextlib.suppress(OSError):
            helper = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", WSL_AWAKE_PS],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield
    finally:
        if kernel32 is not None:
            kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        if helper is not None and helper.poll() is None:
            helper.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                helper.wait(timeout=10)


def parse_stop_at(text: str, now: datetime) -> datetime:
    hh, mm = (int(x) for x in text.split(":"))
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return target if target > now else target + timedelta(days=1)


class GpuMonitor(threading.Thread):
    def __init__(self, pipe: Pipeline) -> None:
        super().__init__(daemon=True)
        self.pipe = pipe
        self.active = threading.Event()
        self.stop_flag = threading.Event()
        self.overheated = threading.Event()
        self.strikes = 0
        self.temps: list[float] = []

    def run(self) -> None:
        while not self.stop_flag.is_set():
            if self.active.is_set():
                self.sample()
            else:
                self.strikes = 0
            self.stop_flag.wait(TEMP_INTERVAL_S)

    def sample(self) -> None:
        row = smi_query(self.pipe.smi, "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw")
        if not row or len(row) < 5:
            return
        temp = to_float(row[0])
        self.pipe.say(f"gpu temp={row[0]}C util={row[1]}% mem={row[2]}/{row[3]}MiB power={row[4]}W", console=False)
        if temp is None:
            return
        self.temps.append(temp)
        self.strikes = self.strikes + 1 if temp > self.pipe.temp_limit else 0
        if self.strikes >= TEMP_STRIKES:
            self.overheated.set()

    def current_temp(self) -> float | None:
        row = smi_query(self.pipe.smi, "temperature.gpu")
        return to_float(row[0]) if row else None


def torch_facts() -> dict:
    facts: dict = {}
    try:
        import torch
    except ImportError as exc:
        return {"error": f"PyTorch could not be imported ({exc})"}
    facts.update(torch=torch.__version__, cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        facts.update(gpu=props.name, vram_gb=round(props.total_memory / 2**30, 1), gpu_count=torch.cuda.device_count())
    try:
        from importlib.metadata import version
        facts["ultralytics"] = version("ultralytics")
    except Exception:
        facts["ultralytics"] = None
    return facts


def manifest_counts() -> dict[str, int]:
    counts = dict.fromkeys(SPLITS, 0)
    with open(PROC / "manifest.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts[row["split"]] += 1
    return counts


def read_data_yaml_path(path: Path) -> str | None:
    try:
        import yaml
        return str(yaml.safe_load(path.read_text(encoding="utf-8")).get("path"))
    except Exception:
        return None


def count_files(folder: Path) -> int:
    try:
        with os.scandir(folder) as it:
            return sum(1 for e in it if e.is_file())
    except OSError:
        return 0


def raw_ready() -> bool:
    return all((RAW / sp / "images").is_dir() for sp in SPLITS)


def processed_ready() -> bool:
    if not (PROC / "manifest.csv").is_file() or not (PROC / "data.yaml").is_file():
        return False
    if read_data_yaml_path(PROC / "data.yaml") != str(PROC.resolve()):
        return False
    want = manifest_counts()
    return all(count_files(PROC / sp / "images") == want[sp] and count_files(PROC / sp / "labels") == want[sp]
               for sp in SPLITS)


def verified_ready() -> bool:
    if not MARKER.is_file() or not (PROC / "manifest.csv").is_file():
        return False
    try:
        info = json.loads(MARKER.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return bool(info.get("passed")) and info.get("manifest_sha256") == sha256_of(PROC / "manifest.csv") \
        and info.get("data_path") == str(PROC.resolve())


def checkpoint_epoch(path: Path) -> int:
    import torch
    return int(torch.load(path, map_location="cpu", weights_only=False).get("epoch", -1))


def run_state(name: str) -> tuple[str, int | None]:
    out = ROOT / "runs" / name
    best, last = out / "weights" / "best.pt", out / "weights" / "last.pt"
    if last.is_file():
        try:
            epoch = checkpoint_epoch(last)
        except Exception:
            return "broken", None
        if epoch == -1 and best.is_file():
            return "done", None
        return "resume", epoch
    return ("stale" if out.exists() else "fresh"), None


def eval_dir(pipe: Pipeline, name: str) -> Path:
    return ROOT / "reports" / "eval" / name / ("val_partial" if pipe.smoke else "val")


def speed_dir(name: str, tag: str) -> Path:
    return ROOT / "reports" / "speed" / f"{name}_{tag}"


def needed_gb() -> float:
    if not raw_ready():
        return 25.0
    if not processed_ready():
        return 12.0
    return 5.0


def preflight(pipe: Pipeline) -> tuple[dict, list[str], list[str]]:
    errors: list[str] = []
    warns: list[str] = []
    info: dict = {"os": f"{platform.system()} {platform.release()} ({platform.version()})", "machine": platform.machine(),
                  "python": platform.python_version(), "executable": sys.executable, "project": str(ROOT)}
    if sys.version_info < (3, 12):
        errors.append(f"Python {platform.python_version()} is too old. Start the pipeline with `uv run python "
                      "scripts/run_pipeline.py` from the project folder so uv picks Python 3.12.")
    facts = torch_facts()
    info.update(facts)
    smi_row = smi_query(pipe.smi, "name,driver_version,memory.total,memory.used,temperature.gpu")
    if smi_row and len(smi_row) >= 5:
        info.update(smi_gpu=smi_row[0], driver=smi_row[1], smi_vram_mib=to_float(smi_row[2]),
                    smi_used_mib=to_float(smi_row[3]), temp_c=to_float(smi_row[4]))
    else:
        info["driver"] = None
        warns.append("nvidia-smi was not found, so the driver version and GPU temperature cannot be checked. "
                     "Training still works, but the overheating guard is off.")
    if facts.get("error"):
        errors.append(f"{facts['error']}. Run `uv sync` in the project folder and try again.")
    elif not facts.get("cuda_available"):
        if "+cpu" in str(facts.get("torch")):
            errors.append(f"PyTorch {facts['torch']} is the CPU-only build. Run `uv sync` in the project folder "
                          "(it needs internet access to download.pytorch.org) and start again.")
        else:
            errors.append("PyTorch cannot see a CUDA GPU. Install or update the NVIDIA driver (version 570 or newer, "
                          "https://www.nvidia.com/drivers), reboot, and check that `nvidia-smi` works in a terminal.")
    else:
        if facts["vram_gb"] < MIN_VRAM_GB - 0.6:
            warns.append(f"GPU has {facts['vram_gb']} GB VRAM; 12 GB or more is recommended. Training may fail "
                         "with an out-of-memory error. Close other programs that use the GPU.")
        if facts.get("gpu_count", 1) > 1:
            warns.append("More than one GPU found; GPU 0 is used.")
    drv = to_float((info.get("driver") or "").split(".")[0] or None)
    if drv is not None and drv < 570:
        warns.append(f"NVIDIA driver {info['driver']} is older than 570, which PyTorch with CUDA 12.8 needs. "
                     "If training fails at start, update the driver.")
    used = info.get("smi_used_mib")
    if used is not None and used > 2500:
        warns.append(f"{used:.0f} MiB of GPU memory is already in use by other programs. Close them for best results.")
    free_gb = shutil.disk_usage(ROOT).free / 2**30
    need = needed_gb() if not pipe.smoke else min(needed_gb(), 12.0)
    info.update(disk_free_gb=round(free_gb, 1), disk_needed_gb=need)
    if free_gb < need:
        errors.append(f"Only {free_gb:.1f} GB free on the drive holding {ROOT}; about {need:.0f} GB are needed "
                      "(dataset zip + extracted images + training runs). Free some space or move the project.")
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        if info["ram_gb"] < 15:
            warns.append(f"Only {info['ram_gb']} GB RAM; training uses 8 data-loading processes and may run out "
                         "of memory or be slow. Close other programs.")
    except ImportError:
        pass
    if WINDOWS and len(str(ROOT)) > 90:
        warns.append(f"The project path is long ({len(str(ROOT))} characters). Windows may fail on paths over 260 "
                     "characters; a short folder such as C:\\roadscan is safer.")
    if "onedrive" in str(ROOT).lower():
        warns.append("The project folder is inside OneDrive, which will try to sync tens of GB. "
                     "Use a folder outside OneDrive, e.g. C:\\roadscan.")
    if not raw_ready() and not find_uv():
        errors.append("`uv` was not found on PATH; it is needed to download the dataset. Install it from "
                      "https://docs.astral.sh/uv/ and open a new terminal.")
    if not (PROC / "manifest.csv").is_file():
        errors.append(f"{PROC / 'manifest.csv'} is missing. Run `git checkout -- data/processed/rdd4_v1` "
                      "or clone the repository again.")
    return info, errors, warns


def find_uv() -> str | None:
    return os.environ.get("UV") or shutil.which("uv")


def credentials_found() -> str | None:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return "environment variable KAGGLE_API_TOKEN"
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return "environment variables KAGGLE_USERNAME / KAGGLE_KEY"
    cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle")
    for fname in ("access_token", "kaggle.json"):
        if (cfg / fname).is_file():
            return str(cfg / fname)
    return None


TOKEN_HELP = (
    "Kaggle credentials were not found. To get them:\n"
    "  1. Create a free account at https://www.kaggle.com and log in.\n"
    "  2. Open https://www.kaggle.com/settings and, under 'API', click 'Create New Token'.\n"
    "  3. Save the downloaded file (kaggle.json) as %USERPROFILE%\\.kaggle\\kaggle.json\n"
    "     (create the .kaggle folder if needed). A new-style token string can instead be saved as\n"
    "     %USERPROFILE%\\.kaggle\\access_token.\n"
    "  4. Run the same command again."
)


def safe_extract(zip_path: Path, dest: Path, say=print) -> int:
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        for info in members:
            name = info.filename
            target = (dest / name).resolve()
            if name.startswith(("/", "\\")) or ":" in name.split("/")[0] or not target.is_relative_to(dest):
                raise ValueError(f"Unsafe path in zip: {name!r}")
        for i, info in enumerate(members, 1):
            target = (dest / info.filename).resolve()
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            count += 1
            if i % 5000 == 0:
                say(f"  extracted {i}/{len(members)} files")
    return count


def find_dataset_root(base: Path) -> Path | None:
    for cand in [base, *sorted(p for p in base.iterdir() if p.is_dir())]:
        if all((cand / sp / "images").is_dir() for sp in SPLITS):
            return cand
    return None


def run_logged(pipe: Pipeline, cmd: list[str], log: Path, label: str, heartbeat: bool = True) -> tuple[int, str]:
    log.parent.mkdir(parents=True, exist_ok=True)
    start_size = log.stat().st_size if log.exists() else 0
    start = time.time()
    with open(log, "ab") as f:
        f.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)}\n".encode("utf-8", "replace"))
        f.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=child_env())
        last_beat = start
        try:
            while proc.poll() is None:
                time.sleep(2)
                if heartbeat and time.time() - last_beat > 180:
                    pipe.say(f"  {label}: still running ({fmt_dur(time.time() - start)})")
                    last_beat = time.time()
        except BaseException:
            kill_tree(proc)
            raise
    with open(log, "rb") as f:
        f.seek(start_size)
        text = f.read().decode("utf-8", "replace")
    return proc.returncode, text


def kill_tree(proc: subprocess.Popen) -> None:
    import psutil
    try:
        parent = psutil.Process(proc.pid)
    except psutil.NoSuchProcess:
        return
    victims = parent.children(recursive=True) + [parent]
    for p in victims:
        with contextlib.suppress(psutil.Error):
            p.terminate()
    _, alive = psutil.wait_procs(victims, timeout=15)
    for p in alive:
        with contextlib.suppress(psutil.Error):
            p.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=15)


def tail(text: str, n: int = 12) -> str:
    lines = [ln for ln in text.replace("\r", "\n").splitlines() if ln.strip()]
    return "\n".join("    " + ln for ln in lines[-n:])


def step_download_and_extract(pipe: Pipeline) -> bool:
    if raw_ready():
        pipe.say("[data] raw dataset present, skipping download.")
        return True
    raw_root = RAW.parent
    raw_root.mkdir(parents=True, exist_ok=True)
    cred = credentials_found()
    if not cred:
        pipe.say(TOKEN_HELP)
        return False
    pipe.say(f"[data] Kaggle credentials found ({cred}).")
    candidates = [raw_root / "rdd-2022.zip", raw_root / "_download" / "rdd-2022.zip"]
    zip_path = next((z for z in candidates if z.is_file() and zipfile.is_zipfile(z)), None)
    if zip_path is None:
        dl = raw_root / "_download"
        shutil.rmtree(dl, ignore_errors=True)
        dl.mkdir(parents=True)
        uv = find_uv()
        cmd = [uv, "tool", "run", "--with", "six", "kaggle", "datasets", "download", KAGGLE_DATASET, "-p", str(dl)]
        pipe.say(f"[data] Downloading {KAGGLE_DATASET} (about 11 GB, can take a while) ...")
        for attempt in range(1, 4):
            t = time.time()
            rc = subprocess.run(cmd, cwd=ROOT, env=child_env()).returncode
            zips = [z for z in dl.glob("*.zip") if zipfile.is_zipfile(z)]
            if rc == 0 and zips:
                zip_path = zips[0]
                pipe.add_timing("data:download", time.time() - t)
                break
            pipe.say(f"[data] Download attempt {attempt}/3 failed (exit {rc}).")
            shutil.rmtree(dl, ignore_errors=True)
            dl.mkdir(parents=True)
            time.sleep(10)
        if zip_path is None:
            pipe.say("[data] Download failed. Check the internet connection and that the Kaggle token is valid "
                     "(a 401/403 message above means the token is wrong or expired: create a new one).\n"
                     "       Alternatively download the dataset manually from "
                     "https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022 and put rdd-2022.zip into data\\raw\\.")
            return False
    pipe.say(f"[data] Extracting {zip_path.name} ...")
    t = time.time()
    tmp = raw_root / "_extracting"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        n = safe_extract(zip_path, tmp, pipe.say)
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        pipe.say(f"[data] Extraction failed: {exc}\n       The zip is damaged or the disk is full. "
                 "Delete data\\raw\\_download and data\\raw\\rdd-2022.zip and run the command again.")
        shutil.rmtree(tmp, ignore_errors=True)
        return False
    top = find_dataset_root(tmp)
    if top is None:
        pipe.say("[data] The archive does not contain train/val/test image folders; it is not the expected dataset.")
        shutil.rmtree(tmp, ignore_errors=True)
        return False
    os.replace(top, RAW)
    shutil.rmtree(tmp, ignore_errors=True)
    zip_path.unlink()
    shutil.rmtree(raw_root / "_download", ignore_errors=True)
    pipe.add_timing("data:extract", time.time() - t)
    pipe.say(f"[data] Extracted {n} files; zip deleted.")
    return True


def step_build(pipe: Pipeline) -> bool:
    if processed_ready():
        pipe.say("[data] processed dataset already matches the manifest, skipping build.")
        return True
    pipe.say("[data] Building rdd4_v1 from the committed manifest (checks every image hash; 1-3 minutes) ...")
    t = time.time()
    cmd = [sys.executable, str(SCRIPTS / "build_dataset.py"), "--from-manifest", str(PROC / "manifest.csv"), "--overwrite"]
    rc, text = run_logged(pipe, cmd, LOGS / "build_dataset.log", "build")
    if rc != 0 or not processed_ready():
        pipe.say("[data] Dataset build failed:\n" + tail(text) +
                 "\n       If the message says hashes or counts differ, the downloaded data is not the expected "
                 "version: delete data\\raw\\RDD_SPLIT and run again.")
        return False
    pipe.add_timing("data:build", time.time() - t)
    return True


def parse_verify(text: str) -> tuple[set[str], list[str]]:
    failed, nine = set(), []
    current = None
    for line in text.splitlines():
        if line.startswith("[FAIL]"):
            current = line[6:].strip().split(".")[0]
            failed.add(current)
        elif line.startswith("["):
            current = None
        elif current == "9" and line.strip().startswith("- "):
            nine.append(line)
    return failed, nine


def step_verify(pipe: Pipeline) -> bool:
    if verified_ready():
        pipe.say("[data] dataset verification already passed, skipping.")
        return True
    pipe.say("[data] Verifying the dataset (recomputes everything from disk; 2-5 minutes) ...")
    t = time.time()
    report = PROC / "verification_report.md"
    original = report.read_bytes() if report.is_file() else None
    cmd = [sys.executable, str(SCRIPTS / "verify_dataset.py"), str(PROC), "--raw", str(RAW),
           "--source-thresholds", SOURCE_THRESHOLDS]
    rc, text = run_logged(pipe, cmd, LOGS / "verify_dataset.log", "verify")
    if report.is_file():
        shutil.copyfile(report, LOGS / "verification_report.md")
    if original is not None:
        report.write_bytes(original)
    failed, nine = parse_verify(text)
    relaxed: list[str] = []
    if rc != 0:
        phash_only = failed <= {"8", "9"} and all("phash" in ln.lower() for ln in nine)
        if failed and phash_only and "5" not in failed:
            relaxed = sorted(failed)
            pipe.say("[data] WARNING: only the pHash-based checks (" + ", ".join(relaxed) + ") failed. The image bytes "
                     "(SHA-256), labels, counts and split files all match the reference manifest, so the split is "
                     "identical to the original; the difference comes from how this machine decodes JPEGs when "
                     "recomputing pHash. Continuing; this is recorded in pipeline_env.json.")
            pipe.warnings.append(f"verify checks {relaxed} failed on pHash recomputation only (decoder differences)")
        else:
            pipe.say("[data] Dataset verification FAILED (checks " + ", ".join(sorted(failed)) + "). Details:\n" +
                     tail(text, 25) + f"\n       Full log: {LOGS / 'verify_dataset.log'}\n"
                     "       Delete data\\processed\\rdd4_v1\\train, val and test and run again; if it fails again, "
                     "send the log to the project owner.")
            return False
    pipe.add_timing("data:verify", time.time() - t)
    MARKER.write_text(json.dumps(dict(passed=True, phash_checks_relaxed=relaxed, data_path=str(PROC.resolve()),
                                      manifest_sha256=sha256_of(PROC / "manifest.csv"),
                                      verified=datetime.now().isoformat(timespec="seconds")), indent=2), encoding="utf-8")
    return True


def read_progress(csv_path: Path) -> tuple[int, float | None, float | None] | None:
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    except OSError:
        return None
    if len(rows) < 2:
        return None
    header = [h.strip() for h in rows[0]]
    last = rows[-1]
    if len(last) != len(header):
        last = rows[-2] if len(rows) > 2 else None
        if last is None or len(last) != len(header):
            return None
    d = dict(zip(header, last))
    try:
        epoch = int(float(d["epoch"]))
    except (KeyError, ValueError):
        return None
    return epoch, to_float(d.get("metrics/mAP50(B)")), to_float(d.get("metrics/mAP50-95(B)"))


def planned_epochs(run_dir: Path, default: int) -> int:
    args_yaml = run_dir / "args.yaml"
    if args_yaml.is_file():
        for line in args_yaml.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("epochs:"):
                with contextlib.suppress(ValueError):
                    return int(line.split(":")[1].strip())
    return default


def eta_text(first: tuple[float, int] | None, now: float, epoch: int, total: int) -> str:
    if first is None or epoch <= first[1]:
        return "ETA ?"
    per_epoch = (now - first[0]) / (epoch - first[1])
    return f"ETA {fmt_dur(per_epoch * (total - epoch))}"


def prepare_train(pipe: Pipeline, name: str) -> str:
    state, _ = run_state(name)
    out = ROOT / "runs" / name
    if state in ("stale", "broken"):
        aside = ROOT / "runs" / "_aborted" / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        aside.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(aside))
        pipe.say(f"[train] {name}: unusable partial run moved to {aside}; starting fresh.")
        return "fresh"
    return state


def step_train(pipe: Pipeline, job: Job) -> str:
    name = pipe.name(job)
    state = prepare_train(pipe, name)
    if state == "done":
        pipe.say(f"[train] {name}: already finished, skipping.")
        return "done"
    if pipe.stop_at and datetime.now() >= pipe.stop_at:
        pipe.say(f"[train] {name}: stop time {pipe.stop_at:%H:%M} reached, not starting.")
        return "paused"
    out = ROOT / "runs" / name
    cmd = [sys.executable, str(SCRIPTS / "train.py"), "--preset", job.preset, "--model", job.model, "--name", name,
           "--seed", str(job.seed)]
    if state == "resume":
        cmd.append("--resume")
    elif pipe.smoke:
        cmd += ["--epochs", "1", "--fraction", "0.01"]
    total_default = 1 if pipe.smoke else EPOCHS
    before = read_progress(out / "results.csv")
    pipe.say(f"[train] {name}: {'resuming' if state == 'resume' else 'starting'} ({job.model}). "
             f"Log: {LOGS / (name + '.log')}")
    log = LOGS / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    monitor = pipe.monitor
    if monitor:
        monitor.overheated.clear()
        monitor.active.set()
    result = "ok"
    seen = before[0] if before else 0
    first: tuple[float, int] | None = None
    with open(log, "ab") as f:
        f.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)}\n".encode("utf-8", "replace"))
        f.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=child_env())
        try:
            while proc.poll() is None:
                time.sleep(5)
                prog = read_progress(out / "results.csv")
                if prog and prog[0] != seen:
                    seen = prog[0]
                    now = time.time()
                    if first is None:
                        first = (now, seen)
                    total = planned_epochs(out, total_default)
                    m50 = "n/a" if prog[1] is None else f"{prog[1]:.3f}"
                    m5095 = "n/a" if prog[2] is None else f"{prog[2]:.3f}"
                    temp = monitor.temps[-1] if monitor and monitor.temps else None
                    pipe.say(f"[train] {name} epoch {seen}/{total} | mAP50 {m50} | mAP50-95 {m5095} | "
                             f"elapsed {fmt_dur(now - start)} | {eta_text(first, now, seen, total)}"
                             + (f" | GPU {temp:.0f}C" if temp is not None else ""))
                if monitor and monitor.overheated.is_set():
                    result = "overheated"
                    graceful_stop(pipe, proc, out, f"GPU stayed above {pipe.temp_limit:.0f}C for {TEMP_STRIKES} "
                                                   "checks in a row.")
                    break
                if pipe.stop_at and datetime.now() >= pipe.stop_at:
                    result = "paused"
                    graceful_stop(pipe, proc, out, f"Stop time {pipe.stop_at:%H:%M} reached.")
                    break
        except BaseException:
            kill_tree(proc)
            if monitor:
                monitor.active.clear()
            pipe.add_timing(f"{name}:train", time.time() - start)
            raise
    if monitor:
        monitor.active.clear()
    pipe.add_timing(f"{name}:train", time.time() - start)
    if result in ("overheated", "paused"):
        return result
    if proc.returncode != 0 or run_state(name)[0] != "done":
        with open(log, "rb") as lf:
            lf.seek(max(0, log.stat().st_size - 6000))
            txt = lf.read().decode("utf-8", "replace")
        pipe.say(f"[train] {name} stopped with exit code {proc.returncode}. Last log lines:\n{tail(txt)}\n"
                 f"       Full log: {log}\n       Run the same command again to continue from the last finished epoch. "
                 "If it keeps failing, send the log to the project owner. "
                 "A 'CUDA out of memory' message means the GPU is too small or busy: close other programs.")
        return "failed"
    pipe.say(f"[train] {name}: finished in {fmt_dur(time.time() - start)} (this session).")
    return "done"


def graceful_stop(pipe: Pipeline, proc: subprocess.Popen, out: Path, reason: str) -> None:
    pipe.say(f"[train] {reason} Stopping after the current epoch is saved ...")
    last = out / "weights" / "last.pt"
    mtime0 = last.stat().st_mtime if last.is_file() else 0.0
    rows0 = (read_progress(out / "results.csv") or (0,))[0]
    deadline = time.time() + 900
    while proc.poll() is None and time.time() < deadline:
        time.sleep(3)
        prog = read_progress(out / "results.csv")
        if prog and prog[0] > rows0 and last.is_file() and last.stat().st_mtime > mtime0:
            time.sleep(8)
            break
    kill_tree(proc)


def step_eval(pipe: Pipeline, job: Job) -> bool:
    name = pipe.name(job)
    out = eval_dir(pipe, name)
    if (out / "metrics.json").is_file():
        pipe.say(f"[eval] {name}: val evaluation exists, skipping.")
        return True
    cmd = [sys.executable, str(SCRIPTS / "evaluate.py"), "--weights", str(ROOT / "runs" / name / "weights" / "best.pt"),
           "--split", "val", "--name", name]
    if pipe.smoke:
        cmd += ["--limit", "64"]
    if out.exists():
        cmd.append("--overwrite")
    pipe.say(f"[eval] {name}: evaluating on the val split (about 5-15 minutes) ...")
    if pipe.monitor:
        pipe.monitor.active.set()
    t = time.time()
    rc, text = run_logged(pipe, cmd, LOGS / f"eval_{name}_val.log", f"eval {name}")
    if pipe.monitor:
        pipe.monitor.active.clear()
    pipe.add_timing(f"{name}:eval", time.time() - t)
    if rc != 0 or not (out / "metrics.json").is_file():
        pipe.say(f"[eval] {name} failed (exit {rc}):\n{tail(text)}\n       Log: {LOGS / f'eval_{name}_val.log'}. "
                 "Run the same command again to retry this step.")
        pipe.failures.append(f"{name}:eval")
        return False
    pipe.say(f"[eval] {name}: done in {fmt_dur(time.time() - t)}.")
    return True


def step_speed(pipe: Pipeline, job: Job, tag: str) -> bool:
    name = pipe.name(job)
    out = speed_dir(name, tag)
    if (out / "speed.json").is_file():
        pipe.say(f"[speed] {name}_{tag}: result exists, skipping.")
        return True
    cmd = [sys.executable, str(SCRIPTS / "benchmark_speed.py"), "--weights", str(ROOT / "runs" / name / "weights" / "best.pt"),
           "--name", f"{name}_{tag}"]
    if tag == "fp16":
        cmd.append("--half")
    if pipe.smoke:
        cmd += ["--n", "20", "--warmup", "5", "--repeats", "1"]
    if out.exists():
        cmd.append("--overwrite")
    log = LOGS / f"speed_{name}_{tag}.log"
    time.sleep(5)
    for attempt in range(1, GPU_BUSY_RETRIES + 1):
        pipe.say(f"[speed] {name}_{tag}: benchmarking (about 2 minutes). Do not use the GPU meanwhile ...")
        t = time.time()
        rc, text = run_logged(pipe, cmd, log, f"speed {name}_{tag}")
        if rc == 0 and (out / "speed.json").is_file():
            pipe.add_timing(f"{name}:speed_{tag}", time.time() - t)
            pipe.say(f"[speed] {name}_{tag}: done.")
            return True
        if "GPU is in use" in text and attempt < GPU_BUSY_RETRIES:
            pipe.say(f"[speed] The GPU is being used by another program, which would distort the timing. Close "
                     f"browsers, games and video players; retrying in {GPU_BUSY_WAIT_S} s "
                     f"({attempt}/{GPU_BUSY_RETRIES}) ...")
            time.sleep(GPU_BUSY_WAIT_S)
            continue
        break
    pipe.say(f"[speed] {name}_{tag} failed (exit {rc}):\n{tail(text)}\n       Log: {log}. "
             "If it says the GPU is in use, close other programs that use the GPU and run the command again.")
    pipe.failures.append(f"{name}:speed_{tag}")
    return False


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def collect_package_files(pipe: Pipeline) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []

    def add_tree(base: Path, skip: tuple[str, ...] = ()) -> None:
        for p in sorted(base.rglob("*")):
            if p.is_file() and not any(part in skip for part in p.relative_to(base).parts) and p.suffix != ".cache":
                items.append((p, p.relative_to(ROOT).as_posix()))

    for job in pipe.jobs:
        name = pipe.name(job)
        if (ROOT / "runs" / name).is_dir():
            add_tree(ROOT / "runs" / name)
        ev = eval_dir(pipe, name)
        if ev.is_dir():
            big = (ev / "ultralytics_val").is_dir() and dir_size(ev / "ultralytics_val") > 50 * 2**20
            add_tree(ev, skip=("ultralytics_val",) if big else ())
        for tag in ("fp32", "fp16"):
            sd = speed_dir(name, tag)
            if sd.is_dir():
                add_tree(sd)
        for log in sorted(LOGS.glob(f"*{name}*.log")):
            items.append((log, log.relative_to(ROOT).as_posix()))
    for extra in (pipe.log_path, LOGS / "build_dataset.log", LOGS / "verify_dataset.log", LOGS / "verification_report.md"):
        if extra.is_file():
            items.append((extra, extra.relative_to(ROOT).as_posix()))
    seen: set[str] = set()
    unique = []
    for p, arc in items:
        if arc not in seen:
            seen.add(arc)
            unique.append((p, arc))
    return unique


def build_env_json(pipe: Pipeline, info: dict) -> dict:
    marker = json.loads(MARKER.read_text(encoding="utf-8")) if MARKER.is_file() else None
    commit = None
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                timeout=15).stdout.strip() or None
    temps = pipe.monitor.temps if pipe.monitor else []
    return dict(
        created=datetime.now().isoformat(timespec="seconds"), hostname=socket.gethostname(), smoke=pipe.smoke,
        system=info, git_commit=commit,
        gpu=dict(name=info.get("gpu") or info.get("smi_gpu"), vram_gb=info.get("vram_gb"), driver=info.get("driver"),
                 temp_max_c_this_session=max(temps) if temps else None,
                 temp_mean_c_this_session=round(sum(temps) / len(temps), 1) if temps else None),
        versions=dict(python=info.get("python"), torch=info.get("torch"), cuda_build=info.get("cuda_build"),
                      ultralytics=info.get("ultralytics")),
        manifest_sha256=sha256_of(PROC / "manifest.csv") if (PROC / "manifest.csv").is_file() else None,
        dataset_verification=marker, timings_seconds=pipe.state().get("timings", {}),
        warnings=pipe.warnings, failed_steps=pipe.failures,
        total_wall_seconds_this_session=round(time.time() - pipe.t0, 1),
    )


def step_package(pipe: Pipeline, info: dict) -> Path | None:
    HANDOFF.mkdir(exist_ok=True)
    target = HANDOFF / f"{pipe.prefix}roadscan_results.zip"
    tmp = target.with_suffix(".zip.tmp")
    files = collect_package_files(pipe)
    if not files:
        pipe.say("[package] nothing to package yet.")
        return None
    env_json = json.dumps(build_env_json(pipe, info), indent=2, default=str)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path, arc in files:
            zf.write(path, arc)
        zf.writestr("pipeline_env.json", env_json)
    os.replace(tmp, target)
    pipe.say(f"[package] {len(files) + 1} files -> {target} ({target.stat().st_size / 2**20:.1f} MB)")
    return target


def best_epoch_text(name: str) -> str:
    csv_path = ROOT / "runs" / name / "results.csv"
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        header = [h.strip() for h in rows[0]]
        data = [dict(zip(header, r)) for r in rows[1:] if len(r) == len(header)]
        best = max(data, key=lambda d: float(d["metrics/mAP50-95(B)"]))
        return (f"best epoch {int(float(best['epoch']))}: mAP50 {float(best['metrics/mAP50(B)']):.3f}, "
                f"mAP50-95 {float(best['metrics/mAP50-95(B)']):.3f}")
    except (OSError, ValueError, KeyError, IndexError):
        return "no results.csv"


def cleanup_smoke(pipe: Pipeline) -> None:
    for job in pipe.jobs:
        name = pipe.name(job)
        for p in (ROOT / "runs" / name, ROOT / "reports" / "eval" / name, speed_dir(name, "fp32"), speed_dir(name, "fp16")):
            shutil.rmtree(p, ignore_errors=True)
        for log in LOGS.glob(f"*{name}*.log"):
            log.unlink(missing_ok=True)
    for p in (HANDOFF / "smoke_roadscan_results.zip", pipe.state_path, pipe.log_path):
        p.unlink(missing_ok=True)


def print_plan(pipe: Pipeline) -> None:
    pipe.say(f"\nPlan '{pipe.plan_name}' (re-running continues where it stopped):")
    pipe.say(f"  1. Dataset download + extract : {'done' if raw_ready() else 'TODO (needs Kaggle token)'}")
    pipe.say(f"  2. Build split from manifest  : {'done' if processed_ready() else 'TODO'}")
    pipe.say(f"  3. Verify dataset             : {'done' if verified_ready() else 'TODO'}")
    for job in pipe.jobs:
        name = pipe.name(job)
        state, epoch = run_state(name) if (ROOT / "runs" / name).exists() else ("fresh", None)
        train = {"done": "done", "resume": f"resume after epoch {epoch}", "fresh": "TODO", "stale": "TODO (partial run moved aside)",
                 "broken": "TODO (checkpoint unreadable, run moved aside)"}[state]
        pipe.say(f"  Train {name:<22}: {train} ({job.preset}, {job.model}, seed {job.seed})")
        pipe.say(f"  Val evaluation              : {'done' if (eval_dir(pipe, name) / 'metrics.json').is_file() else 'TODO'}")
        if job.speed:
            for tag in ("fp32", "fp16"):
                pipe.say(f"  Speed {tag}                  : {'done' if (speed_dir(name, tag) / 'speed.json').is_file() else 'TODO'}")
    if pipe.plan.package:
        pipe.say(f"  Package                     : {HANDOFF / (pipe.prefix + 'roadscan_results.zip')}")
    if pipe.stop_at:
        pipe.say(f"  Stop time                   : {pipe.stop_at:%Y-%m-%d %H:%M} (training pauses after the current epoch)")
    if pipe.smoke:
        pipe.say("  (smoke mode: 1 epoch on 1% of the data; smoke_* outputs are deleted at the end)")


def print_preflight(pipe: Pipeline, info: dict, errors: list[str], warns: list[str]) -> None:
    pipe.say("=== RoadScan pipeline: preflight ===")
    pipe.say(f"  OS        : {info['os']}")
    pipe.say(f"  Python    : {info['python']}")
    pipe.say(f"  PyTorch   : {info.get('torch')} (CUDA build {info.get('cuda_build')}), Ultralytics {info.get('ultralytics')}")
    if info.get("cuda_available"):
        pipe.say(f"  GPU       : {info['gpu']}, {info['vram_gb']} GB VRAM, driver {info.get('driver') or 'unknown'}")
    else:
        pipe.say(f"  GPU       : not available to PyTorch (driver {info.get('driver') or 'unknown'})")
    pipe.say(f"  Disk free : {info['disk_free_gb']} GB (need about {info['disk_needed_gb']:.0f} GB)")
    if info.get("ram_gb"):
        pipe.say(f"  RAM       : {info['ram_gb']} GB")
    pipe.say(f"  Project   : {info['project']}")
    for w in warns:
        pipe.say(f"  WARNING: {w}")
    for e in errors:
        pipe.say(f"  ERROR: {e}")


def run_all(pipe: Pipeline, info: dict) -> int:
    if pipe.smoke:
        cleanup_smoke(pipe)
    for stage in (step_download_and_extract, step_build, step_verify):
        if not stage(pipe):
            return EXIT_FAILED
    overheated = paused = False
    for job in pipe.jobs:
        name = pipe.name(job)
        outcome = step_train(pipe, job)
        if outcome == "overheated":
            overheated = True
            break
        if outcome == "paused":
            paused = True
            break
        if outcome != "done":
            pipe.failures.append(f"{name}:train")
            break
        step_eval(pipe, job)
        if job.speed:
            step_speed(pipe, job, "fp32")
            step_speed(pipe, job, "fp16")
    zip_path = step_package(pipe, info) if pipe.plan.package else None
    pipe.say("\n=== Summary ===")
    for job in pipe.jobs:
        pipe.say(f"  {pipe.name(job)}: {best_epoch_text(pipe.name(job))}")
    pipe.say(f"  Total time this session: {fmt_dur(time.time() - pipe.t0)}")
    if pipe.failures and (paused or overheated):
        pipe.say("\nSome steps did not finish: " + ", ".join(pipe.failures) + ". They are retried on the next run.")
    if paused:
        pipe.say(f"\nPaused at the stop time {pipe.stop_at:%H:%M}. Run the same command again to continue.")
        return EXIT_PAUSED
    if overheated:
        pipe.say(f"\nTraining was stopped because the GPU was hotter than {pipe.temp_limit:.0f}C for {TEMP_STRIKES} checks in a "
                 "row. Nothing is lost: let the PC cool down, improve airflow (open the case, clear dust, "
                 "close other programs), then run the same command again to continue.")
        return EXIT_OVERHEAT
    if pipe.failures:
        pipe.say("\nSome steps did not finish: " + ", ".join(pipe.failures) +
                 ". Run the same command again; finished work is kept and only the missing steps run.")
        return EXIT_FAILED
    if zip_path:
        pipe.say(f"\nAll done. Send this file back: {zip_path} ({zip_path.stat().st_size / 2**20:.1f} MB)")
    elif not pipe.plan.package:
        pipe.say(f"\nAll jobs of plan '{pipe.plan_name}' done.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end test run (1 epoch, 1%% of train); outputs are smoke_*")
    ap.add_argument("--dry-run", action="store_true", help="print preflight and plan only")
    ap.add_argument("--keep-smoke", action="store_true", help="keep smoke_* outputs after a smoke run")
    ap.add_argument("--plan", choices=sorted(PLANS), default="capacity",
                    help="job list: capacity (v8s + yolo11n, default) or ablation (docs/experiments.md)")
    ap.add_argument("--stop-at", default=None, metavar="HH:MM",
                    help="pause training at this local time (next occurrence) after the current epoch; rerun to continue")
    ap.add_argument("--temp-limit", type=float, default=TEMP_LIMIT_C, help="GPU temperature limit in C (default 85)")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        stop_at = parse_stop_at(args.stop_at, datetime.now()) if args.stop_at else None
    except ValueError:
        ap.error("--stop-at must look like 07:30")
    pipe = Pipeline(args.smoke, args.plan, stop_at, args.temp_limit)
    info, errors, warns = preflight(pipe)
    pipe.warnings.extend(warns)
    print_preflight(pipe, info, errors, warns)
    if errors:
        pipe.say("\nFix the problems marked ERROR above and run the same command again.")
        return EXIT_FAILED
    if args.dry_run:
        print_plan(pipe)
        pipe.say("\nDry run only: nothing was downloaded, built or trained.")
        return 0
    print_plan(pipe)
    pipe.monitor = GpuMonitor(pipe)
    pipe.monitor.start()
    code = EXIT_FAILED
    try:
        with keep_awake():
            pipe.say("\nWindows sleep is blocked while the pipeline runs. Do not close this window."
                     if WINDOWS or is_wsl() else "")
            code = run_all(pipe, info)
    except KeyboardInterrupt:
        pipe.say("\nInterrupted. Run the same command again to continue where it stopped.")
        code = EXIT_INTERRUPTED
    finally:
        pipe.monitor.stop_flag.set()
        if args.smoke and not args.keep_smoke and code == 0:
            cleanup_smoke(pipe)
            print("Smoke test passed; smoke_* outputs removed.")
        elif args.smoke:
            print("Smoke outputs (smoke_*) were kept for inspection under runs/, reports/ and runs/logs/.")
    return code


if __name__ == "__main__":
    sys.exit(main())
