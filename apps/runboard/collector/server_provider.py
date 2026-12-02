"""SSH-backed, read-only server provider for the RunBoard Preview."""

from datetime import datetime
import csv
import json
import logging
from io import StringIO
from pathlib import Path, PurePosixPath
import re
import shlex
from typing import Dict, Iterable, List, Optional, Tuple

from apps.runboard.shared.state_model import Snapshot, validate_snapshot

from .config import RunBoardConfig, load_live_config
from .experiment_detector import ExperimentDetector, ExperimentMetadata, _root_pid, _work_dir
from .matrix_metadata import parse_matrix_observations
from .parsers import (
    ProcessInfo,
    parse_cpu_percent,
    parse_loadavg,
    parse_meminfo,
    parse_nvidia_compute,
    parse_nvidia_gpus,
    parse_ps,
    parse_tmux_panes,
    parse_uptime,
)
from .ssh_transport import SSHError, SSHTransport


LOGGER = logging.getLogger("runboard.live")


def _parse_timestamp(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return parsed.astimezone()

PROBE_COMMAND = r"""
printf '%s\n' '__RUNBOARD_IDENTITY__'
hostname
printf '%s\n' '__RUNBOARD_CPU__'
cpu_line() { awk '/^cpu / {total=$2+$3+$4+$5+$6+$7+$8+$9; print total, $5}' /proc/stat; }
a=$(cpu_line); sleep 0.25; b=$(cpu_line); printf 'CPU %s\nCPU %s\n' "$a" "$b"
printf '%s\n' '__RUNBOARD_LOADAVG__'
cat /proc/loadavg
printf '%s\n' '__RUNBOARD_UPTIME__'
cat /proc/uptime
printf '%s\n' '__RUNBOARD_MEMINFO__'
awk '/^(MemTotal|MemAvailable|MemFree|Buffers|Cached):/ {print}' /proc/meminfo
printf '%s\n' '__RUNBOARD_GPU__'
nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits 2>&1 || true
printf '%s\n' '__RUNBOARD_GPU_COMPUTE__'
nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv,noheader,nounits 2>&1 || true
printf '%s\n' '__RUNBOARD_PROCESSES__'
ps -eo pid=,ppid=,user=,etimes=,stat=,args= --sort=pid
printf '%s\n' '__RUNBOARD_TMUX__'
tmux list-panes -a -F '#{session_name}|#{window_index}|#{pane_index}|#{pane_pid}|#{pane_current_path}|#{pane_current_command}' 2>&1 || true
"""


def _sections(text: str) -> Dict[str, str]:
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for line in text.splitlines():
        if line.startswith("__RUNBOARD_") and line.endswith("__"):
            current = line.strip("_")
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return {key: "\n".join(lines) for key, lines in sections.items()}


def _metadata_command(cells: Dict[int, str]) -> str:
    chunks: List[str] = []
    for root_pid, cell in sorted(cells.items()):
        quoted = shlex.quote(cell)
        # Accepted runners do not all put metadata at the cell root.
        # Discover by filename/format, never by experiment name or path.
        chunks.append(
            "plan=$(find {0} -maxdepth 7 -type f -name 'experiment_plan.json' "
            "-print 2>/dev/null | head -1); "
            "printf '__RUNBOARD_META__ {1} plan\\n'; "
            "if [ -n \"$plan\" ]; then cat \"$plan\"; printf '\\n'; fi".format(quoted, root_pid)
        )
        chunks.append(
            "latest=$(find {0} -maxdepth 7 -type f -name 'latest_round.json' "
            "-print 2>/dev/null | head -1); "
            "printf '__RUNBOARD_META__ {1} latest\\n'; "
            "if [ -n \"$latest\" ]; then cat \"$latest\"; printf '\\n'; fi".format(quoted, root_pid)
        )
        chunks.append(
            "status=$(find {0} -maxdepth 7 -type f -name 'formal_matrix_status.tsv' "
            "-print 2>/dev/null | head -1); "
            "printf '__RUNBOARD_META__ {1} status\\n'; "
            "if [ -n \"$status\" ]; then cat \"$status\"; printf '\\n'; fi".format(quoted, root_pid)
        )
        chunks.append(
            "printf '__RUNBOARD_LOG__ {0}\\n'; "
            "log=$(find {1} -maxdepth 7 -type f -name 'training.log' "
            "-print 2>/dev/null | head -1); "
            "if [ -z \"$log\" ]; then log=$(find {1} -maxdepth 7 -type f "
            "\\( -name '*.log' -o -name '*.out' \\) -print 2>/dev/null | head -1); fi; "
            "if [ -n \"$log\" ]; then tail -200 \"$log\"; fi".format(root_pid, quoted)
        )
    return "\n".join(chunks) or "printf '%s\\n' '__RUNBOARD_META_EMPTY__'"


def _matrix_metadata_command(cells: Dict[int, str]) -> str:
    """Emit matrix plans and manifests using read-only shell commands.

    Some accepted experiments keep the active cell in a shard plan such as
    ``formal_kgcoop_shard_plan.json`` while the authoritative 45-cell plan is
    a sibling ``formal_matrix_plan.json``.  Emit both candidates with a
    source token; the parser chooses the candidate containing the active
    run_id and prefers the larger authoritative plan.
    """
    chunks: List[str] = []
    for root_pid, work_dir in sorted(cells.items()):
        quoted_work_dir = shlex.quote(work_dir)
        # Do not require a particular ``.../cells/<cell>`` layout.  Accepted
        # runners also keep a centralized audit outside the active work dir.
        chunks.append(
            "plan_source=0; seen_plans=''; "
            "for base in {0} {0}/.. {0}/../.. {0}/../../.. {0}/../../../.. "
            "{0}/../../../../.. {0}/../../../../../..; do "
            "for plan in $(find \"$base\" -maxdepth 5 -type f "
            "\\( -name 'formal_matrix_plan.json' -o -name '*shard*plan*.json' "
            "-o -name 'formal_matrix_completion_audit.json' \\) "
            "-print 2>/dev/null); do "
            "case \"|$seen_plans|\" in *\"|$plan|\"*) continue;; esac; "
            "seen_plans=\"$seen_plans|$plan\"; "
            "printf '__RUNBOARD_MATRIX_PLAN__ {1} p%s\\n' \"$plan_source\"; "
            "cat \"$plan\" 2>/dev/null || true; printf '\\n'; "
            "plan_dir=${{plan%/*}}; "
            "for manifest in \"$plan_dir\"/cells/*/completion_manifest.json; do "
            "if [ -f \"$manifest\" ]; then "
            "printf '__RUNBOARD_MATRIX_COMPLETION__ {1} p%s\\n' \"$plan_source\"; "
            "cat \"$manifest\"; printf '\\n'; fi; done; "
            "plan_source=$((plan_source+1)); done; done; "
            "for plan in $(find \"$HOME\" -maxdepth 10 -type f "
            "\\( -name 'formal_matrix_plan.json' -o -name '*shard*plan*.json' "
            "-o -name 'formal_matrix_completion_audit.json' \\) "
            "-print 2>/dev/null); do "
            "case \"|$seen_plans|\" in *\"|$plan|\"*) continue;; esac; "
            "seen_plans=\"$seen_plans|$plan\"; "
            "printf '__RUNBOARD_MATRIX_PLAN__ {1} p%s\\n' \"$plan_source\"; "
            "cat \"$plan\" 2>/dev/null || true; printf '\\n'; "
            "plan_dir=${{plan%/*}}; "
            "for manifest in \"$plan_dir\"/cells/*/completion_manifest.json; do "
            "if [ -f \"$manifest\" ]; then "
            "printf '__RUNBOARD_MATRIX_COMPLETION__ {1} p%s\\n' \"$plan_source\"; "
            "cat \"$manifest\"; printf '\\n'; fi; done; "
            "plan_source=$((plan_source+1)); done".format(quoted_work_dir, root_pid)
        )
    return "\n".join(chunks) or "printf '%s\\n' '__RUNBOARD_MATRIX_EMPTY__'"


def _cwd_command(pids: Iterable[int]) -> str:
    values = [str(pid) for pid in sorted(set(pids)) if int(pid) > 0]
    if not values:
        return "printf '%s\\n' '__RUNBOARD_CWD_EMPTY__'"
    return "\n".join(
        "printf '__RUNBOARD_CWD__ %s ' '{}'; readlink -f /proc/{}/cwd 2>/dev/null || true".format(pid, pid)
        for pid in values
    )


def _positive_int(value: object) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str) and value.strip().isdigit() and int(value.strip()) > 0:
        return int(value.strip())
    return None


def _plan_integer(value: Dict[str, object], protocol: Dict[str, object], keys: Tuple[str, ...]) -> Optional[int]:
    for source in (protocol, value):
        for key in keys:
            parsed = _positive_int(source.get(key))
            if parsed is not None:
                return parsed
    return None


def _parse_log_progress(content: str, iters_per_round: Optional[int]) -> Optional[int]:
    explicit = list(re.finditer(
        r"(?:epoch|round)\s*(?:\(train\))?\s*[:=]?\s*\[?\s*(\d+)\s*/\s*(\d+)",
        content,
        re.IGNORECASE,
    ))
    if explicit:
        current = int(explicit[-1].group(1))
        reported_total = int(explicit[-1].group(2))
        return current if current > 0 and reported_total > 0 else None

    iterations = list(re.finditer(
        r"Iter\s*\(\s*train\s*\)\s*\[\s*(\d+)\s*/\s*(\d+)",
        content,
        re.IGNORECASE,
    ))
    if not iterations or not iters_per_round:
        return None
    current_iteration = int(iterations[-1].group(1))
    if current_iteration <= 0:
        return None
    # The log reports optimizer iterations while RunBoard reports the
    # current cell epoch/round.
    return (current_iteration + iters_per_round - 1) // iters_per_round


def _parse_status_row(content: str) -> Optional[Dict[str, object]]:
    rows = csv.DictReader(StringIO(content), delimiter="\t")
    try:
        row = next(rows)
    except StopIteration:
        return None
    if not row:
        return None
    parsed: Dict[str, object] = {}
    for key in ("dataset", "start_time"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            parsed[key] = value.strip()
    seed = _positive_int(row.get("seed"))
    if seed is not None:
        parsed["seed"] = seed
    return parsed


def _parse_metadata(text: str, logger: logging.Logger) -> Tuple[Dict[int, ExperimentMetadata], Dict[int, bool]]:
    metadata: Dict[int, ExperimentMetadata] = {}
    errors: Dict[int, bool] = {}
    current: Optional[Tuple[int, str]] = None
    buffer: List[str] = []

    def flush() -> None:
        if current is None:
            return
        pid, kind = current
        content = "\n".join(buffer).strip()
        if kind == "log":
            errors[pid] = bool(content and any(token in content.lower() for token in ("traceback", "runtimeerror", "cuda out of memory", "error")))
            previous = metadata.get(pid, ExperimentMetadata())
            current_round = _parse_log_progress(content, previous.iters_per_round)
            if current_round is not None:
                metadata[pid] = ExperimentMetadata(
                    name=previous.name,
                    dataset=previous.dataset,
                    seed=previous.seed,
                    total_round=previous.total_round,
                    current_round=current_round,
                    metric_name=previous.metric_name,
                    metric_value=previous.metric_value,
                    error=previous.error,
                    progress_scope=previous.progress_scope,
                    started_at=previous.started_at,
                    started_at_source=previous.started_at_source,
                    iters_per_round=previous.iters_per_round,
                )
            return
        if not content:
            return
        previous = metadata.get(pid, ExperimentMetadata())
        if kind == "status":
            value = _parse_status_row(content)
            if value is None:
                return
            started_at = _parse_timestamp(value.get("start_time")) or previous.started_at
            metadata[pid] = ExperimentMetadata(
                name=previous.name,
                dataset=value.get("dataset") or previous.dataset,
                seed=value.get("seed") if value.get("seed") is not None else previous.seed,
                total_round=previous.total_round,
                current_round=previous.current_round,
                metric_name=previous.metric_name,
                metric_value=previous.metric_value,
                error=previous.error,
                progress_scope=previous.progress_scope,
                started_at=started_at,
                started_at_source="RELIABLE" if started_at is not None else previous.started_at_source,
                iters_per_round=previous.iters_per_round,
            )
            return
        try:
            value = json.loads(content)
        except ValueError as error:
            logger.debug("metadata JSON ignored for root %s: %s", pid, error)
            return
        if kind == "plan":
            protocol = value.get("protocol") if isinstance(value, dict) else {}
            protocol = protocol if isinstance(protocol, dict) else {}
            explicit_started = None
            explicit_started_source = None
            if isinstance(value, dict):
                for key in ("startedAt", "started_at", "startTime", "start_time"):
                    explicit_started = _parse_timestamp(value.get(key))
                    if explicit_started is not None:
                        explicit_started_source = "RELIABLE"
                        break
                if explicit_started is None:
                    for key in ("createdAt", "created_at"):
                        explicit_started = _parse_timestamp(value.get(key))
                        if explicit_started is not None:
                            explicit_started_source = "INFERRED"
                            break
            total_round = _plan_integer(
                value,
                protocol,
                ("global_rounds", "rounds", "total_rounds", "epochs", "total_epochs"),
            )
            iters_per_round = _plan_integer(
                value,
                protocol,
                ("iters_per_round", "itersPerRound", "iters_per_epoch", "itersPerEpoch"),
            )
            seed = value.get("seed")
            if seed is None:
                seed = protocol.get("seed")
            metadata[pid] = ExperimentMetadata(
                name=(value.get("run_id") or value.get("experiment") or previous.name),
                dataset=value.get("dataset") or previous.dataset,
                seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else previous.seed,
                total_round=total_round or previous.total_round,
                current_round=previous.current_round,
                metric_name=previous.metric_name,
                metric_value=previous.metric_value,
                error=previous.error,
                progress_scope=previous.progress_scope,
                started_at=explicit_started or previous.started_at,
                started_at_source=explicit_started_source or previous.started_at_source,
                iters_per_round=iters_per_round or previous.iters_per_round,
            )
        elif kind == "latest":
            round_value = value.get("round") if isinstance(value, dict) else None
            metadata[pid] = ExperimentMetadata(
                name=previous.name,
                dataset=previous.dataset,
                seed=previous.seed,
                total_round=previous.total_round,
                current_round=round_value if isinstance(round_value, int) else previous.current_round,
                metric_name=previous.metric_name,
                metric_value=previous.metric_value,
                error=previous.error,
                progress_scope=previous.progress_scope,
                started_at=previous.started_at,
                started_at_source=previous.started_at_source,
                iters_per_round=previous.iters_per_round,
            )

    for line in text.splitlines():
        if line.startswith("__RUNBOARD_META__ ") or line.startswith("__RUNBOARD_LOG__ "):
            flush()
            buffer = []
            fields = line.split()
            if line.startswith("__RUNBOARD_META__ ") and len(fields) == 3:
                current = (int(fields[1]), fields[2])
            elif line.startswith("__RUNBOARD_LOG__ ") and len(fields) == 2:
                current = (int(fields[1]), "log")
            else:
                current = None
        elif current is not None:
            buffer.append(line)
    flush()
    for pid, has_error in errors.items():
        previous = metadata.get(pid, ExperimentMetadata())
        metadata[pid] = ExperimentMetadata(
            name=previous.name,
            dataset=previous.dataset,
            seed=previous.seed,
            total_round=previous.total_round,
            current_round=previous.current_round,
            metric_name=previous.metric_name,
            metric_value=previous.metric_value,
            error=has_error,
            progress_scope=previous.progress_scope,
            started_at=previous.started_at,
            started_at_source=previous.started_at_source,
            iters_per_round=previous.iters_per_round,
        )
    return metadata, errors


def _metadata_cells(processes: Dict[int, ProcessInfo], roots: Iterable[int]) -> Dict[int, str]:
    cells: Dict[int, str] = {}
    for root in roots:
        commands = [process.command for process in processes.values() if _root_pid(process.pid, processes) == root]
        work_dir = next((_work_dir(command) for command in commands if _work_dir(command)), None)
        if work_dir:
            cells[root] = work_dir
    return cells


def _aggregate_gpu(gpus: List[object]) -> Dict[str, Optional[float]]:
    if not gpus:
        return {"name": None, "utilizationPercent": None, "memoryUsedGiB": None, "memoryTotalGiB": None, "temperatureC": None}  # type: ignore
    values = gpus
    names = [item.name for item in values if item.name]
    util = [item.utilization_percent for item in values if item.utilization_percent is not None]
    used = [item.memory_used_mib for item in values if item.memory_used_mib is not None]
    total = [item.memory_total_mib for item in values if item.memory_total_mib is not None]
    temperature = [item.temperature_c for item in values if item.temperature_c is not None]
    devices = [{
        "index": str(item.index if item.index is not None else ordinal),
        "uuid": item.uuid,
        "name": item.name or "GPU",
        "utilizationPercent": item.utilization_percent,
        "memoryUsedGiB": item.memory_used_mib / 1024.0 if item.memory_used_mib is not None else None,
        "memoryTotalGiB": item.memory_total_mib / 1024.0 if item.memory_total_mib is not None else None,
        "temperatureC": item.temperature_c,
        "experiments": [],
    } for ordinal, item in enumerate(values) if item.uuid]
    return {
        "name": names[0] if len(names) == 1 else ("{} GPUs".format(len(names)) if names else None),
        "utilizationPercent": sum(util) / len(util) if util else None,
        "memoryUsedGiB": sum(used) / 1024.0 if used else None,
        "memoryTotalGiB": sum(total) / 1024.0 if total else None,
        "temperatureC": max(temperature) if temperature else None,
        "devices": devices,
    }  # type: ignore


def _codex_usage(root: Path) -> Dict[str, object]:
    # Quota is intentionally not fabricated in the Server Provider.  The
    # separate Codex provider owns this data; until it succeeds, preserve
    # unknown semantics instead of showing a misleading 0%.
    return {"fiveHourPercent": None, "fiveHourReset": "unknown",
            "weekPercent": None, "weekReset": "unknown", "resetCards": None}


def make_offline_snapshot(root: Path, error: str,
                          server_id: str = "SERVER-01",
                          display_name: str = "SERVER-01") -> Snapshot:
    return validate_snapshot({
        "schemaVersion": 1,
        "source": "live",
        "collectionError": error,
        "server": {
            "id": server_id,
            "displayName": display_name,
            "hostname": None,
            "status": "offline",
            "cpuPercent": None,
            "ram": {"usedGiB": None, "totalGiB": None, "usedPercent": None},
            "loadAverage": {"one": None, "five": None, "fifteen": None},
            "uptimeSeconds": None,
            "gpu": {"name": None, "utilizationPercent": None, "memoryUsedGiB": None, "memoryTotalGiB": None, "temperatureC": None},
        },
        "experiments": [],
        "codexUsage": _codex_usage(root),
        "updatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
    })


class SSHServerProvider:
    """Collect one normalized snapshot. Every remote command is read-only."""

    def __init__(self, root: Path, config: RunBoardConfig, logger: Optional[logging.Logger] = None) -> None:
        self.root = root
        self.config = config
        self.logger = logger or LOGGER
        self.transport = SSHTransport(config.ssh)

    @classmethod
    def from_local_config(cls, root: Path, logger: Optional[logging.Logger] = None) -> "SSHServerProvider":
        return cls(root, load_live_config(root), logger)

    def collect(self) -> Snapshot:
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            probe = self.transport.run(PROBE_COMMAND).stdout
            snapshot = self._from_probe(probe, now)
            self.logger.info("live collection succeeded: experiments=%d", len(snapshot.experiments))
            return snapshot
        except SSHError as error:
            self.logger.error("live collection failed: %s", error)
            return validate_snapshot(self._offline_snapshot(now, str(error)))
        except Exception as error:
            self.logger.exception("live collection parsing failed")
            return validate_snapshot(self._offline_snapshot(now, "parse error: {}".format(error)))

    def _from_probe(self, text: str, now: str) -> Snapshot:
        sections = _sections(text)
        processes = parse_ps(sections.get("RUNBOARD_PROCESSES", ""))
        gpu_processes = parse_nvidia_compute(sections.get("RUNBOARD_GPU_COMPUTE", ""))
        gpus = parse_nvidia_gpus(sections.get("RUNBOARD_GPU", ""))
        panes = parse_tmux_panes(sections.get("RUNBOARD_TMUX", ""))
        del panes  # Parsed to keep the observation boundary explicit; detector uses PPID first.
        detector = ExperimentDetector()
        observation_time = _parse_timestamp(now) or datetime.now().astimezone()
        preliminary = detector.detect(processes, gpu_processes, now=observation_time)
        roots = [int(item["_rootPid"]) for item in preliminary]

        cwd_pids = set(roots) | {item.pid for item in gpu_processes}
        cwd_result = self.transport.run(_cwd_command(cwd_pids)).stdout if cwd_pids else ""
        for line in cwd_result.splitlines():
            fields = line.split(None, 2)
            if len(fields) == 3 and fields[0] == "__RUNBOARD_CWD__":
                try:
                    if int(fields[1]) in processes:
                        processes[int(fields[1])].cwd = fields[2].strip() or None
                except ValueError:
                    pass

        cells = _metadata_cells(processes, roots)
        metadata_text = self.transport.run(_metadata_command(cells)).stdout if cells else ""
        matrix_text = self.transport.run(_matrix_metadata_command(cells)).stdout if cells else ""
        metadata, log_errors = _parse_metadata(metadata_text, self.logger)
        for root_pid, has_error in log_errors.items():
            previous = metadata.get(root_pid, ExperimentMetadata())
            metadata[root_pid] = ExperimentMetadata(
                name=previous.name, dataset=previous.dataset, seed=previous.seed,
                total_round=previous.total_round, current_round=previous.current_round,
                metric_name=previous.metric_name, metric_value=previous.metric_value, error=has_error,
                progress_scope=previous.progress_scope,
                started_at=previous.started_at, started_at_source=previous.started_at_source,
                iters_per_round=previous.iters_per_round,
            )
        experiments = detector.detect(processes, gpu_processes, metadata, now=observation_time)
        gpu_devices = _aggregate_gpu(gpus).get("devices", [])
        for device in gpu_devices:
            device["experiments"] = []
        device_by_uuid = {device["uuid"]: device for device in gpu_devices}
        for experiment in experiments:
            for gpu_uuid in experiment.get("_gpuUUIDs", []):
                target = device_by_uuid.get(gpu_uuid)
                assignment = {key: experiment.get(key) for key in ("name", "user", "status")}
                assignment["memoryMiB"] = experiment.get("_gpuMemoryByUUID", {}).get(gpu_uuid, 0)
                if target is not None:
                    target["experiments"].append(assignment)
        for device in gpu_devices:
            device["experiments"].sort(key=lambda item: (-item["memoryMiB"], item["name"], item["user"]))
        active_hints = {
            int(item["_rootPid"]): {
                "name": item.get("name"),
                "dataset": item.get("dataset"),
                "seed": item.get("seed"),
                "method": item.get("name"),
                "commandIdentity": item.get("_commandIdentity"),
                "workDir": item.get("_cwd") or cells.get(int(item["_rootPid"])),
            }
            for item in experiments
        }
        matrix_by_root = parse_matrix_observations(
            matrix_text,
            {root_pid: PurePosixPath(cell).name for root_pid, cell in cells.items()},
            self.config.job_display_names,
            active_hints,
        )
        clean_experiments = [
            {key: value for key, value in item.items() if not key.startswith("_")}
            for item in experiments
        ]
        job = None
        if experiments:
            matrix = matrix_by_root.get(int(experiments[0]["_rootPid"]))
            # A plan found elsewhere is not enough.  The active process must
            # be joined to exactly one cell before matrix fields reach the UI;
            # otherwise an unrelated 45-cell audit could be displayed.
            if matrix and matrix.current_cell is not None:
                job = {
                    "name": matrix.job_name,
                    "matrixCompleted": matrix.matrix_completed,
                    "matrixTotal": matrix.matrix_total,
                    "currentCell": matrix.current_cell,
                    "method": matrix.method,
                    "matrixProgressPercent": matrix.matrix_progress_percent,
                    "progressScope": "matrix-cells",
                }
                job = {key: value for key, value in job.items() if value is not None}

        meminfo = parse_meminfo(sections.get("RUNBOARD_MEMINFO", ""))
        total_kib = meminfo.get("MemTotal")
        available_kib = meminfo.get("MemAvailable")
        if total_kib is not None and available_kib is not None:
            used_kib = max(0, total_kib - available_kib)
            used_percent = 100.0 * used_kib / total_kib if total_kib else None
        else:
            used_kib = None
            used_percent = None
        load = parse_loadavg(sections.get("RUNBOARD_LOADAVG", ""))
        uptime = parse_uptime(sections.get("RUNBOARD_UPTIME", ""))
        cpu = parse_cpu_percent(sections.get("RUNBOARD_CPU", ""))
        gpu = _aggregate_gpu(gpus)
        gpu["devices"] = gpu_devices
        gpu_text = sections.get("RUNBOARD_GPU", "")
        degraded = cpu is None or total_kib is None or (not gpus and "NVIDIA-SMI" in gpu_text)
        errors = []
        if cpu is None:
            errors.append("CPU unavailable")
        if total_kib is None:
            errors.append("RAM unavailable")
        if not gpus and "NVIDIA-SMI" in gpu_text:
            errors.append("nvidia-smi unavailable")
        state = {
            "schemaVersion": 1,
            "source": "live",
            "collectionError": "; ".join(errors) or None,
            "server": {
                "id": self.config.server_id,
                "displayName": self.config.display_name,
                # The public state contract uses the configured display name;
                # never propagate the remote machine hostname into RB1/Preview.
                "hostname": None,
                "status": "degraded" if degraded else "online",
                "cpuPercent": cpu,
                "ram": {
                    "usedGiB": used_kib / 1024.0 / 1024.0 if used_kib is not None else None,
                    "totalGiB": total_kib / 1024.0 / 1024.0 if total_kib is not None else None,
                    "usedPercent": used_percent,
                },
                "loadAverage": {"one": load[0] if load else None, "five": load[1] if load else None, "fifteen": load[2] if load else None},
                "uptimeSeconds": uptime,
                "gpu": gpu,
            },
            "experiments": clean_experiments,
            "codexUsage": _codex_usage(self.root),
            "updatedAt": now,
        }
        if job is not None:
            state["job"] = job
        return validate_snapshot(state)

    def _offline_snapshot(self, now: str, error: str) -> Dict[str, object]:
        return {
            "schemaVersion": 1,
            "source": "live",
            "collectionError": error,
            "server": {
                "id": self.config.server_id,
                "displayName": self.config.display_name,
                "hostname": None,
                "status": "offline",
                "cpuPercent": None,
                "ram": {"usedGiB": None, "totalGiB": None, "usedPercent": None},
                "loadAverage": {"one": None, "five": None, "fifteen": None},
                "uptimeSeconds": None,
                "gpu": {"name": None, "utilizationPercent": None, "memoryUsedGiB": None, "memoryTotalGiB": None, "temperatureC": None},
            },
            "experiments": [],
            "codexUsage": _codex_usage(self.root),
            "updatedAt": now,
        }
