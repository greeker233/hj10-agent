"""Run one issue unattended and write its patch, JSONL trace, and metrics."""

import argparse
import json
import shlex
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .base_agent import MiniAgent, OllamaModelClient, SessionStore, WorkspaceContext, now
from .metrics import MeteredModelClient, RunLogger
from .patching import PatchManager
from .planning import PlanningAgent
from .recovery import RecoveryRunner, run_tests
from .repo_map import build_repo_map, render_for_prompt as render_map
from .retrieval import index_repo, render_for_prompt as render_snippets, retrieve


class TaskTimeoutError(TimeoutError):
    pass


@contextmanager
def _time_limit(seconds):
    if not seconds or seconds <= 0 or not hasattr(signal, "setitimer"):
        yield
        return
    try:
        previous_handler = signal.getsignal(signal.SIGALRM)

        def raise_timeout(signum, frame):
            raise TaskTimeoutError(f"Task exceeded the {seconds}-second timeout.")

        signal.signal(signal.SIGALRM, raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, float(seconds))
    except ValueError:
        yield
        return
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _run_git(root, args, allowed_returncodes=(0,)):
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode not in allowed_returncodes:
        raise RuntimeError(result.stderr.strip() or f"git command failed: {' '.join(args)}")
    return result.stdout


def build_arg_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Run the mini coding agent on one issue without interactive input.",
    )
    parser.add_argument("--task", required=True, help="Path to a UTF-8 issue text file.")
    parser.add_argument("--cwd", required=True, help="Target repository directory.")
    parser.add_argument("--config", default="configs/default.json", help="Run configuration JSON.")
    parser.add_argument("--output", default="results/patch.diff", help="Patch output path.")
    parser.add_argument("--model", help="Override the configured Ollama model.")
    parser.add_argument("--host", help="Override the configured Ollama host.")
    parser.add_argument("--approval", choices=("auto", "never"), default="auto", help="Risky tool approval policy.")
    parser.add_argument("--max-steps", type=int, help="Override the tool-step budget.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum generated tokens per model call.")
    parser.add_argument("--ollama-timeout", type=float, default=300, help="Timeout for each Ollama request.")
    parser.add_argument("--timeout", type=float, help="Whole-task timeout in seconds; zero disables it.")
    parser.add_argument("--no-map", action="store_true", help="Disable repository-map prompt injection.")
    parser.add_argument("--no-retrieval", action="store_true", help="Disable BM25 snippet prompt injection.")
    parser.add_argument("--no-planning", action="store_true")
    parser.add_argument("--no-recovery", action="store_true")
    parser.add_argument("--bare", action="store_true", help="Disable all four enhancements.")
    parser.add_argument("--task-id", help="SWE-bench instance_id (defaults to issue filename stem).")
    parser.add_argument("--test-command", help="Trusted visible development tests, run at repository root.")
    parser.add_argument("--test-timeout", type=int, help="Per-test timeout, 1 to 120 seconds.")
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--recovery-rounds", type=int)
    parser.add_argument("--model-profile", choices=("weak", "medium", "strong"),
                        help="Use configs/member2_models.json. Medium and strong use paid APIs.")
    return parser


class BatchAgent(PlanningAgent):
    """Keep the same basic tools in every ablation. Only the caller chooses tests."""

    def __init__(self, *args, command, test_timeout, **kwargs):
        self.command = command
        self.test_timeout = test_timeout
        super().__init__(*args, max_depth=0, **kwargs)

    def build_tools(self):
        tools = super().build_tools()
        del tools["run_shell"]
        tools["run_tests"] = dict(schema={}, risky=True,
            description="Run the configured visible checks with empty args {}.",
            run=lambda args: run_tests(self.root, self.command, self.test_timeout)["summary"])
        tools["write_file"]["description"] = "Create a new file only. Use patch_file for existing files."
        return tools

    def path(self, raw_path):
        path = super().path(raw_path)
        if any(part.lower() == ".git" for part in path.relative_to(self.root).parts):
            raise ValueError("Git metadata is outside the edit and read scope")
        return path

    def validate_tool(self, name, args):
        if name == "write_file" and self.path(args["path"]).exists():
            raise ValueError("Use patch_file with unique old_text for existing files.")
        if name == "run_tests" and args:
            raise ValueError("run_tests takes no arguments")
        return super().validate_tool(name, args)


class TracedClient(MeteredModelClient):
    """One ledger entry per request, including errors and rejected over-budget replies."""

    def __init__(self, *args, emit, **kwargs):
        super().__init__(*args, layer="edit", **kwargs)
        self.emit = emit

    def _request(self, prompt, max_new_tokens):
        self.raw = super()._request(prompt, max_new_tokens)
        if self.layer == "edit":
            kind, payload = MiniAgent.parse(self.raw)
            if kind == "tool" and payload.get("name") == "submit_plan":
                self.layer = "planning"
        return self.raw

    def complete(self, prompt, max_new_tokens):
        start = len(self.logger.events)
        previous = self.layer
        self.raw = None
        try:
            return super().complete(prompt, max_new_tokens)
        finally:
            self.layer = previous
            if len(self.logger.events) > start:
                call = self.logger.events[-1]
                self.emit("model_call", prompt=str(prompt), raw_output=self.raw,
                          token_source="model" if call["prompt_tokens"] is not None else "unknown", **call)


def collect_patch(root, patches):
    # Only agent edits belong in the prediction, not files produced by tests.
    chunks = []
    for name, entry in sorted(patches.entries.items()):
        if (root / name).is_symlink():
            raise ValueError("Cannot export a symlink as a source edit")
        if entry["existed"]:
            args = ["--literal-pathspecs", "diff", "--no-ext-diff", "--binary", "--no-color", "HEAD", "--", name]
            chunks.append(_run_git(root, args))
        elif (root / name).is_file():
            args = ["diff", "--no-index", "--no-ext-diff", "--binary", "--no-color", "--", "/dev/null", name]
            chunks.append(_run_git(root, args, (0, 1)))
    return "".join(chunks)


def navigation(root, issue, layers, budgets, emit):
    contexts = []
    if layers["map"]:
        start = time.perf_counter()
        text = build_repo_map(root, token_budget=budgets.get("map_tokens", 800), issue_text=issue)
        contexts.append(render_map(text))
        emit("map_built", characters=len(text), content=text, wall_seconds=time.perf_counter()-start)
    if layers["retrieval"]:
        start = time.perf_counter()
        index = index_repo(root)
        snippets = retrieve(issue, index, top_k=budgets.get("retrieval_top_k", 8))
        contexts.append(render_snippets(snippets, token_budget=budgets.get("retrieval_tokens", 2000)))
        emit("retrieval_built", indexed_documents=len(index), snippets=snippets,
             wall_seconds=time.perf_counter()-start)
    return contexts


def settings(args, config):
    switches = ("map", "retrieval", "planning", "recovery")
    layers = {k: config.get("layers", {}).get(k, True) for k in (*switches, "patch")}
    if not all(isinstance(v, bool) for v in layers.values()) or not layers["patch"]:
        raise ValueError("Use boolean layer flags. The common patch mechanism must stay enabled.")
    for key in switches:
        if args.bare or getattr(args, "no_" + key):
            layers[key] = False
    off = [k for k in switches if not layers[k]]
    variant = "bare" if len(off) == len(switches) else "no-" + "-".join(off) if off else "full"
    budgets = dict(config.get("budgets", {}))
    for key, value in (("max_steps", args.max_steps), ("max_calls", args.max_calls),
                       ("max_tokens_per_task", args.max_tokens), ("recovery_rounds", args.recovery_rounds),
                       ("test_timeout", args.test_timeout), ("task_timeout_seconds", args.timeout)):
        if value is not None:
            budgets[key] = value
    budgets.setdefault("max_steps", 8)
    budgets.setdefault("recovery_rounds", 3)
    budgets.setdefault("max_tokens_per_task", 100000)
    budgets.setdefault("test_timeout", 60)
    budgets.setdefault("task_timeout_seconds", 1800)
    explicit_command = args.test_command if args.test_command is not None else config.get("test_command")
    if explicit_command is not None and (not isinstance(explicit_command, str) or not explicit_command.strip()):
        raise ValueError("Development test command must be non-empty")
    if budgets["task_timeout_seconds"] < 0 or args.ollama_timeout <= 0:
        raise ValueError("Invalid timeout")
    if not 1 <= budgets["test_timeout"] <= 120 or budgets["max_steps"] < 1 or args.max_new_tokens < 1:
        raise ValueError("Invalid test timeout or generation limits")
    decoding = dict(temperature=0.2, top_p=0.9, num_ctx=16384, seed=42)
    decoding.update(config.get("decoding", {}))
    profile = dict(provider="ollama", model=args.model or config.get("model", "qwen3:8b"))
    if args.model_profile:
        if args.model or args.host:
            raise ValueError("--model-profile cannot be combined with --model or --host")
        path = Path(__file__).resolve().parents[1] / "configs/member2_models.json"
        profile = json.loads(path.read_text(encoding="utf-8"))["profiles"][args.model_profile]
        decoding.update(seed=profile["seed"], num_ctx=profile["num_ctx"])
    command = explicit_command or f"{shlex.quote(sys.executable)} -m pytest -x -q"
    return dict(config=variant, layers=layers, budgets=budgets, decoding=decoding,
                provider=profile["provider"], model=profile["model"], model_profile=args.model_profile,
                compute_source="local" if profile["provider"] == "ollama" else "api",
                test_command=command, max_new_tokens=args.max_new_tokens)


def make_client(args, config, options, trace):
    decoding = options["decoding"]
    if options["provider"] == "qwen-api":
        from .member2_qwen_api import RecordedQwenClient
        if (decoding["temperature"], decoding["top_p"]) != (0.2, 0.9):
            raise ValueError("Qwen API adapter requires temperature=0.2, top_p=0.9")
        return RecordedQwenClient(trace, options["model"], seed=decoding["seed"])
    return OllamaModelClient(options["model"], args.host or config.get("host", "http://127.0.0.1:11434"),
                             timeout=args.ollama_timeout, **decoding)


def run_task(args, model_client=None):
    root = Path(args.cwd).expanduser().resolve()
    task = Path(args.task).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    log, meta = output.with_suffix(".log"), output.with_suffix(".json")
    if output.suffix not in (".diff", ".patch") or log.is_symlink() or meta.is_symlink():
        raise ValueError("Use a .diff or .patch path with regular log and JSON sidecars")
    if root in output.parents or output == root or len({output, log, meta}) != 3:
        raise ValueError("Use a .diff output outside the target repository")
    if {task, Path(args.config).expanduser().resolve()} & {output, log, meta}:
        raise ValueError("Output must not overwrite inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    task_id = args.task_id or task.stem
    started = time.perf_counter()
    result = dict(run_id=run_id, task_id=task_id, task=str(task), cwd=str(root), started_at=now(),
                  patch_path=str(output), log_path=str(log), session_path=None, ledger_path=None,
                  final_response=None, error=None, status="error", recovery=None, metrics={})
    output.write_bytes(b"")
    log.write_bytes(b"")
    meta.write_text(json.dumps(dict(run_id=run_id, status="running")), encoding="utf-8")

    def emit(event_type, **fields):
        event = dict(event=event_type, created_at=now(), run_id=run_id, **fields)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    emit("run_started", task=str(task), cwd=str(root), output=str(output))
    logger = agent = patches = None
    try:
        config = json.loads(Path(args.config).expanduser().read_text(encoding="utf-8"))
        options = settings(args, config)
        result.update(options)
        layers, budgets = options["layers"], options["budgets"]
        issue = task.read_text(encoding="utf-8")
        if not issue.strip():
            raise ValueError("Issue file is empty")
        if Path(_run_git(root, ["rev-parse", "--show-toplevel"]).strip()).resolve() != root:
            raise ValueError("--cwd must be the target Git root")
        if _run_git(root, ["status", "--porcelain", "--untracked-files=no"]):
            raise ValueError("Tracked files must be clean before running")
        result["base_commit"] = _run_git(root, ["rev-parse", "HEAD"]).strip()
        workspace = WorkspaceContext.build(root)
        logger = RunLogger(model=options["model"], task_id=task_id, config=options["config"],
                           compute_source=options["compute_source"], run_id=run_id,
                           output_dir=output.parent / "logs")
        result["ledger_path"] = str(logger.path)
        if model_client is None:
            model_client = make_client(args, config, options, logger.path.with_suffix(".api.jsonl"))
        client = TracedClient(model_client, logger, emit=emit, max_calls=budgets.get("max_calls"),
                              max_tokens=budgets["max_tokens_per_task"])
        agent = BatchAgent(client, workspace, SessionStore(output.parent / "sessions"),
                           command=options["test_command"], test_timeout=budgets["test_timeout"],
                           approval_policy=args.approval, planning=layers["planning"],
                           execution_guidance=True, max_steps=budgets["max_steps"],
                           max_new_tokens=args.max_new_tokens)
        result["session_path"] = str(agent.session_path)
        patches = PatchManager(root, run_id, output.parent / "backups").install(agent)
        result["manifest_path"] = str(patches.directory / "manifest.json")
        runner = RecoveryRunner(agent, patches, enabled=layers["recovery"],
                                max_retries=budgets["recovery_rounds"], command=options["test_command"],
                                timeout=budgets["test_timeout"], recovery_state=True)
        with _time_limit(budgets["task_timeout_seconds"]):
            contexts = navigation(root, issue, layers, budgets, emit)
            agent.prefix = "\n\n".join([agent.prefix, *contexts])
            emit("agent_started", session_path=result["session_path"], **options)
            recovery = runner.run(issue)
        result.update(recovery=recovery, final_response=recovery["detail"])
        status = recovery["status"]
        if status in ("passed", "unverified"):
            patch = collect_patch(root, patches)
            output.write_bytes(patch.encode("utf-8"))
            status = "completed" if patch.strip() else "empty_patch"
        elif status == "no_edit":
            status = "empty_patch"
        else:
            result["error"] = recovery["detail"]
            if status == "error" and logger.summary()["failed_calls"]:
                status = "model_error"
        result["status"] = status
    except Exception as exc:
        result.update(status="timeout" if isinstance(exc, TimeoutError) else "error",
                      error=f"{type(exc).__name__}: {exc}")
        if patches and patches.status == "active" and patches.entries:
            try:
                patches.rollback()
            except Exception as rollback_error:
                result.update(status="rollback_failed", rollback_error=str(rollback_error))
    if result["error"]:
        emit("run_error", status=result["status"], error=result["error"])
    if patches:
        result.update(rollback_status=patches.status, patch_failures=patches.failures)
    if agent:
        for sequence, item in enumerate(agent.session["history"]):
            emit("session_event", sequence=sequence, item=item)
    if logger:
        metrics = logger.finish(status="completed" if result["status"] == "completed" else "failed",
                                iterations=(result["recovery"] or {}).get("iterations"))
        metrics.update(calls=logger.events, failed_api_calls=metrics["failed_calls"])
        result["metrics"] = metrics
    result.update(wall_seconds=time.perf_counter()-started, finished_at=now())
    emit("run_finished", status=result["status"], wall_seconds=result["wall_seconds"], error=result["error"])
    tmp = meta.with_suffix(f".{run_id}.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(meta)
    return result


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    try:
        result = run_task(args)
    except Exception as exc:
        print(f"Could not initialize run outputs: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(dict(run_id=result["run_id"], status=result["status"], patch=result["patch_path"],
                          log=result["log_path"], metrics=str(Path(result["patch_path"]).with_suffix(".json")),
                          error=result["error"]), ensure_ascii=False))
    return 0 if result["status"] in ("completed", "empty_patch") else 1


if __name__ == "__main__":
    raise SystemExit(main())
