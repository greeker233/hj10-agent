"""
计量系统（负责人：成员二，第 1 周优先完成）
================================

任务定位
--------
整个项目的"账本"：记录每次运行的 token 输入/输出、API 调用次数、墙钟时间、
美元成本，并按脚手架层归因（地图占多少 token、规划占多少、恢复占多少……）。
Q3（成本效益）全部依赖本模块，所以它要在其他任何模块之前可用。

对应手册章节：§2.6

需要完成的任务
--------------
1. class RunLogger：每次模型调用记一条 {step, layer, prompt_tokens,
   completion_tokens, api_calls, wall_seconds}；
   - layer 字段由调用方传入（"map" / "retrieval" / "planning" / "edit" / "recovery" 等）；
   - 末尾落盘为 results/logs/<run_id>.json。
2. token 数据来源：
   - Ollama：响应 JSON 自带 prompt_eval_count / eval_count 字段，
     修改 base_agent.py 第 187 行 OllamaModelClient.complete() 把这两个值取出来
     （这是允许修改基座的少数位置之一，改动请加注释标注）；
   - API 模型：响应的 usage 字段，同理。
3. 成本换算：单价写在 configs/prices.json（新建），按模型名查价，
   API 花费与本地算力时间分开统计（手册 §3.7 要求）。
4. 汇总接口：summary(run_id) -> dict，产出总表（results/summary.csv）需要的全部列。

参考资料
--------
- Ollama /api/generate 响应格式：https://github.com/ollama/ollama/blob/main/docs/api.md
- 定价参考：各模型官网价格页（API 模型）；本地模型记 token 和时间即可，成本记 0。

完成标准
--------
- 任意跑一次任务，summary() 能回答：总 token、每层各占多少、总时长、总成本；
- 模型调用失败/超时时记录不丢（记为 failed step 继续）。
"""

import json
import math
import re
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def normalize_usage(response):
    """接受 Ollama 响应或 OpenAI 兼容 usage；缺失用量保持 None。"""
    response = response or {}
    usage = response.get("usage") or response
    def count(key, fallback):
        value = usage.get(key, usage.get(fallback))
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid token count: {key}")
        return value
    return {
        "prompt_tokens": count("prompt_tokens", "prompt_eval_count"),
        "completion_tokens": count("completion_tokens", "eval_count"),
    }


class RunLogger:
    """一题一实例；每次调用后原子落盘，不负责判分或自动追加正式实验表。"""

    def __init__(self, *, model, task_id, config="full", compute_source="local",
                 run_id=None, output_dir="results/logs", prices_path=None):
        self.run_id = run_id or uuid.uuid4().hex
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.run_id):
            raise ValueError("run_id must contain only letters, digits, '-' or '_'")
        if compute_source not in ("local", "api"):
            raise ValueError("compute_source must be local or api")
        self.meta = dict(run_id=self.run_id, model=model, task_id=task_id,
                         config=config, compute_source=compute_source)
        self.path = Path(output_dir) / f"{self.run_id}.json"
        if self.path.exists():
            raise FileExistsError(self.path)
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._started = time.perf_counter()
        self._elapsed = None
        self.events = []
        self.status = "running"
        self.budget = None
        self.stop_reason = None
        self.outcome = dict(resolved=None, regressions=None, iterations=None)
        prices_path = Path(prices_path) if prices_path else Path(__file__).resolve().parents[1] / "configs/prices.json"
        self.prices = json.loads(prices_path.read_text(encoding="utf-8"))["models"]
        for price in self.prices.values():
            for key in ("input_usd_per_million", "output_usd_per_million"):
                value = price[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid price: {key}")
        self._save()

    def record_call(self, *, layer, usage=None, wall_seconds, error=None):
        if self.status != "running":
            raise RuntimeError("run already finished")
        if not isinstance(layer, str) or not layer.strip():
            raise ValueError("layer must be a non-empty string")
        if not math.isfinite(wall_seconds) or wall_seconds < 0:
            raise ValueError("invalid wall_seconds")
        tokens = normalize_usage(usage)
        known = all(value is not None for value in tokens.values())
        price = self.prices.get(self.meta["model"])
        if self.meta["compute_source"] == "local":
            cost = 0.0  # 只表示 API 费用为零，不表示电力/硬件免费。
        elif known and price is not None:
            cost = (tokens["prompt_tokens"] * price["input_usd_per_million"]
                    + tokens["completion_tokens"] * price["output_usd_per_million"]) / 1_000_000
        else:
            cost = None
        self.events.append(dict(step=len(self.events) + 1, layer=layer, **tokens,
                                api_calls=1, wall_seconds=wall_seconds,
                                cost_usd=cost, status="failed" if error else "success", error=error))
        self._save()

    @staticmethod
    def _totals(events):
        result = {key: sum(e[key] or 0 for e in events) for key in
                  ("prompt_tokens", "completion_tokens", "api_calls", "wall_seconds", "cost_usd")}
        result["usage_complete"] = all(e["prompt_tokens"] is not None and e["completion_tokens"] is not None for e in events)
        result["cost_complete"] = all(e["cost_usd"] is not None for e in events)
        result["known_cost_usd"] = result["cost_usd"]
        if not result["cost_complete"]:
            result["cost_usd"] = None
        result["total_tokens"] = result["prompt_tokens"] + result["completion_tokens"]
        result["failed_calls"] = sum(e["status"] == "failed" for e in events)
        return result

    def summary(self, run_id=None):
        if run_id is not None and run_id != self.run_id:
            raise ValueError("run_id does not match this logger")
        result = dict(self.meta, **self.outcome, **self._totals(self.events))
        result["model_wall_seconds"] = result.pop("wall_seconds")
        result["wall_seconds"] = self._elapsed if self._elapsed is not None else time.perf_counter() - self._started
        result["local_model_seconds"] = result["model_wall_seconds"] if self.meta["compute_source"] == "local" else 0.0
        result["status"] = self.status
        result["budget"] = self.budget
        result["stop_reason"] = self.stop_reason
        result["by_layer"] = {layer: self._totals([e for e in self.events if e["layer"] == layer])
                              for layer in sorted({e["layer"] for e in self.events})}
        return result

    def finish(self, *, status="completed", resolved=None, regressions=None, iterations=None):
        if self.status != "running":
            raise RuntimeError("run already finished")
        if status not in ("completed", "failed"):
            raise ValueError("invalid final status")
        self.status = status
        self.outcome = dict(resolved=resolved, regressions=regressions, iterations=iterations)
        self._elapsed = time.perf_counter() - self._started
        self._save()
        return self.summary()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(dict(schema_version=1, started_at=self.started_at,
                                             price_snapshot=self.prices.get(self.meta["model"]),
                                             summary=self.summary(), calls=self.events),
                                        ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(self.path)


class BudgetExceeded(RuntimeError):
    """任务级预算停止；不能当作可重试模型错误。"""


class MeteredModelClient:
    """包装 complete() 接口；未来 API 客户端需每次重置并填写 last_usage。"""

    def __init__(self, client, logger, layer="agent", *, max_tokens=None, max_calls=None):
        for value in (max_tokens, max_calls):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError("budget limits must be positive integers")
        policy = dict(max_tokens=max_tokens, max_calls=max_calls, token_policy="reported_usage_stop_threshold")
        if logger.budget is not None and logger.budget != policy:
            raise ValueError("cannot change budget policy within a run")
        logger.budget = policy
        logger._save()
        self.client = client
        self.logger = logger
        self.layer = layer

    def _stop(self, reason):
        self.logger.stop_reason = reason
        self.logger._save()
        raise BudgetExceeded(reason)

    @contextmanager
    def in_layer(self, layer):
        previous = self.layer
        self.layer = layer
        try:
            yield self
        finally:
            self.layer = previous

    def _request(self, prompt, max_new_tokens):
        return self.client.complete(prompt, max_new_tokens)

    def complete(self, prompt, max_new_tokens):
        if self.logger.status != "running":
            raise RuntimeError("run already finished")
        if self.logger.stop_reason:
            raise BudgetExceeded(self.logger.stop_reason)
        summary = self.logger.summary()
        limit = self.logger.budget["max_tokens"]
        call_limit = self.logger.budget["max_calls"]
        if call_limit is not None and summary["api_calls"] >= call_limit:
            self._stop("model_call_budget_exhausted")
        if limit is not None:
            if not summary["usage_complete"]:
                self._stop("token_usage_unknown")
            remaining = limit - summary["total_tokens"]
            if remaining <= 0:
                self._stop("token_budget_exhausted")
            max_new_tokens = min(max_new_tokens, remaining)
        started = time.perf_counter()
        try:
            output = self._request(prompt, max_new_tokens)
        except Exception as exc:
            # 网络失败可能已产生服务端费用，不能将未知用量写成实际零用量。
            self.logger.record_call(layer=self.layer, wall_seconds=time.perf_counter() - started,
                                    error=f"{type(exc).__name__}: {exc}")
            raise
        try:
            usage = normalize_usage(getattr(self.client, "last_usage", None))
        except (TypeError, ValueError, AttributeError) as exc:
            # 请求已发生：畸形用量也必须留下调用与耗时，不能漏记成零次调用。
            self.logger.record_call(layer=self.layer, wall_seconds=time.perf_counter() - started,
                                    error=f"invalid_usage: {type(exc).__name__}: {exc}")
            raise
        self.logger.record_call(layer=self.layer, usage=usage,
                                wall_seconds=time.perf_counter() - started)
        if limit is not None:
            summary = self.logger.summary()
            if not summary["usage_complete"]:
                self._stop("token_usage_unknown")
            if summary["total_tokens"] > limit:
                # 实际 prompt token 由服务端响应提供；超限响应不交给工具解析。
                self._stop("token_budget_exceeded_after_response")
        return output
