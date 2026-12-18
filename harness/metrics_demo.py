"""成员二第一周离线验收：真实基座循环 + 模拟 Ollama HTTP 响应，无网络调用。"""
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from harness.base_agent import MiniAgent, OllamaModelClient, SessionStore, WorkspaceContext
from harness.metrics import MeteredModelClient, RunLogger


def main():
    logger = RunLogger(model="demo-ollama", task_id="synthetic-metrics-demo", config="development")
    responses = [
        {"response": '<tool>{"name":"read_file","args":{"path":"example.py"}}</tool>',
         "prompt_eval_count": 100, "eval_count": 20},
        {"response": "<final>example.py contains an add function.</final>",
         "prompt_eval_count": 180, "eval_count": 15},
    ]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "example.py").write_text("def add(a, b):\n    return a + b\n")
        workspace = WorkspaceContext(str(root), str(root), "-", "-", "clean", [], {})
        raw = OllamaModelClient("demo-ollama", "http://localhost:11434", 0.2, 0.9, 1)
        client = MeteredModelClient(raw, logger)
        agent = MiniAgent(client, workspace, SessionStore(root / "sessions"), approval_policy="never")
        with patch("urllib.request.urlopen", side_effect=[io.BytesIO(json.dumps(r).encode()) for r in responses]):
            agent.ask("Read example.py and explain what it does.")
    summary = logger.finish()
    assert summary["prompt_tokens"] == 280
    assert summary["completion_tokens"] == 35
    assert summary["api_calls"] == 2
    print("离线模拟验收通过（非真实模型成绩）")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"日志：{logger.path.resolve()}")


if __name__ == "__main__":
    main()
