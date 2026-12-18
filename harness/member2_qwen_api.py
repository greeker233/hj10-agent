"""Member-2 dev adapter for a user-configured Model Studio Qwen endpoint.

No automatic retries, no guessed prices, and no credentials in trace files.
The outer MeteredModelClient enforces token/call stop thresholds.
"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .member2_deepseek import NoRedirect
from .metrics import normalize_usage


class RecordedQwenClient:
    def __init__(self, trace_path, model, *, base_url=None, api_key=None, seed=None):
        private_path = Path.home() / '.config/hj10/qwen_api.json'
        private = {}
        if (not base_url and not os.environ.get('HJ10_QWEN_BASE_URL')) or (not api_key and not os.environ.get('HJ10_QWEN_API_KEY')):
            if private_path.is_file():
                private = json.loads(private_path.read_text())
        base_url = (base_url or os.environ.get('HJ10_QWEN_BASE_URL') or private.get('base_url', '')).rstrip('/')
        parsed = urllib.parse.urlsplit(base_url)
        if (parsed.scheme != 'https' or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment):
            raise ValueError('Set HJ10_QWEN_BASE_URL to your HTTPS OpenAI-compatible base URL')
        self._key = api_key or os.environ.get('HJ10_QWEN_API_KEY') or private.get('api_key', '')
        if not self._key.strip():
            raise ValueError('Set HJ10_QWEN_API_KEY privately before using the medium API profile')
        self.model, self.seed = model, seed
        self.endpoint = base_url + '/chat/completions'
        self.trace_path = Path(trace_path)
        self.last_usage = None
        self.disabled = False
        self.opener = urllib.request.build_opener(NoRedirect())

    def complete(self, prompt, max_new_tokens):
        self.last_usage = None
        if self.disabled:
            raise RuntimeError('Qwen client stopped after an uncertain request; no automatic retry')
        messages = getattr(prompt, 'messages', [dict(role='user', content=str(prompt))])
        payload = dict(model=self.model, messages=messages, stream=False,
                       temperature=0.2, top_p=0.9, max_tokens=max_new_tokens)
        if self.seed is not None:
            payload['seed'] = self.seed
        # Coder-30B is non-thinking; Qwen3 dense variants require explicit control.
        if self.model in ('qwen3-8b', 'qwen3-14b', 'qwen3.6-35b-a3b', 'qwen3.8-27b', 'qwen3.5-35b-a3b', 'qwen3.5-122b-a10b', 'qwen3.5-397b-a17b'):
            payload['enable_thinking'] = False
        row = dict(created_at=datetime.now(timezone.utc).isoformat(), model=self.model,
                   endpoint=self.endpoint, messages=messages, prompt=str(prompt),
                   max_new_tokens=max_new_tokens, seed=self.seed)
        request = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(),
                    headers={'Authorization': 'Bearer ' + self._key, 'Content-Type': 'application/json'})
        try:
            with self.opener.open(request, timeout=60) as response:
                data = json.load(response)
            usage = data.get('usage')
            row.update(usage=usage, response_model=data.get('model'), response_id=data.get('id'))
            counts = normalize_usage(usage)
            if any(v is None for v in counts.values()):
                raise ValueError('Missing token usage')
            self.last_usage = usage
            choice = data['choices'][0]
            output = choice['message']['content']
            if not isinstance(output, str) or not output.strip():
                raise ValueError('Empty completion')
            row.update(output=output, finish_reason=choice.get('finish_reason'))
            return output
        except Exception as exc:
            self.disabled = True
            error = 'Qwen request failed: ' + type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                error += ' HTTP ' + str(exc.code)
            row['error'] = error
            if isinstance(exc, TimeoutError):
                raise TimeoutError(error) from None
            raise RuntimeError(error) from None
        finally:
            with self.trace_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
