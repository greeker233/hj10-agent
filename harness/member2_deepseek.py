"""Official DeepSeek development adapter; no SDK, secrets never enter traces."""
import json
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timezone
from .metrics import BudgetExceeded, normalize_usage


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RecordedDeepSeekClient:
    model = 'deepseek-v4-pro'
    endpoint = 'https://api.deepseek.com/chat/completions'

    def __init__(self, trace_path, max_cny=1.0, key_path=None, thinking=False):
        if not 0 < max_cny <= 1:
            raise ValueError('This development run permits at most CNY 1')
        self._key = (Path(key_path) if key_path else Path.home()/'.config/hj10/deepseek_api_key').read_text().strip()
        if not self._key:
            raise ValueError('Empty API key')
        self.thinking = thinking
        self.trace_path = Path(trace_path)
        self.max_cny = max_cny
        self.reserved_cny = 0.0
        self.last_usage = None
        self.disabled = False
        self.opener = urllib.request.build_opener(NoRedirect())

    def complete(self, prompt, max_new_tokens):
        self.last_usage = None
        # UTF-8 byte count plus generous chat framing allowance: conservative
        # reservation, NOT the provider's exact tokenizer or an account-wide cap.
        messages = getattr(prompt, 'messages', [dict(role='user', content=str(prompt))])
        upper_input = len(json.dumps(messages, ensure_ascii=False).encode('utf-8')) + 1024
        reserve = (upper_input * 9 + max_new_tokens * 27) / 1_000_000
        if self.disabled or self.reserved_cny + reserve > self.max_cny:
            raise BudgetExceeded('development_cny_reservation_limit')
        self.reserved_cny += reserve
        payload = dict(model=self.model, messages=messages,
                       stream=False, thinking={'type': 'enabled' if self.thinking else 'disabled'},
                       temperature=0.2, top_p=0.9, max_tokens=max_new_tokens)
        if self.thinking:
            payload.pop('temperature')
            payload.pop('top_p')
            payload['reasoning_effort'] = 'high'
        row = dict(created_at=datetime.now(timezone.utc).isoformat(), model=self.model,
                   prompt=str(prompt), messages=messages, max_new_tokens=max_new_tokens,
                   reserved_request_cny=reserve, thinking=payload['thinking']['type'])
        request = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(),
                    headers={'Authorization': 'Bearer '+self._key, 'Content-Type':'application/json'})
        try:
            with self.opener.open(request, timeout=60) as response:
                data = json.load(response)
            row.update(response_id=data.get('id'), response_model=data.get('model'),
                       usage=data.get('usage'))
            self.last_usage = data.get('usage')
            counts = normalize_usage(self.last_usage)
            if any(v is None for v in counts.values()):
                raise ValueError('Missing response token usage')
            cost_upper = (counts['prompt_tokens']*9 + counts['completion_tokens']*27)/1_000_000
            row['cost_upper_cny'] = cost_upper  # peak, all input cache misses
            self.reserved_cny += cost_upper - reserve
            if counts['prompt_tokens'] > upper_input or counts['completion_tokens'] > max_new_tokens:
                raise ValueError('Provider usage exceeded reservation assumptions')
            choice = data['choices'][0]
            row['reasoning_content_chars'] = len(choice['message'].get('reasoning_content') or '')
            output = choice['message']['content']
            row.update(output=output, finish_reason=choice.get('finish_reason'))
            if not isinstance(output, str) or not output.strip():
                raise ValueError('Empty completion')
            return output
        except Exception as exc:
            self.disabled = True  # no automatic retries after uncertain billing
            # Do not log HTTP body, headers, key or arbitrary exception text.
            error = 'DeepSeek request failed: ' + type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                error += ' HTTP ' + str(exc.code)
            row['error'] = error
            raise RuntimeError(error) from None
        finally:
            row['reserved_total_cny'] = self.reserved_cny
            with self.trace_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False)+'\n')
