"""Development-only Ollama chat adapter for the same role-structured workflow."""
import json
import urllib.request
from .base_agent import now
from .member2_recovery_smoke import RecordedOllamaClient

class RecordedOllamaChatClient(RecordedOllamaClient):
    def __init__(self, *args, seed=None, num_ctx=None, **kwargs):
        super().__init__(*args, **kwargs)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError('seed must be an integer')
        if num_ctx is not None and (isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx < 1024):
            raise ValueError('num_ctx must be an integer >= 1024')
        self.seed, self.num_ctx = seed, num_ctx

    def complete(self, prompt, max_new_tokens):
        self.last_usage = None
        messages = getattr(prompt, 'messages', [dict(role='user', content=str(prompt))])
        payload = dict(model=self.model, messages=messages, stream=False, think=False,
                       options=dict(num_predict=max_new_tokens, temperature=self.temperature,
                                    top_p=self.top_p))
        if self.seed is not None:
            payload['options']['seed'] = self.seed
        if self.num_ctx is not None:
            payload['options']['num_ctx'] = self.num_ctx
        row = dict(created_at=now(), model=self.model, prompt=str(prompt), messages=messages,
                   max_new_tokens=max_new_tokens, endpoint='/api/chat', thinking=False)
        row['options'] = dict(payload['options'])
        try:
            request = urllib.request.Request(self.host+'/api/chat', data=json.dumps(payload).encode(),
                                             headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=self.timeout) as response:
                data=json.load(response)
            if data.get('error'):
                raise RuntimeError('Ollama returned an error')
            self.last_usage = dict(prompt_tokens=data.get('prompt_eval_count'),
                                   completion_tokens=data.get('eval_count'))
            output=data['message']['content']
            row.update(output=output,usage=self.last_usage,response_model=data.get('model'),
                       finish_reason=data.get('done_reason'))
            return output
        except Exception as exc:
            row['error']=f'{type(exc).__name__}: {exc}'
            raise
        finally:
            with self.trace_path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
