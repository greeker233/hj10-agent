"""Interactively save member-2 Qwen API credentials outside the repository."""
import getpass
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


def main():
    base = input('粘贴该地域的 Base URL：').strip().rstrip('/')
    parsed = urlsplit(base)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise SystemExit('请输入有效的 HTTPS Base URL，不要包含密钥。')
    if base.endswith('/chat/completions'):
        raise SystemExit('Base URL 不应包含末尾的 /chat/completions。')
    key = getpass.getpass('粘贴 API Key（输入不显示）：').strip()
    if not key:
        raise SystemExit('密钥为空，未保存。')
    os.umask(0o077)
    path = Path.home() / '.config/hj10/qwen_api.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(dict(base_url=base, api_key=key), stream, indent=2)
    print('配置已保存；未显示密钥，也未调用收费 API。')


if __name__ == '__main__':
    main()
