"""RFC 3161 signatures against a pinned independent TSA root."""
import hashlib
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import requests

CA = Path(__file__).parent / "trust/freetsa-ca.pem"
CA_SHA256 = "a6379e7cecc05faa3cbf076013d745e327bbbaa38c0b9af22469d4701d18aabc"


def _openssl(*args):
    result = subprocess.run(["openssl", *map(str, args)], capture_output=True, check=False, timeout=20, env={**os.environ, "LC_ALL": "C"})
    if result.returncode:
        raise ValueError("时间戳签名验证失败: " + result.stderr.decode(errors="replace")[-500:])
    return result.stdout


def verify_timestamp(path: Path, response_path: Path | None = None):
    response_path = response_path or path.with_suffix(path.suffix + ".tsr")
    if not response_path.exists():
        return None
    fingerprint = _openssl("x509", "-in", CA, "-noout", "-fingerprint", "-sha256").decode().split("=")[-1].replace(":", "").strip().lower()
    if fingerprint != CA_SHA256:
        raise ValueError("TSA信任根指纹不匹配")
    _openssl("ts", "-verify", "-data", path, "-in", response_path, "-CAfile", CA)
    details = _openssl("ts", "-reply", "-in", response_path, "-text").decode()
    raw = re.search(r"Time stamp: (.+)", details)
    if not raw:
        raise ValueError("TSA响应缺少签名时间")
    stamp = raw[1].strip()
    fmt = "%b %d %H:%M:%S.%f %Y GMT" if "." in stamp else "%b %d %H:%M:%S %Y GMT"
    return {"authority": "FreeTSA", "root_sha256": fingerprint,
            "signed_at": datetime.strptime(stamp, fmt).replace(tzinfo=timezone.utc).isoformat(),
            "response_sha256": hashlib.sha256(response_path.read_bytes()).hexdigest()}


def publication_evidence(path: Path, published_at: str, operational_cutoff: str | None):
    """Read existing attestations, including an explicitly retained later token.

    A token rounded to an earlier whole second cannot establish publication
    order. This function never creates a token or rewrites an original file.
    """
    def aware(value):
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            raise ValueError('发布和截止时间必须包含时区')
        return parsed.astimezone(timezone.utc)
    published = aware(published_at)
    cutoff = aware(operational_cutoff) if operational_cutoff else None
    first = verify_timestamp(path)
    candidates = [(first, path.with_suffix(path.suffix + '.tsr'))]
    supplemental = path.with_suffix(path.suffix + '.publication-order.tsr')
    if supplemental.exists():
        candidates.append((verify_timestamp(path, supplemental), supplemental))
    chosen, response = next(((token, file) for token, file in candidates
        if token and cutoff and published <= aware(token['signed_at']) < cutoff), candidates[0])
    after = bool(chosen and published <= aware(chosen['signed_at']))
    before = bool(chosen and cutoff and aware(chosen['signed_at']) < cutoff)
    return {'timestamp': chosen, 'timestamp_response': response.name if chosen else None,
            'timestamp_after_publication': after, 'timestamp_before_operational_cutoff': before,
            'publication_order_verified': after and before}


def stamp_file(path: Path):
    target = path.with_suffix(path.suffix + ".tsr")
    if target.exists():
        return verify_timestamp(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        query, reply = Path(temporary) / "request.tsq", Path(temporary) / "response.tsr"
        _openssl("ts", "-query", "-data", path, "-sha256", "-cert", "-out", query)
        response = requests.post("https://freetsa.org/tsr", data=query.read_bytes(),
                                 headers={"Content-Type": "application/timestamp-query"}, timeout=20)
        response.raise_for_status()
        reply.write_bytes(response.content)
        verified = verify_timestamp(path, reply)
        os.link(reply, target)
        return verified
