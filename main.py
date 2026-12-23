import os
import re
import ast
import json
import time
import uuid
import base64
import asyncio
from typing import List, Optional, Dict, Any, Tuple
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Request, HTTPException, Header, Depends
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware

DATA_FILE = "config_data.json"
APP_VERSION = "2026.12.23"
APP_CHANGELOG: List[str] = [
    "新增 Gemini Helium（gemini-helium）免费层级支持：自动归入【⚡ 免费/Flash池】并纳入「🛡️ 防误扣赠金保护」，避免使用 helium 时误扣【💎 赠金/Pro池】赠金",
    "将 gemini-helium 加入保底模型列表与免费轻量接力链，同时在 Vertex AI 计费表中补齐 gemini-helium 单价（Global $1.50/$7.50，缓存读 $0.075，非 Global +10%）",
    "碳/氖/氢/氦/氩等元素系模型均按关键词匹配，兼容带 4（gemini-4-*）与不带 4（gemini-helium 等）命名",
]
UPDATE_CHECK_REPO = os.getenv("UPDATE_CHECK_REPO", "xueyingsihua/aistudioapi").strip()
UPDATE_CHECK_BRANCH = os.getenv("UPDATE_CHECK_BRANCH", "main").strip()
_update_check_cache: Dict[str, Any] = {"ts": 0.0, "data": None}

GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com"
VERTEX_BASE_URL = "https://aiplatform.googleapis.com/v1/publishers/google"

RETRYABLE_PROXY_STATUSES = {401, 402, 403, 404, 408, 429, 500, 502, 503, 504}

VERTEX_REGIONS: List[Tuple[str, str]] = [
    ("global", "https://aiplatform.googleapis.com/v1beta1"),
    ("global", "https://aiplatform.googleapis.com/v1"),
    ("us-central1", "https://us-central1-aiplatform.googleapis.com/v1beta1"),
    ("us-east5", "https://us-east5-aiplatform.googleapis.com/v1beta1"),
    ("europe-west4", "https://europe-west4-aiplatform.googleapis.com/v1beta1"),
    ("us-west1", "https://us-west1-aiplatform.googleapis.com/v1beta1"),
    ("us-east4", "https://us-east4-aiplatform.googleapis.com/v1beta1"),
    ("us-south1", "https://us-south1-aiplatform.googleapis.com/v1beta1"),
    ("europe-west1", "https://europe-west1-aiplatform.googleapis.com/v1beta1"),
    ("asia-northeast1", "https://asia-northeast1-aiplatform.googleapis.com/v1beta1"),
    ("asia-southeast1", "https://asia-southeast1-aiplatform.googleapis.com/v1beta1"),
]

FLASH_FALLBACK_CHAIN: List[str] = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-flash-latest",
]

NONSTREAM_MULTI_TIMEOUT = httpx.Timeout(connect=8.0, read=90.0, write=20.0, pool=8.0)
NONSTREAM_SINGLE_TIMEOUT = httpx.Timeout(connect=10.0, read=180.0, write=20.0, pool=10.0)
STREAM_MULTI_TIMEOUT = httpx.Timeout(connect=8.0, read=90.0, write=20.0, pool=8.0)
STREAM_SINGLE_TIMEOUT = httpx.Timeout(connect=10.0, read=180.0, write=20.0, pool=10.0)
SHARED_HTTP_LIMITS = httpx.Limits(max_connections=100, max_keepalive_connections=30, keepalive_expiry=60.0)

_gcli_token_cache: Dict[str, Tuple[str, float, str]] = {}
_shared_http_client: Optional[httpx.AsyncClient] = None


def extract_region_key(url: str) -> Optional[str]:
    if "aiplatform.googleapis.com" not in (url or ""):
        return None
    m = re.search(r"/locations/([^/]+)/", url)
    if not m:
        return None
    ver = "v1beta1" if "/v1beta1/" in url else "v1"
    return f"{m.group(1)}:{ver}"


def build_model_cascade(model_name: str, enabled: bool) -> List[str]:
    clean = (model_name or "").strip()
    if not enabled or not clean:
        return [clean] if clean else []
    low = clean.lower()
    if any(blk in low for blk in ("pro", "ultra", "embedding", "image", "tts", "aqa", "gemma")):
        return [clean]
    if "flash" not in low and "lite" not in low and "hydrogen" not in low and "helium" not in low:
        return [clean]
    out = [clean]
    seen = {low}
    for item in FLASH_FALLBACK_CHAIN:
        if item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out


def should_prefer_error(
    prev_text: Optional[str],
    prev_status: Optional[int],
    new_status: int,
    new_text: str,
) -> bool:
    if prev_text is None:
        return True
    if new_status not in RETRYABLE_PROXY_STATUSES:
        return True
    if "ACCESS_TOKEN_SCOPE_INSUFFICIENT" in new_text:
        return False
    if "ACCESS_TOKEN_SCOPE_INSUFFICIENT" in prev_text:
        return True
    if new_status in (429, 502, 503, 504) or prev_status == 404:
        return True
    return False


class RegionHealthTracker:
    def __init__(self):
        self.cooldown_until: Dict[Tuple[str, str], float] = {}
        self.not_found_until: Dict[Tuple[str, str], float] = {}
        self.cooldown_reason: Dict[Tuple[str, str], str] = {}
        self.last_success: Dict[str, str] = {}
        self.rr_cursor: Dict[str, int] = {}

    @staticmethod
    def make_region_key(loc: str, base_u: str) -> str:
        ver = "v1beta1" if base_u.rstrip("/").endswith("/v1beta1") else "v1"
        return f"{loc}:{ver}"

    def mark_success(self, model_name: str, region_key: Optional[str]):
        if not region_key:
            return
        m_key = (model_name or "").strip().lower()
        self.cooldown_until.pop((m_key, region_key), None)
        self.not_found_until.pop((m_key, region_key), None)
        self.cooldown_reason.pop((m_key, region_key), None)
        if region_key.startswith("global:"):
            for alt_g in ("global:v1beta1", "global:v1"):
                self.cooldown_until.pop((m_key, alt_g), None)
                self.cooldown_reason.pop((m_key, alt_g), None)
        self.last_success[m_key] = region_key

    def mark_failure(
        self,
        model_name: str,
        region_key: Optional[str],
        status_code: int = 0,
        is_timeout: bool = False,
    ):
        if not region_key:
            return
        m_key = (model_name or "").strip().lower()
        now = time.time()
        if status_code == 404:
            prev_nf = self.not_found_until.get((m_key, region_key), 0.0)
            self.not_found_until[(m_key, region_key)] = max(prev_nf, now + 1800.0)
            self.cooldown_until.pop((m_key, region_key), None)
            self.cooldown_reason.pop((m_key, region_key), None)
        else:
            if is_timeout or status_code in (408, 502, 503, 504):
                cd = 45.0
            elif status_code in (429, 500):
                cd = 25.0
            else:
                cd = 20.0
            prev_until = self.cooldown_until.get((m_key, region_key), 0.0)
            new_until = max(prev_until, now + cd)
            self.cooldown_until[(m_key, region_key)] = new_until
            self.cooldown_reason[(m_key, region_key)] = "timeout" if is_timeout else str(status_code)
            if region_key == "global:v1beta1" and status_code in (429, 503):
                nf_v1 = self.not_found_until.get((m_key, "global:v1"), 0.0)
                if nf_v1 <= now:
                    self.cooldown_until[(m_key, "global:v1")] = max(
                        self.cooldown_until.get((m_key, "global:v1"), 0.0),
                        new_until + 0.1,
                    )
                    self.cooldown_reason[(m_key, "global:v1")] = str(status_code)
        if self.last_success.get(m_key) == region_key:
            self.last_success.pop(m_key, None)

    def has_healthy_non_global(self, model_name: str, regions: List[Tuple[str, str]]) -> bool:
        m_key = (model_name or "").strip().lower()
        now = time.time()
        for loc, base_u in regions:
            if loc == "global":
                continue
            r_key = self.make_region_key(loc, base_u)
            if self.not_found_until.get((m_key, r_key), 0.0) > now:
                continue
            if self.cooldown_until.get((m_key, r_key), 0.0) > now:
                continue
            return True
        return False

    def order_regions(
        self,
        model_name: str,
        regions: List[Tuple[str, str]],
        advance_cursor: bool = True,
    ) -> List[Tuple[str, str]]:
        if not regions:
            return []
        m_key = (model_name or "").strip().lower()
        now = time.time()
        healthy: List[Tuple[str, str]] = []
        cooling_pairs: List[Tuple[float, int, Tuple[str, str]]] = []
        for orig_idx, pair in enumerate(regions):
            r_key = self.make_region_key(pair[0], pair[1])
            nf_until = self.not_found_until.get((m_key, r_key), 0.0)
            if nf_until > now:
                # 404 区域严格跳过，不拼在返回列表末尾
                continue
            elif (m_key, r_key) in self.not_found_until:
                self.not_found_until.pop((m_key, r_key), None)

            until = self.cooldown_until.get((m_key, r_key), 0.0)
            if until > now:
                cooling_pairs.append((until, orig_idx, pair))
            else:
                if (m_key, r_key) in self.cooldown_until:
                    self.cooldown_until.pop((m_key, r_key), None)
                    self.cooldown_reason.pop((m_key, r_key), None)
                healthy.append(pair)

        if healthy:
            if len(healthy) == 1:
                return healthy
            sticky = self.last_success.get(m_key, "")
            anchor: Optional[Tuple[str, str]] = None
            if sticky:
                for pair in healthy:
                    if self.make_region_key(pair[0], pair[1]) == sticky:
                        anchor = pair
                        break
            if anchor is None:
                for pair in healthy:
                    if self.make_region_key(pair[0], pair[1]) == "global:v1beta1":
                        anchor = pair
                        break
            if anchor is None:
                for pair in healthy:
                    if pair[0] == "global":
                        anchor = pair
                        break

            if anchor is not None:
                rest = [p for p in healthy if p is not anchor]
                if rest:
                    idx = self.rr_cursor.get(m_key, 0) % len(rest)
                    if advance_cursor:
                        self.rr_cursor[m_key] = (idx + 1) % len(rest)
                    rest = rest[idx:] + rest[:idx]
                return [anchor] + rest

            idx = self.rr_cursor.get(m_key, 0) % len(healthy)
            if advance_cursor:
                self.rr_cursor[m_key] = (idx + 1) % len(healthy)
            return healthy[idx:] + healthy[:idx]

        if cooling_pairs:
            cooling_pairs.sort(key=lambda x: (x[0], x[1]))
            return [p for _, _, p in cooling_pairs]

        # 所有区域均处于 404 冷却时，保留 1 个兜底探活区域以免空列表
        return [regions[0]]

    def get_active_cooldowns(self) -> List[Dict[str, Any]]:
        now = time.time()
        active: List[Dict[str, Any]] = []
        expired_cd: List[Tuple[str, str]] = []
        expired_nf: List[Tuple[str, str]] = []

        for (m_key, r_key), until in self.cooldown_until.items():
            remain = int(until - now)
            if remain > 0:
                reason = self.cooldown_reason.get((m_key, r_key), "429")
                active.append({"model": m_key or "*", "region": r_key, "remain_sec": remain, "reason": reason})
            else:
                expired_cd.append((m_key, r_key))

        for (m_key, r_key), until in self.not_found_until.items():
            remain = int(until - now)
            if remain > 0:
                active.append({"model": m_key or "*", "region": r_key, "remain_sec": remain, "reason": "404"})
            else:
                expired_nf.append((m_key, r_key))

        for k in expired_cd:
            self.cooldown_until.pop(k, None)
            self.cooldown_reason.pop(k, None)
        for k in expired_nf:
            self.not_found_until.pop(k, None)

        active.sort(key=lambda x: x["remain_sec"], reverse=True)
        return active

    def clear_cooldowns(self):
        self.cooldown_until.clear()
        self.not_found_until.clear()
        self.cooldown_reason.clear()
        self.last_success.clear()
        self.rr_cursor.clear()


region_health = RegionHealthTracker()


def get_http_client() -> httpx.AsyncClient:
    global _shared_http_client
    if _shared_http_client is None or _shared_http_client.is_closed:
        _shared_http_client = httpx.AsyncClient(
            timeout=NONSTREAM_SINGLE_TIMEOUT,
            limits=SHARED_HTTP_LIMITS,
        )
    return _shared_http_client


def _b64url_no_pad(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _decode_gcli_payload(raw_key: str) -> Optional[Dict[str, Any]]:
    if not raw_key or not raw_key.startswith("GCLI:"):
        return None
    b64_part = raw_key[5:].strip().replace("+", "-").replace("/", "_")
    if not b64_part:
        return None
    padding = "=" * ((4 - len(b64_part) % 4) % 4)
    try:
        obj = json.loads(base64.urlsafe_b64decode(b64_part + padding).decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def detect_gcli_cred_type(raw_key: str) -> str:
    cred = _decode_gcli_payload(raw_key)
    if not cred:
        return ""
    if cred.get("type") == "service_account" or (cred.get("private_key") and cred.get("client_email")):
        return "service_account"
    if cred.get("refresh_token"):
        return "authorized_user"
    return ""


def _extract_sa_project_id(cred: Dict[str, Any]) -> str:
    pid = str(
        cred.get("project_id")
        or cred.get("quota_project_id")
        or cred.get("projectId")
        or cred.get("project")
        or ""
    ).strip()
    if pid:
        return pid
    client_email = str(cred.get("client_email") or "").strip()
    m = re.search(r"@([^.]+)\.iam\.gserviceaccount\.com$", client_email, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _load_sa_private_key(raw_pem: str) -> Tuple[Any, str]:
    pem = str(raw_pem or "").replace("\\r\\n", "\n").replace("\\n", "\n").replace("\r\n", "\n").strip()
    if not pem:
        raise RuntimeError("服务账号凭证缺少 private_key")
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
    except ImportError as e:
        raise RuntimeError("缺少 cryptography 依赖，请先在 Render 重新部署以安装 requirements.txt") from e
    try:
        key_obj = serialization.load_pem_private_key(pem.encode("utf-8"), password=None)
    except Exception as e:
        raise RuntimeError(f"服务账号 private_key 格式无效: {e}") from e
    if not isinstance(key_obj, rsa.RSAPrivateKey):
        raise RuntimeError("服务账号 private_key 不是有效的 RSA 私钥")
    return key_obj, pem


def _sign_service_account_jwt(cred: Dict[str, Any]) -> Tuple[str, str]:
    client_email = str(cred.get("client_email") or "").strip()
    if not client_email:
        raise RuntimeError("服务账号凭证缺少 client_email")
    private_key, _ = _load_sa_private_key(str(cred.get("private_key") or ""))
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding as asym_padding

    token_uri = str(cred.get("token_uri") or "https://oauth2.googleapis.com/token").strip()
    now_ts = int(time.time())
    header: Dict[str, Any] = {"alg": "RS256", "typ": "JWT"}
    if cred.get("private_key_id"):
        header["kid"] = str(cred["private_key_id"]).strip()
    claims = {
        "iss": client_email,
        "scope": "https://www.googleapis.com/auth/cloud-platform",
        "aud": token_uri,
        "iat": now_ts,
        "exp": now_ts + 3600,
    }
    hdr_b64 = _b64url_no_pad(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    pay_b64 = _b64url_no_pad(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{hdr_b64}.{pay_b64}".encode("ascii")
    sig = private_key.sign(signing_input, asym_padding.PKCS1v15(), hashes.SHA256())
    return f"{hdr_b64}.{pay_b64}.{_b64url_no_pad(sig)}", token_uri


async def resolve_gcli_token(raw_key: str, client: httpx.AsyncClient) -> Tuple[str, str]:
    """解析 GCLI:base64 凭证（支持 OAuth refresh_token 与 GCP Service Account JSON）并返回 (access_token, project_id)"""
    now = time.time()
    cached = _gcli_token_cache.get(raw_key)
    if cached and cached[1] > now + 60:
        return cached[0], cached[2]

    cred = _decode_gcli_payload(raw_key)
    if not cred:
        raise RuntimeError("GCLI 凭证格式无效")

    project_id = _extract_sa_project_id(cred)
    is_sa = cred.get("type") == "service_account" or bool(cred.get("private_key") and cred.get("client_email"))

    if is_sa:
        jwt_assertion, token_uri = _sign_service_account_jwt(cred)
        resp = await client.post(
            token_uri,
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": jwt_assertion,
            },
            timeout=httpx.Timeout(connect=8.0, read=20.0, write=10.0, pool=8.0),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"服务账号 Token 换取失败({resp.status_code}): {resp.text[:120]}")
    else:
        token_uri = str(cred.get("token_uri") or "https://oauth2.googleapis.com/token").strip()
        client_id = cred.get("client_id")
        client_secret = cred.get("client_secret")
        refresh_token = cred.get("refresh_token")
        if not (client_id and client_secret and refresh_token):
            raise RuntimeError("OAuth 凭证缺少 client_id / client_secret / refresh_token")
        resp = await client.post(
            token_uri,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
            timeout=httpx.Timeout(connect=8.0, read=20.0, write=10.0, pool=8.0),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"OAuth刷新失败({resp.status_code}): {resp.text[:120]}")

    tok_data = resp.json()
    access_token = tok_data["access_token"]
    expires_in = int(tok_data.get("expires_in", 3500))
    _gcli_token_cache[raw_key] = (access_token, now + expires_in, project_id)
    return access_token, project_id


def _sanitize_note(note: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        (note or "").replace("#", " ").replace(",", " ").replace("\r", " ").replace("\n", " "),
    ).strip()


def encode_gcli_cred(cred_obj: Dict[str, Any]) -> str:
    raw_bytes = json.dumps(cred_obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return "GCLI:" + _b64url_no_pad(raw_bytes)


def parse_json_credentials(
    data: Any,
    source_name: str = "",
    default_tier: str = "pro",
    default_channel: str = "",
    note_prefix: str = "",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """统一识别 GCP Service Account / OAuth / 密钥数组 / 面板 config_data.json 备份"""
    entries: List[Dict[str, Any]] = []
    errors: List[str] = []
    src_label = (source_name or "JSON").strip()
    file_stem = _sanitize_note(re.sub(r"\.json$", "", src_label, flags=re.IGNORECASE))
    clean_prefix = _sanitize_note(note_prefix)

    def _walk(obj: Any):
        if isinstance(obj, str):
            val = obj.strip()
            if val:
                ch = default_channel if default_channel in ("vertex", "aistudio") else (
                    "vertex" if (val.startswith("GCLI:") or val.startswith("AQ.")) else "aistudio"
                )
                t = default_tier if default_tier in ("pro", "free") else ("free" if ch == "aistudio" else "pro")
                entries.append({
                    "key": val,
                    "tier": t,
                    "channel": ch,
                    "note": clean_prefix or file_stem,
                    "cred_type": detect_gcli_cred_type(val) if val.startswith("GCLI:") else "",
                    "needs_project_lookup": False,
                    "raw_cred": None,
                    "balance_usd": None,
                    "spent_usd": 0.0,
                })
            return

        if isinstance(obj, list):
            if not obj:
                errors.append(f"{src_label}: JSON 数组为空")
                return
            for item in obj:
                _walk(item)
            return

        if not isinstance(obj, dict):
            errors.append(f"{src_label}: 不支持的 JSON 数据类型（需为对象或数组）")
            return

        # 1. Service Account JSON
        if obj.get("type") == "service_account" or (obj.get("private_key") and obj.get("client_email")):
            client_email = str(obj.get("client_email") or "").strip()
            if not client_email:
                errors.append(f"{src_label}: 服务账号 JSON 缺少 client_email")
                return
            try:
                _, normalized_pem = _load_sa_private_key(str(obj.get("private_key") or ""))
            except RuntimeError as e:
                errors.append(f"{src_label}: {e}")
                return
            project_id = _extract_sa_project_id(obj)
            if not project_id:
                errors.append(f"{src_label}: 服务账号 JSON 缺少 project_id")
                return

            compact_sa: Dict[str, Any] = {
                "type": "service_account",
                "project_id": project_id,
                "client_email": client_email,
                "private_key": normalized_pem,
            }
            if obj.get("private_key_id"):
                compact_sa["private_key_id"] = str(obj["private_key_id"]).strip()
            tok_uri = str(obj.get("token_uri") or "").strip()
            if tok_uri and tok_uri != "https://oauth2.googleapis.com/token":
                compact_sa["token_uri"] = tok_uri

            ch = default_channel if default_channel in ("vertex", "aistudio") else "vertex"
            t = default_tier if default_tier in ("pro", "free") else ("free" if ch == "aistudio" else "pro")
            sa_short = client_email.split("@")[0]
            note = _sanitize_note(f"{clean_prefix} ({project_id})") if clean_prefix else _sanitize_note(f"SA:{project_id} ({sa_short})")
            entries.append({
                "key": encode_gcli_cred(compact_sa),
                "tier": t,
                "channel": ch,
                "note": note,
                "cred_type": "service_account",
                "needs_project_lookup": False,
                "raw_cred": None,
                "balance_usd": None,
                "spent_usd": 0.0,
            })
            return

        # 2. Authorized User / ADC OAuth JSON
        if obj.get("type") == "authorized_user" or "refresh_token" in obj:
            refresh_token = str(obj.get("refresh_token") or "").strip()
            client_id = str(obj.get("client_id") or "").strip()
            client_secret = str(obj.get("client_secret") or "").strip()
            if not (refresh_token and client_id and client_secret):
                errors.append(f"{src_label}: OAuth 凭证缺少 client_id / client_secret / refresh_token")
                return
            project_id = _extract_sa_project_id(obj)
            compact_oa: Dict[str, Any] = {
                "type": "authorized_user",
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
            }
            if project_id:
                compact_oa["project_id"] = project_id
            tok_uri = str(obj.get("token_uri") or "").strip()
            if tok_uri and tok_uri != "https://oauth2.googleapis.com/token":
                compact_oa["token_uri"] = tok_uri

            ch = default_channel if default_channel in ("vertex", "aistudio") else "vertex"
            t = default_tier if default_tier in ("pro", "free") else ("free" if ch == "aistudio" else "pro")
            if clean_prefix:
                note = _sanitize_note(f"{clean_prefix} ({project_id})") if project_id else clean_prefix
            else:
                note = _sanitize_note(f"OAuth:{project_id}") if project_id else (file_stem or "OAuth凭证")
            needs_lookup = not bool(project_id)
            entries.append({
                "key": encode_gcli_cred(compact_oa),
                "tier": t,
                "channel": ch,
                "note": note,
                "cred_type": "authorized_user",
                "needs_project_lookup": needs_lookup,
                "raw_cred": compact_oa if needs_lookup else None,
                "balance_usd": None,
                "spent_usd": 0.0,
            })
            return

        # 3. Proxy backup / container wrapper dict (e.g. config_data.json)
        for wrapper_key in ("keys", "credentials", "accounts", "service_accounts"):
            if isinstance(obj.get(wrapper_key), list):
                _walk(obj[wrapper_key])
                return

        # 4. Single key wrapper item from config_data.json or custom export
        if isinstance(obj.get("key"), str) or isinstance(obj.get("api_key"), str):
            raw_k = str(obj.get("key") or obj.get("api_key") or "").strip()
            if not raw_k:
                errors.append(f"{src_label}: 密钥字段为空")
                return
            item_ch = str(obj.get("channel") or "").strip()
            if item_ch not in ("vertex", "aistudio"):
                item_ch = default_channel if default_channel in ("vertex", "aistudio") else (
                    "vertex" if (raw_k.startswith("GCLI:") or raw_k.startswith("AQ.")) else "aistudio"
                )
            item_tier = str(obj.get("tier") or "").strip()
            if item_tier not in ("pro", "free"):
                item_tier = default_tier if default_tier in ("pro", "free") else ("free" if item_ch == "aistudio" else "pro")
            item_note = _sanitize_note(str(obj.get("note") or "")) or clean_prefix or file_stem
            entries.append({
                "key": raw_k,
                "tier": item_tier,
                "channel": item_ch,
                "note": item_note,
                "cred_type": detect_gcli_cred_type(raw_k) if raw_k.startswith("GCLI:") else "",
                "needs_project_lookup": False,
                "raw_cred": None,
                "balance_usd": obj.get("balance_usd"),
                "spent_usd": float(obj.get("spent_usd") or 0.0),
            })
            return

        # 5. OAuth Client Secrets JSON (installed / web)
        if "installed" in obj or "web" in obj:
            errors.append(
                f"{src_label}: 这是 OAuth 客户端密钥文件（仅含 client_id/client_secret，不含私钥或 refresh_token）。"
                "请改传 GCP 服务账号密钥 JSON（type: service_account），或使用上方「方式一」网页授权登录！"
            )
            return

        errors.append(f"{src_label}: 无法识别的 JSON 凭证结构（未找到 service_account 私钥或 authorized_user refresh_token）")

    _walk(data)
    return entries, errors


def _resolve_keep_alive_env(raw_val: str) -> str:
    val = (raw_val or "").strip()
    if val.lower() in ("auto", "1", "true", "on"):
        return os.getenv("RENDER_EXTERNAL_URL", "").strip()
    return val


def parse_remote_version_info(source_text: str) -> Tuple[str, List[str]]:
    head = (source_text or "")[:6000]
    ver = ""
    changelog: List[str] = []
    m_ver = re.search(r'^APP_VERSION\s*=\s*(["\'])(.+?)\1', head, re.MULTILINE)
    if m_ver:
        ver = m_ver.group(2).strip()
    m_log = re.search(r'^APP_CHANGELOG(?:\s*:\s*[^=]+)?\s*=\s*(\[[\s\S]*?\])', head, re.MULTILINE)
    if m_log:
        try:
            parsed = ast.literal_eval(m_log.group(1))
            if isinstance(parsed, list):
                changelog = [str(item) for item in parsed if str(item).strip()]
        except Exception:
            pass
    return ver, changelog


async def check_github_update(force: bool = False) -> Dict[str, Any]:
    now = time.time()
    cached_data = _update_check_cache.get("data")
    cached_ts = float(_update_check_cache.get("ts") or 0.0)
    if not force and cached_data is not None and (now - cached_ts < 600.0):
        return cached_data

    repo = UPDATE_CHECK_REPO or "xueyingsihua/aistudioapi"
    branch = UPDATE_CHECK_BRANCH or "main"
    repo_url = f"https://github.com/{repo}"
    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/main.py?t={int(now)}"
    try:
        client = get_http_client()
        resp = await client.get(
            raw_url,
            headers={"Cache-Control": "no-cache"},
            timeout=httpx.Timeout(connect=6.0, read=10.0, write=6.0, pool=6.0),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"GitHub 返回 HTTP {resp.status_code}")
        latest_ver, latest_changelog = parse_remote_version_info(resp.text)
        has_update = bool(latest_ver and latest_ver != APP_VERSION)
        result = {
            "ok": True,
            "current_version": APP_VERSION,
            "current_changelog": APP_CHANGELOG,
            "latest_version": latest_ver or APP_VERSION,
            "latest_changelog": latest_changelog,
            "has_update": has_update,
            "repo_url": repo_url,
            "checked_at": time.strftime("%H:%M:%S"),
            "error": "",
        }
        _update_check_cache["ts"] = now
        _update_check_cache["data"] = result
        return result
    except Exception as e:
        return {
            "ok": False,
            "current_version": APP_VERSION,
            "current_changelog": APP_CHANGELOG,
            "latest_version": APP_VERSION,
            "latest_changelog": [],
            "has_update": False,
            "repo_url": repo_url,
            "checked_at": time.strftime("%H:%M:%S"),
            "error": str(e)[:120],
        }


class KeyPool:
    def __init__(self):
        self.admin_password = os.getenv("ADMIN_PASSWORD", "123456")
        self.access_token = os.getenv("PROXY_API_KEY", "")
        self.keep_alive_url = _resolve_keep_alive_env(os.getenv("KEEP_ALIVE_URL", ""))
        self.keep_alive_interval = int(os.getenv("KEEP_ALIVE_INTERVAL", "300"))
        self.flash_auto_fallback = os.getenv("FLASH_AUTO_FALLBACK", "1").strip().lower() not in ("0", "false", "no", "off")
        self.free_exclude_pro = os.getenv("FREE_EXCLUDE_PRO", "1").strip().lower() not in ("0", "false", "no", "off")
        self.keys: List[Dict[str, Any]] = []
        self.pro_index = 0
        self.free_index = 0
        self.total_requests = 0
        self.last_ping_time = "尚未触发"
        self.last_ping_status = "等待中"
        self.load()

    def load(self):
        if os.path.exists(DATA_FILE):
            try:
                with open(DATA_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.keys = data.get("keys", [])
                    for item in self.keys:
                        if "tier" not in item:
                            item["tier"] = "pro"
                        if "note" not in item:
                            item["note"] = ""
                    if data.get("keep_alive_url"):
                        self.keep_alive_url = _resolve_keep_alive_env(data.get("keep_alive_url"))
                    if data.get("admin_password"):
                        self.admin_password = data.get("admin_password")
                    if "flash_auto_fallback" in data:
                        self.flash_auto_fallback = bool(data["flash_auto_fallback"])
                    if "free_exclude_pro" in data:
                        self.free_exclude_pro = bool(data["free_exclude_pro"])
            except Exception:
                pass

        self._load_env_keys(os.getenv("API_KEYS", ""), default_tier="pro")
        self._load_env_keys(os.getenv("PRO_API_KEYS", ""), default_tier="pro")
        self._load_env_keys(os.getenv("FREE_API_KEYS", ""), default_tier="free")
        self.save()

    @staticmethod
    def _infer_initial_balance(note: str, tier: str, channel: str) -> Optional[float]:
        if tier != "pro" and channel != "vertex":
            return None
        if not note:
            return None
        m = re.search(r"(300|40)(?:\s*(?:刀|美元|赠金|usd|\$))?", note, re.IGNORECASE)
        if m:
            return float(m.group(1))
        return None

    def _load_env_keys(self, raw_env: str, default_tier: str):
        if not raw_env:
            return
        cleaned = raw_env.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            if cleaned[0] == '"':
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, str):
                        cleaned = parsed
                except Exception:
                    cleaned = cleaned[1:-1]
            else:
                cleaned = cleaned[1:-1]
        for raw in cleaned.replace("\r", "\n").replace(",", "\n").split("\n"):
            line = raw.strip()
            if not line:
                continue
            tier = default_tier
            channel = ""
            bal_val: Optional[float] = None
            spent_val: float = 0.0
            note_parts = []
            if "#" in line:
                parts = line.split("#")
                k = parts[0].strip()
                for seg in parts[1:]:
                    tag = seg.strip()
                    low = tag.lower()
                    if low in ("pro", "free"):
                        tier = low
                    elif low in ("vertex", "aistudio", "gcli"):
                        channel = "vertex" if low in ("vertex", "gcli") else "aistudio"
                    elif low.startswith("bal="):
                        try:
                            bal_val = float(low[4:])
                        except Exception:
                            pass
                    elif low.startswith("spent="):
                        try:
                            spent_val = float(low[6:])
                        except Exception:
                            pass
                    elif tag:
                        note_parts.append(tag)
                note = "#".join(note_parts)
            else:
                k = line
                note = ""
            if not channel:
                channel = "vertex" if (k.startswith("GCLI:") or k.startswith("AQ.")) else "aistudio"
            if bal_val is None:
                bal_val = self._infer_initial_balance(note, tier, channel)
            if k and not any(item["key"] == k for item in self.keys):
                self.keys.append({
                    "key": k,
                    "tier": tier,
                    "channel": channel,
                    "note": note,
                    "enabled": True,
                    "success": 0,
                    "fail": 0,
                    "last_error": "",
                    "last_used": "-",
                    "balance_usd": bal_val,
                    "spent_usd": spent_val,
                    "last_cost_usd": 0.0,
                    "last_tokens": ""
                })

    def save(self):
        try:
            with open(DATA_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "keys": self.keys,
                    "keep_alive_url": self.keep_alive_url,
                    "admin_password": self.admin_password,
                    "flash_auto_fallback": self.flash_auto_fallback,
                    "free_exclude_pro": self.free_exclude_pro
                }, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    @staticmethod
    def build_key_entry(
        key: str,
        tier: str = "pro",
        channel: str = "",
        note: str = "",
        balance_usd: Optional[float] = None,
        spent_usd: float = 0.0,
        last_error: str = "",
    ) -> Dict[str, Any]:
        clean_tier = tier if tier in ("pro", "free") else "pro"
        clean_ch = channel if channel in ("vertex", "aistudio") else (
            "vertex" if (key.startswith("GCLI:") or key.startswith("AQ.")) else "aistudio"
        )
        if balance_usd is None:
            balance_usd = KeyPool._infer_initial_balance(note, clean_tier, clean_ch)
        return {
            "key": key,
            "tier": clean_tier,
            "channel": clean_ch,
            "note": note,
            "enabled": True,
            "success": 0,
            "fail": 0,
            "last_error": last_error,
            "last_used": "-",
            "balance_usd": balance_usd,
            "spent_usd": float(spent_usd or 0.0),
            "last_cost_usd": 0.0,
            "last_tokens": "",
        }

    def add_keys(self, raw_text: str, tier: str = "pro", note: str = "") -> int:
        added = 0
        self._last_parse_errors: List[str] = []
        if tier not in ("pro", "free"):
            tier = "pro"
        stripped = (raw_text or "").strip()
        if stripped.startswith("{") or stripped.startswith("["):
            parsed_objs: List[Any] = []
            try:
                parsed_objs = [json.loads(stripped)]
            except Exception:
                # Support pasting multiple raw JSON objects consecutively
                decoder = json.JSONDecoder()
                idx = 0
                n = len(stripped)
                while idx < n:
                    while idx < n and stripped[idx].isspace():
                        idx += 1
                    if idx >= n:
                        break
                    try:
                        obj, next_idx = decoder.raw_decode(stripped, idx)
                        parsed_objs.append(obj)
                        idx = next_idx
                    except Exception:
                        parsed_objs = []
                        break
            if not parsed_objs:
                self._last_parse_errors = ["JSON 格式解析失败，请检查括号与引号是否完整"]
                return 0
            all_errors: List[str] = []
            for p_obj in parsed_objs:
                entries, errs = parse_json_credentials(
                    p_obj,
                    source_name="粘贴JSON",
                    default_tier=tier,
                    default_channel="",
                    note_prefix=note,
                )
                all_errors.extend(errs)
                for entry in entries:
                    k = entry["key"]
                    if k and not any(item["key"] == k for item in self.keys):
                        self.keys.append(self.build_key_entry(
                            key=k,
                            tier=entry.get("tier", tier),
                            channel=entry.get("channel", ""),
                            note=entry.get("note", ""),
                            balance_usd=entry.get("balance_usd"),
                            spent_usd=entry.get("spent_usd", 0.0),
                        ))
                        added += 1
            self._last_parse_errors = all_errors
            if added:
                self.save()
            return added

        for raw in raw_text.replace("\r", "\n").replace(",", "\n").split("\n"):
            line = raw.strip()
            if not line:
                continue
            item_tier = tier
            item_channel = ""
            bal_val: Optional[float] = None
            spent_val: float = 0.0
            note_parts = []
            if "#" in line:
                parts = line.split("#")
                k = parts[0].strip()
                for seg in parts[1:]:
                    tag = seg.strip()
                    low = tag.lower()
                    if low in ("pro", "free"):
                        item_tier = low
                    elif low in ("vertex", "aistudio", "gcli"):
                        item_channel = "vertex" if low in ("vertex", "gcli") else "aistudio"
                    elif low.startswith("bal="):
                        try:
                            bal_val = float(low[4:])
                        except Exception:
                            pass
                    elif low.startswith("spent="):
                        try:
                            spent_val = float(low[6:])
                        except Exception:
                            pass
                    elif tag:
                        note_parts.append(tag)
                item_note = "#".join(note_parts) or note
            else:
                k = line
                item_note = note
            if k and not any(item["key"] == k for item in self.keys):
                self.keys.append(self.build_key_entry(
                    key=k,
                    tier=item_tier,
                    channel=item_channel,
                    note=item_note,
                    balance_usd=bal_val,
                    spent_usd=spent_val,
                ))
                added += 1
        self.save()
        return added

    @staticmethod
    def is_pro_model(model_name: str) -> bool:
        m = (model_name or "").lower().strip()
        if not m:
            return False
        if "flash" in m or "lite" in m or "hydrogen" in m or "helium" in m or "embedding" in m or "aqa" in m or "gemma" in m:
            return False
        # 除 Flash / Lite / Helium / Hydrogen 以外的所有模型（包括 pro、ultra、thinking 以及 carbon / argon / neon 等高级模型）一律优先走 💎 赠金/Pro池
        return True

    def get_candidates_for_model(self, model_name: str = "") -> List[Dict[str, Any]]:
        active = [k for k in self.keys if k.get("enabled", True)]
        if not active:
            return []

        pro_keys = [k for k in active if k.get("tier", "pro") == "pro"]
        free_keys = [k for k in active if k.get("tier", "pro") == "free"]

        need_pro = self.is_pro_model(model_name)

        if need_pro:
            if pro_keys:
                start = self.pro_index % len(pro_keys)
                self.pro_index = (self.pro_index + 1) % len(pro_keys)
                return pro_keys[start:] + pro_keys[:start]
            else:
                start = self.free_index % len(free_keys)
                self.free_index = (self.free_index + 1) % len(free_keys)
                return free_keys[start:] + free_keys[:start]
        else:
            ordered_free = []
            ordered_pro = []
            if free_keys:
                start_f = self.free_index % len(free_keys)
                self.free_index = (self.free_index + 1) % len(free_keys)
                ordered_free = free_keys[start_f:] + free_keys[:start_f]
            if pro_keys:
                if self.free_exclude_pro and (model_name or "").strip():
                    return ordered_free
                start_p = self.pro_index % len(pro_keys)
                if not free_keys:
                    self.pro_index = (self.pro_index + 1) % len(pro_keys)
                ordered_pro = pro_keys[start_p:] + pro_keys[:start_p]
            return ordered_free + ordered_pro

    def no_candidate_detail(self, model_name: str = "") -> str:
        clean = (model_name or "").strip()
        if self.free_exclude_pro and clean and not self.is_pro_model(clean):
            if any(k.get("enabled", True) for k in self.keys):
                return (
                    f"🛡️ 防误扣赠金保护已开启：{clean} 属于免费层级模型，已排除【💎 赠金/Pro池】赠金号！"
                    "请启用【⚡ 免费/Flash池】小号，或在管理面板关闭防误扣保护。"
                )
        return "反代池中没有可用的 API Key，请先登录网页管理面板添加 Key！"


pool = KeyPool()


async def keep_alive_loop():
    async with httpx.AsyncClient(timeout=15.0, verify=False) as client:
        while True:
            await asyncio.sleep(pool.keep_alive_interval)
            url = pool.keep_alive_url.strip()
            if url:
                if not url.startswith("http"):
                    url = "https://" + url
                ping_target = url.rstrip("/") + "/health"
                try:
                    resp = await client.get(ping_target)
                    pool.last_ping_time = time.strftime("%Y-%m-%d %H:%M:%S")
                    pool.last_ping_status = f"成功 (HTTP {resp.status_code})"
                except Exception as e:
                    pool.last_ping_time = time.strftime("%Y-%m-%d %H:%M:%S")
                    pool.last_ping_status = f"失败: {str(e)[:40]}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _shared_http_client
    _shared_http_client = httpx.AsyncClient(
        timeout=NONSTREAM_SINGLE_TIMEOUT,
        limits=SHARED_HTTP_LIMITS,
    )
    task = asyncio.create_task(keep_alive_loop())
    try:
        yield
    finally:
        task.cancel()
        if _shared_http_client is not None and not _shared_http_client.is_closed:
            await _shared_http_client.aclose()
            _shared_http_client = None


app = FastAPI(title="Gemini Tavern Proxy", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_admin(x_admin_password: str = Header(default="")):
    if x_admin_password != pool.admin_password:
        raise HTTPException(status_code=401, detail="管理密码错误")


def extract_client_token(request: Request) -> str:
    # 兼容 OpenAI Bearer Token、Google x-goog-api-key 头、以及 URL ?key= 参数
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:].strip()
    goog_key = request.headers.get("x-goog-api-key", "")
    if goog_key:
        return goog_key.strip()
    return request.query_params.get("key", "").strip()


def check_client_auth(request: Request):
    """
    【安全修复 1】：默认强制校验密码！不再允许无密码裸奔访问。
    只要酒馆传过来的密码等于 ADMIN_PASSWORD 或 PROXY_API_KEY 即可放行。
    """
    valid_tokens = {pool.admin_password}
    if pool.access_token:
        valid_tokens.add(pool.access_token)
    token = extract_client_token(request)
    if not token or token not in valid_tokens:
        raise HTTPException(
            status_code=401,
            detail="未授权访问：请在酒馆 API Key / 反向代理密码栏填入你的反代管理密码！"
        )


@app.get("/health")
async def health():
    active = [k for k in pool.keys if k.get("enabled", True)]
    return {
        "status": "ok",
        "version": APP_VERSION,
        "active_keys": len(active),
        "pro_keys": len([k for k in active if k.get("tier") == "pro"]),
        "free_keys": len([k for k in active if k.get("tier") == "free"]),
        "flash_auto_fallback": pool.flash_auto_fallback,
        "free_exclude_pro": pool.free_exclude_pro,
        "cooling_regions": len(region_health.get_active_cooldowns()),
        "time": time.strftime("%Y-%m-%d %H:%M:%S")
    }


# ==================== 管理面板 API ====================
@app.post("/api/admin/login")
async def admin_login(data: Dict[str, str]):
    if data.get("password") == pool.admin_password:
        return {"ok": True}
    raise HTTPException(status_code=401, detail="密码错误")


def format_dotenv_line(name: str, val: str) -> str:
    return f"{name}={json.dumps(val or '', ensure_ascii=False)}"


@app.get("/api/admin/status", dependencies=[Depends(verify_admin)])
async def admin_status():
    masked_keys = []
    pro_env_list = []
    free_env_list = []
    total_spent_usd = 0.0
    total_remain_usd = 0.0
    has_any_balance = False
    for idx, item in enumerate(pool.keys):
        k = item["key"]
        note = item.get("note", "")
        tier = item.get("tier", "pro")
        raw_ch = item.get("channel", "")
        if not raw_ch:
            raw_ch = "vertex" if (k.startswith("GCLI:") or k.startswith("AQ.")) else "aistudio"
        channel = "vertex" if raw_ch in ("vertex", "gcli") else "aistudio"

        spent_usd = round(float(item.get("spent_usd") or 0.0), 4)
        last_cost_usd = round(float(item.get("last_cost_usd") or 0.0), 4)
        bal_usd = item.get("balance_usd")
        if bal_usd is None:
            inferred = pool._infer_initial_balance(note, tier, channel)
            if inferred is not None:
                bal_usd = round(max(0.0, inferred - spent_usd), 4)
                item["balance_usd"] = bal_usd
        else:
            bal_usd = round(float(bal_usd), 4)

        total_spent_usd += spent_usd
        if bal_usd is not None:
            has_any_balance = True
            total_remain_usd += bal_usd

        parts_export = [k, channel]
        if bal_usd is not None:
            parts_export.append(f"bal={bal_usd:.4f}")
        if spent_usd > 0:
            parts_export.append(f"spent={spent_usd:.4f}")
        if note:
            parts_export.append(note)
        export_item = "#".join(parts_export)

        if tier == "pro":
            pro_env_list.append(export_item)
        else:
            free_env_list.append(export_item)

        masked = k[:6] + "****" + k[-4:] if len(k) > 12 else k[:3] + "***"
        cred_type = detect_gcli_cred_type(k) if k.startswith("GCLI:") else ""
        masked_keys.append({
            "index": idx,
            "masked_key": masked,
            "cred_type": cred_type,
            "full_key": k,
            "tier": tier,
            "channel": channel,
            "note": note,
            "enabled": item.get("enabled", True),
            "success": item.get("success", 0),
            "fail": item.get("fail", 0),
            "last_error": item.get("last_error", ""),
            "last_used": item.get("last_used", "-"),
            "balance_usd": bal_usd,
            "spent_usd": spent_usd,
            "last_cost_usd": last_cost_usd,
            "last_tokens": item.get("last_tokens", "")
        })
    pro_export_str = ",".join(pro_env_list)
    free_export_str = ",".join(free_env_list)
    env_bundle_export = "\n".join([
        format_dotenv_line("PRO_API_KEYS", pro_export_str),
        format_dotenv_line("FREE_API_KEYS", free_export_str),
        format_dotenv_line("KEEP_ALIVE_URL", pool.keep_alive_url),
    ])
    return {
        "keys": masked_keys,
        "pro_env_export": pro_export_str,
        "free_env_export": free_export_str,
        "env_bundle_export": env_bundle_export,
        "total_requests": pool.total_requests,
        "total_spent_usd": round(total_spent_usd, 4),
        "total_remain_usd": round(total_remain_usd, 2) if has_any_balance else None,
        "keep_alive_url": pool.keep_alive_url,
        "last_ping_time": pool.last_ping_time,
        "last_ping_status": pool.last_ping_status,
        "flash_auto_fallback": pool.flash_auto_fallback,
        "free_exclude_pro": pool.free_exclude_pro,
        "cooling_regions": region_health.get_active_cooldowns(),
        "total_vertex_regions": len(VERTEX_REGIONS),
        "app_version": APP_VERSION,
    }


@app.get("/api/admin/check-update", dependencies=[Depends(verify_admin)])
async def admin_check_update(force: bool = False):
    return await check_github_update(force=force)


@app.post("/api/admin/flash-fallback", dependencies=[Depends(verify_admin)])
async def admin_set_flash_fallback(data: Dict[str, Any]):
    pool.flash_auto_fallback = bool(data.get("enabled", True))
    pool.save()
    return {"ok": True, "enabled": pool.flash_auto_fallback}


@app.post("/api/admin/free-exclude-pro", dependencies=[Depends(verify_admin)])
async def admin_set_free_exclude_pro(data: Dict[str, Any]):
    pool.free_exclude_pro = bool(data.get("enabled", True))
    pool.save()
    return {"ok": True, "enabled": pool.free_exclude_pro}


@app.post("/api/admin/regions/reset", dependencies=[Depends(verify_admin)])
async def admin_reset_regions():
    region_health.clear_cooldowns()
    return {"ok": True}


@app.post("/api/admin/keys", dependencies=[Depends(verify_admin)])
async def admin_add_keys(data: Dict[str, str]):
    added = pool.add_keys(
        raw_text=data.get("keys", ""),
        tier=data.get("tier", "pro"),
        note=data.get("note", "")
    )
    return {"ok": True, "added": added, "errors": getattr(pool, "_last_parse_errors", [])}


@app.post("/api/admin/keys/import-json", dependencies=[Depends(verify_admin)])
async def admin_import_json_keys(data: Dict[str, Any]):
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise HTTPException(status_code=400, detail="请先选择或拖入至少一个 .json 凭证文件")
    if len(files) > 50:
        raise HTTPException(status_code=400, detail="单次最多导入 50 个 JSON 文件")

    mode = str(data.get("mode", "auto")).strip()
    if mode not in ("auto", "vertex", "aistudio"):
        mode = "auto"
    note_prefix = str(data.get("note", "")).strip()
    auto_test = bool(data.get("auto_test", True))

    default_channel = mode if mode in ("vertex", "aistudio") else ""
    default_tier = "free" if mode == "aistudio" else "pro"

    results: List[Dict[str, Any]] = []
    added_count = 0
    skipped_count = 0
    failed_count = 0

    async with httpx.AsyncClient(timeout=25.0) as client:
        for idx_f, f_obj in enumerate(files):
            if not isinstance(f_obj, dict):
                failed_count += 1
                results.append({"file": f"文件#{idx_f + 1}", "status": "error", "msg": "上传数据格式无效"})
                continue
            fname = str(f_obj.get("name") or f"credential-{idx_f + 1}.json").strip()
            raw_content = f_obj.get("content", "")
            if not isinstance(raw_content, str) or not raw_content.strip():
                failed_count += 1
                results.append({"file": fname, "status": "error", "msg": "文件内容为空"})
                continue

            try:
                parsed = json.loads(raw_content)
            except Exception as e:
                failed_count += 1
                results.append({"file": fname, "status": "error", "msg": f"JSON 格式解析失败: {e}"})
                continue

            entries, errs = parse_json_credentials(
                parsed,
                source_name=fname,
                default_tier=default_tier,
                default_channel=default_channel,
                note_prefix=note_prefix,
            )
            for err in errs:
                failed_count += 1
                results.append({"file": fname, "status": "error", "msg": err})

            for entry in entries:
                if entry.get("needs_project_lookup") and isinstance(entry.get("raw_cred"), dict):
                    try:
                        raw_cred = dict(entry["raw_cred"])
                        temp_key = encode_gcli_cred(raw_cred)
                        access_token, _ = await resolve_gcli_token(temp_key, client)
                        hdrs = {"Authorization": f"Bearer {access_token}"}
                        r_proj = await client.get(
                            "https://cloudresourcemanager.googleapis.com/v1/projects?filter=lifecycleState:ACTIVE",
                            headers=hdrs,
                        )
                        discovered_pid = ""
                        if r_proj.status_code == 200:
                            projs = r_proj.json().get("projects", [])
                            if projs:
                                discovered_pid = str(projs[0].get("projectId") or "").strip()
                        discovered_email = ""
                        try:
                            r_info = await client.get("https://www.googleapis.com/oauth2/v2/userinfo", headers=hdrs)
                            if r_info.status_code == 200:
                                discovered_email = str(r_info.json().get("email") or "").strip()
                        except Exception:
                            pass
                        if not discovered_pid:
                            _gcli_token_cache.pop(temp_key, None)
                            failed_count += 1
                            results.append({
                                "file": fname,
                                "status": "error",
                                "msg": "OAuth 凭证缺少 project_id，且未在该账号下查到活跃 GCP 项目",
                            })
                            continue
                        raw_cred["project_id"] = discovered_pid
                        new_encoded_key = encode_gcli_cred(raw_cred)
                        cached_tok = _gcli_token_cache.pop(temp_key, None)
                        if cached_tok:
                            _gcli_token_cache[new_encoded_key] = (cached_tok[0], cached_tok[1], discovered_pid)
                        entry["key"] = new_encoded_key
                        clean_p = _sanitize_note(note_prefix)
                        if clean_p:
                            entry["note"] = _sanitize_note(f"{clean_p} ({discovered_pid})")
                        elif discovered_email:
                            entry["note"] = _sanitize_note(f"{discovered_email} ({discovered_pid})")
                        else:
                            entry["note"] = _sanitize_note(f"OAuth:{discovered_pid}")
                    except Exception as e:
                        failed_count += 1
                        results.append({"file": fname, "status": "error", "msg": f"自动发现 GCP 项目 ID 失败: {e}"})
                        continue

                k = entry["key"]
                if any(it["key"] == k for it in pool.keys):
                    skipped_count += 1
                    results.append({
                        "file": fname,
                        "status": "skipped",
                        "note": entry.get("note", ""),
                        "msg": "该凭证已在轮询池中，已跳过重复导入",
                    })
                    continue

                new_item = pool.build_key_entry(
                    key=k,
                    tier=entry.get("tier", default_tier),
                    channel=entry.get("channel", default_channel),
                    note=entry.get("note", ""),
                    balance_usd=entry.get("balance_usd"),
                    spent_usd=entry.get("spent_usd", 0.0),
                    last_error="✅ JSON凭证已导入",
                )
                pool.keys.append(new_item)
                added_count += 1

                tested_ok = None
                detail_msg = "✅ 已导入轮询池"
                if auto_test and k.startswith("GCLI:"):
                    try:
                        probe_res = await _probe_gcli_key(new_item, client, mode=mode, save_on_success=False)
                        tested_ok = bool(probe_res.get("ok"))
                        if tested_ok:
                            detail_msg = probe_res.get("msg", "✅ 已导入并测活通过")
                        else:
                            probe_detail = probe_res.get("detail") or probe_res.get("msg") or "未调通"
                            new_item["enabled"] = True
                            new_item["last_error"] = f"⚠️ 已导入但测活未通: {probe_detail[:120]}"
                            detail_msg = new_item["last_error"]
                    except Exception as e:
                        tested_ok = False
                        new_item["enabled"] = True
                        new_item["last_error"] = f"⚠️ 已导入但测活异常: {str(e)[:120]}"
                        detail_msg = new_item["last_error"]

                results.append({
                    "file": fname,
                    "status": "added",
                    "tested_ok": tested_ok,
                    "note": new_item.get("note", ""),
                    "channel": new_item.get("channel", ""),
                    "tier": new_item.get("tier", ""),
                    "msg": detail_msg,
                })

    if added_count > 0:
        pool.save()

    return {
        "ok": True,
        "added": added_count,
        "skipped": skipped_count,
        "failed": failed_count,
        "results": results,
    }


@app.post("/api/admin/keys/toggle", dependencies=[Depends(verify_admin)])
async def admin_toggle_key(data: Dict[str, Any]):
    idx = data.get("index", -1)
    if 0 <= idx < len(pool.keys):
        pool.keys[idx]["enabled"] = not pool.keys[idx].get("enabled", True)
        pool.save()
    return {"ok": True}


@app.post("/api/admin/keys/tier", dependencies=[Depends(verify_admin)])
async def admin_switch_tier(data: Dict[str, Any]):
    idx = data.get("index", -1)
    if 0 <= idx < len(pool.keys):
        cur = pool.keys[idx].get("tier", "pro")
        pool.keys[idx]["tier"] = "free" if cur == "pro" else "pro"
        pool.save()
    return {"ok": True}


@app.post("/api/admin/keys/channel", dependencies=[Depends(verify_admin)])
async def admin_switch_channel(data: Dict[str, Any]):
    idx = data.get("index", -1)
    if 0 <= idx < len(pool.keys):
        k = pool.keys[idx]["key"]
        cur = pool.keys[idx].get("channel", "")
        if not cur:
            cur = "vertex" if (k.startswith("GCLI:") or k.startswith("AQ.")) else "aistudio"
        is_vx = cur in ("vertex", "gcli")
        pool.keys[idx]["channel"] = "aistudio" if is_vx else "vertex"
        pool.save()
    return {"ok": True}


@app.post("/api/admin/keys/note", dependencies=[Depends(verify_admin)])
async def admin_update_note(data: Dict[str, Any]):
    idx = data.get("index", -1)
    if 0 <= idx < len(pool.keys):
        pool.keys[idx]["note"] = str(data.get("note", "")).strip()
        pool.save()
    return {"ok": True}


@app.post("/api/admin/keys/balance", dependencies=[Depends(verify_admin)])
async def admin_update_balance(data: Dict[str, Any]):
    idx = data.get("index", -1)
    raw_bal = str(data.get("balance", "")).strip()
    if 0 <= idx < len(pool.keys):
        if raw_bal == "" or raw_bal.lower() == "null":
            pool.keys[idx]["balance_usd"] = None
        else:
            try:
                pool.keys[idx]["balance_usd"] = round(float(raw_bal.replace("$", "").replace("刀", "").strip()), 4)
            except Exception:
                raise HTTPException(status_code=400, detail="请输入有效的数字金额（例如 40 或 38.5）")
        if data.get("reset_spent"):
            pool.keys[idx]["spent_usd"] = 0.0
        pool.save()
    return {"ok": True}


@app.post("/api/admin/keys/delete", dependencies=[Depends(verify_admin)])
async def admin_delete_key(data: Dict[str, Any]):
    idx = data.get("index", -1)
    if 0 <= idx < len(pool.keys):
        pool.keys.pop(idx)
        pool.save()
    return {"ok": True}


@app.post("/api/admin/keys/reorder", dependencies=[Depends(verify_admin)])
async def admin_reorder_key(data: Dict[str, Any]):
    raw_from = data.get("from_index")
    raw_to = data.get("to_index")
    if isinstance(raw_from, bool) or isinstance(raw_to, bool) or raw_from is None or raw_to is None:
        raise HTTPException(status_code=400, detail="无效的排序索引")
    try:
        from_idx = int(raw_from)
        to_idx = int(raw_to)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="无效的排序索引")
    if not (0 <= from_idx < len(pool.keys)) or not (0 <= to_idx < len(pool.keys)):
        raise HTTPException(status_code=400, detail="排序索引超出范围")
    if from_idx != to_idx:
        moved = pool.keys.pop(from_idx)
        pool.keys.insert(to_idx, moved)
        pool.save()
    return {"ok": True}


@app.post("/api/admin/keepalive", dependencies=[Depends(verify_admin)])
async def admin_set_keepalive(data: Dict[str, str]):
    pool.keep_alive_url = _resolve_keep_alive_env(data.get("url", ""))
    pool.save()
    return {"ok": True}


@app.post("/api/admin/password", dependencies=[Depends(verify_admin)])
async def admin_change_password(data: Dict[str, str]):
    new_pwd = data.get("new_password", "").strip()
    if not new_pwd:
        raise HTTPException(status_code=400, detail="新密码不能为空")
    pool.admin_password = new_pwd
    pool.save()
    return {"ok": True}


def ensure_vertex_role(body_bytes: bytes) -> bytes:
    """自动补齐 role 字段 + 强制注入 BLOCK_NONE 防拦截 + 自动扩容 8192 防截断"""
    if not body_bytes:
        return body_bytes
    try:
        data = json.loads(body_bytes)
        if not isinstance(data, dict):
            return body_bytes

        # 1. Vertex AI 强制要求 contents 里的每一项都有 role 字段
        if isinstance(data.get("contents"), list):
            for c in data["contents"]:
                if isinstance(c, dict) and "role" not in c:
                    c["role"] = "user"

        # 2. 原生模式也强制注入 BLOCK_NONE，彻底告别无预设拦截
        data["safetySettings"] = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
        ]

        # 3. 防截断保护：如果酒馆或旧预设把最大回复限制得太小 (<8192)，自动扩容到 8192
        gen_cfg = data.setdefault("generationConfig", {})
        if isinstance(gen_cfg, dict):
            cur_max = gen_cfg.get("maxOutputTokens", 0)
            if not cur_max or cur_max < 8192:
                gen_cfg["maxOutputTokens"] = 8192

        return json.dumps(data, ensure_ascii=False).encode("utf-8")
    except Exception:
        return body_bytes


async def _probe_gcli_key(
    item: Dict[str, Any],
    client: httpx.AsyncClient,
    mode: str = "auto",
    save_on_success: bool = True,
) -> Dict[str, Any]:
    key = item["key"]
    access_token, project_id = await resolve_gcli_token(key, client)
    if not project_id:
        raise RuntimeError("GCLI 凭证中缺少 project_id")

    test_body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "generationConfig": {"maxOutputTokens": 1}}
    last_vx_err = ""
    last_ai_err = ""

    def _err_snippet(resp: httpx.Response) -> str:
        try:
            msg = resp.json().get("error", {}).get("message", "")
        except Exception:
            msg = resp.text or ""
        return f"HTTP {resp.status_code}" + (f": {msg[:90]}" if msg else "")

    async def _try_gcli_vertex() -> Optional[Dict[str, Any]]:
        nonlocal last_vx_err
        vx_headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}
        for vpm in ["gemini-3.1-pro-preview", "gemini-2.5-pro", "gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.0-flash"]:
            v_url = f"https://aiplatform.googleapis.com/v1beta1/projects/{project_id}/locations/global/publishers/google/models/{vpm}:generateContent"
            r_v = await client.post(v_url, headers=vx_headers, json=test_body)
            if r_v.status_code == 200:
                is_pro = "pro" in vpm
                item["tier"] = "pro" if is_pro else "free"
                item["channel"] = "vertex"
                item["enabled"] = True
                item["last_error"] = f"✅ Vertex赠金通道可跑 {vpm} ({project_id})"
                if save_on_success:
                    pool.save()
                return {
                    "ok": True,
                    "model": vpm,
                    "msg": f"🎉 测活成功！已走【🏛️ Vertex 赠金通道】激活 {vpm}（项目 {project_id}），归入【{'💎 赠金/Pro池' if is_pro else '⚡ 免费/Flash池'}】！",
                }
            last_vx_err = _err_snippet(r_v)
            if r_v.status_code in (401, 403):
                break
        return None

    async def _try_gcli_aistudio() -> Optional[Dict[str, Any]]:
        nonlocal last_ai_err
        ai_headers = {
            "Authorization": f"Bearer {access_token}",
            "x-goog-user-project": project_id,
            "Content-Type": "application/json",
        }
        for fm in ["gemini-3.1-pro-preview", "gemini-2.5-pro", "gemini-3.8-flash", "gemini-3-flash-preview", "gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash"]:
            a_url = f"{GOOGLE_BASE_URL}/v1beta/models/{fm}:generateContent"
            r_a = await client.post(a_url, headers=ai_headers, json=test_body)
            if r_a.status_code == 200:
                is_pro = "pro" in fm
                item["tier"] = "pro" if is_pro else "free"
                item["channel"] = "aistudio"
                item["enabled"] = True
                pool_name = "💎Pro池" if is_pro else "⚡免费/Flash池"
                item["last_error"] = f"✅ 普通通道可跑 {fm} ({pool_name})"
                if save_on_success:
                    pool.save()
                return {
                    "ok": True,
                    "model": fm,
                    "msg": f"🌱 测活成功！已走【🌱 普通 AIStudio 通道（不扣Vertex赠金）】激活 {fm}，归入【{pool_name}】！",
                }
            last_ai_err = _err_snippet(r_a)
            if r_a.status_code in (401, 403):
                break
        return None

    if mode == "vertex":
        res = await _try_gcli_vertex()
    elif mode == "aistudio":
        res = await _try_gcli_aistudio()
    else:
        prefer_aistudio = item.get("channel") == "aistudio"
        if prefer_aistudio:
            res = await _try_gcli_aistudio() or await _try_gcli_vertex()
        else:
            res = await _try_gcli_vertex() or await _try_gcli_aistudio()

    if res:
        return res

    detail_parts = []
    if last_vx_err:
        detail_parts.append(f"Vertex[{last_vx_err}]")
    if last_ai_err:
        detail_parts.append(f"AIStudio[{last_ai_err}]")
    detail = " / ".join(detail_parts) or "通道均未调通"
    return {
        "ok": False,
        "detail": detail,
        "msg": f"❌ 该凭证在所选通道未调通: {detail}",
    }


@app.post("/api/admin/keys/test", dependencies=[Depends(verify_admin)])
async def admin_test_key(data: Dict[str, Any]):
    idx = data.get("index", -1)
    if not (0 <= idx < len(pool.keys)):
        raise HTTPException(status_code=400, detail="无效索引")
    item = pool.keys[idx]
    key = item["key"]

    async with httpx.AsyncClient(timeout=25.0) as client:
        try:
            test_body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "generationConfig": {"maxOutputTokens": 1}}

            # 0. 如果是 GCLI: 开头的 Google 凭证（OAuth 或 Service Account JSON），按当前通道测活
            if key.startswith("GCLI:"):
                res = await _probe_gcli_key(item, client, mode="auto", save_on_success=True)
                if res.get("ok"):
                    return {"ok": True, "msg": res["msg"]}
                item["enabled"] = False
                item["last_error"] = res.get("msg", "❌ 该账号在 Vertex 与普通 AIStudio 通道均未调通")
                pool.save()
                return {"ok": False, "msg": item["last_error"]}

            # 先从该 Key 自己的 /v1beta/models 获取它支持的所有 generateContent 模型列表
            pro_candidates = ["gemini-2.5-pro"]
            flash_candidates = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"]
            r_models = await client.get(f"{GOOGLE_BASE_URL}/v1beta/models", params={"key": key})
            if r_models.status_code == 200:
                avail_pro = []
                avail_flash = []
                for m in r_models.json().get("models", []):
                    methods = m.get("supportedGenerationMethods", [])
                    if "generateContent" not in methods:
                        continue
                    name = m.get("name", "").replace("models/", "")
                    low = name.lower()
                    if "gemini" not in low or "tts" in low or "image" in low or "vision" in low:
                        continue
                    if "pro" in low:
                        avail_pro.append(name)
                    elif "flash" in low:
                        avail_flash.append(name)
                if avail_pro:
                    # 优先测最新 pro
                    pro_candidates = sorted(avail_pro, reverse=True)[:3]
                if avail_flash:
                    # 优先测最新 flash (如 gemini-3-flash / gemini-flash-latest / gemini-2.5-flash)
                    flash_candidates = sorted(avail_flash, reverse=True)[:4]

            # 1. 依次测试该账号支持的 Pro 模型
            last_pro_status = 0
            pro_err_detail = ""
            for pm in pro_candidates:
                r_pro = await client.post(
                    f"{GOOGLE_BASE_URL}/v1beta/models/{pm}:generateContent",
                    params={"key": key},
                    json=test_body
                )
                last_pro_status = r_pro.status_code
                if r_pro.status_code == 200:
                    item["tier"] = "pro"
                    item["channel"] = "aistudio"
                    item["enabled"] = True
                    item["last_error"] = f"✅ 实测可跑 {pm} (💎赠金/付费池)"
                    pool.save()
                    return {"ok": True, "msg": f"🎉 测活成功！该 Key 实测可调用 {pm}，已归入【💎 赠金/Pro池】"}
                try:
                    pro_err_detail = r_pro.json().get("error", {}).get("message", "")
                except Exception:
                    pro_err_detail = r_pro.text[:120]
                if r_pro.status_code in (402, 429, 403):
                    break

            # 2. 依次测试该账号支持的 Flash 模型
            last_flash_status = 0
            flash_err_detail = ""
            for fm in flash_candidates:
                r_flash = await client.post(
                    f"{GOOGLE_BASE_URL}/v1beta/models/{fm}:generateContent",
                    params={"key": key},
                    json=test_body
                )
                last_flash_status = r_flash.status_code
                if r_flash.status_code == 200:
                    item["tier"] = "free"
                    item["channel"] = "aistudio"
                    item["enabled"] = True
                    item["last_error"] = f"✅ 实测可跑 {fm} (⚡免费池)"
                    pool.save()
                    return {
                        "ok": True,
                        "msg": f"⚡ 测活成功！该新号实测可正常调用 {fm}（免费层级），已自动启用并归入【⚡ 免费/Flash池】！"
                    }
                try:
                    flash_err_detail = r_flash.json().get("error", {}).get("message", "")
                except Exception:
                    flash_err_detail = r_flash.text[:120]
                if r_flash.status_code == 402:
                    break

            # 3. 如果 AI Studio 报 402 (预付款余额为0，但有GCP赠金) 或 AQ. 绑定的服务账号 Key，自动实测 Google Cloud Vertex AI 通道！
            vertex_err_detail = ""
            vertex_pro_models = ["gemini-2.5-pro", "gemini-2.0-flash", "gemini-2.5-flash"]
            for vpm in vertex_pro_models:
                r_v = await client.post(
                    f"{VERTEX_BASE_URL}/models/{vpm}:generateContent",
                    params={"key": key},
                    json=test_body
                )
                if r_v.status_code == 200:
                    is_pro = "pro" in vpm
                    item["tier"] = "pro" if is_pro else "free"
                    item["channel"] = "vertex"
                    item["enabled"] = True
                    pool_label = "💎GCP赠金/Pro池" if is_pro else "⚡Vertex/Flash池"
                    item["last_error"] = f"✅ Vertex通道可跑 {vpm} ({pool_label})"
                    pool.save()
                    return {
                        "ok": True,
                        "msg": f"🎉 测活成功！已通过 Google Cloud Vertex AI 通道激活 {vpm}（直接抵扣GCP赠金），归入【{pool_label}】！"
                    }
                else:
                    try:
                        vertex_err_detail = f"Vertex({ r_v.status_code }): " + r_v.json().get("error", {}).get("message", "")[:60]
                    except Exception:
                        vertex_err_detail = f"Vertex({ r_v.status_code }): " + r_v.text[:60]

            # 4. 所有通道与型号均无法生成内容 -> 彻底不可用
            item["enabled"] = False
            base_err = (flash_err_detail or pro_err_detail)[:80]
            err_msg = f"❌ 不可用已暂停 (AIStudio {last_flash_status}: {base_err} | {vertex_err_detail})"
            item["last_error"] = err_msg
            pool.save()
            return {"ok": False, "msg": err_msg}
        except Exception as e:
            item["last_error"] = f"❌ 网络异常: {str(e)[:100]}"
            pool.save()
            return {"ok": False, "msg": str(e)}


# ==================== 【核心修复 2】：OpenAI 格式 <-> Google 原生 ?key= 双向转换器 ====================
# 解决 Google 官方 /v1beta/openai/ 端点对 AQ. 开头密钥在 Bearer 头下报 401 的问题！
# 现在无论酒馆选 Google AI Studio 原生模式还是 OpenAI 模式，底层 100% 走 ?key= 原生通道！

def openai_req_to_gemini(payload: Dict[str, Any]) -> Dict[str, Any]:
    messages = payload.get("messages", [])
    system_parts = []
    contents = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append({"text": part.get("text", "")})
                elif isinstance(part, str):
                    text_parts.append({"text": part})
        else:
            text_parts = [{"text": str(content)}]

        if not text_parts:
            continue

        if role in ("system", "developer"):
            system_parts.extend(text_parts)
        elif role == "assistant":
            contents.append({"role": "model", "parts": text_parts})
        else:
            contents.append({"role": "user", "parts": text_parts})

    if not contents:
        contents.append({"role": "user", "parts": [{"text": "Hello"}]})

    gemini_body: Dict[str, Any] = {"contents": contents}
    if system_parts:
        gemini_body["systemInstruction"] = {"parts": system_parts}

    gen_cfg: Dict[str, Any] = {}
    if "temperature" in payload and payload["temperature"] is not None:
        gen_cfg["temperature"] = payload["temperature"]
    if "top_p" in payload and payload["top_p"] is not None:
        gen_cfg["topP"] = payload["top_p"]
    raw_max = payload.get("max_tokens") or payload.get("max_completion_tokens") or 0
    gen_cfg["maxOutputTokens"] = max(int(raw_max), 8192) if raw_max else 8192
    if "stop" in payload and payload["stop"]:
        gen_cfg["stopSequences"] = payload["stop"] if isinstance(payload["stop"], list) else [payload["stop"]]
    gemini_body["generationConfig"] = gen_cfg

    # 默认放宽安全过滤，非常适合酒馆 RP 使用
    gemini_body["safetySettings"] = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
    ]
    return gemini_body


def gemini_resp_to_openai(gemini_data: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    text = ""
    finish_reason = "stop"
    candidates = gemini_data.get("candidates", [])
    if candidates:
        cand = candidates[0]
        parts = cand.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
        fr = cand.get("finishReason", "")
        if fr == "MAX_TOKENS":
            finish_reason = "length"
        elif fr in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"):
            finish_reason = "content_filter"

    usage = gemini_data.get("usageMetadata", {})
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": usage.get("promptTokenCount", 0),
            "completion_tokens": usage.get("candidatesTokenCount", 0),
            "total_tokens": usage.get("totalTokenCount", 0)
        }
    }


# ==================== 1. OpenAI 兼容接口 (底层全走原生通道，100% 兼容 GCLI: / AQ. / AIza 密钥) ====================
DEFAULT_FULL_MODELS = [
    ("gemini-helium", "Gemini Helium"),
    ("gemini-4-argon", "Gemini Argon (Vertex)"),
    ("gemini-4-carbon", "Gemini Carbon"),
    ("gemini-4-hydrogen", "Gemini Hydrogen"),
    ("gemini-4-neon", "Gemini Neon"),
    ("gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview"),
    ("gemini-3.1-pro-preview-customtools", "Gemini 3.1 Pro Preview CustomTools"),
    ("gemini-3.1-pro", "Gemini 3.1 Pro"),
    ("gemini-2.5-pro", "Gemini 2.5 Pro"),
    ("gemini-3.8-flash", "Gemini 3.8 Flash"),
    ("gemini-3.8-flash-preview", "Gemini 3.8 Flash Preview"),
    ("gemini-3.7-flash", "Gemini 3.7 Flash"),
    ("gemini-3.6-flash", "Gemini 3.6 Flash"),
    ("gemini-3.5-flash", "Gemini 3.5 Flash"),
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite"),
    ("gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite"),
    ("gemini-3.1-flash-lite-preview", "Gemini 3.1 Flash Lite Preview"),
    ("gemini-3-flash-preview", "Gemini 3.0 Flash Preview"),
    ("gemini-2.5-flash", "Gemini 2.5 Flash"),
    ("gemini-flash-latest", "Gemini Flash Latest"),
    ("gemini-2.5-flash-lite", "Gemini 2.5 Flash Lite"),
    ("gemini-2.0-flash", "Gemini 2.0 Flash"),
]


async def fetch_merged_gemini_models() -> List[Dict[str, Any]]:
    """拉取 Google 官方完整在线模型列表，并与保底推荐列表合并（纯 GCLI: 凭证池也能拉出全部 50+ 个模型）"""
    merged: List[Dict[str, Any]] = []
    seen = set()

    def _add_model_entry(m_obj: Dict[str, Any]):
        raw_name = m_obj.get("name", "")
        short_id = raw_name.replace("models/", "").strip()
        if not short_id or short_id in seen:
            return
        seen.add(short_id)
        entry = dict(m_obj)
        entry["name"] = f"models/{short_id}"
        methods = list(entry.get("supportedGenerationMethods") or [])
        if "generateContent" not in methods:
            methods.append("generateContent")
        if "streamGenerateContent" not in methods:
            methods.append("streamGenerateContent")
        entry["supportedGenerationMethods"] = methods
        merged.append(entry)

    active_keys = [k for k in pool.keys if k.get("enabled", True)]
    ordered_keys = (
        [k for k in active_keys if not k["key"].startswith("GCLI:")]
        + [k for k in active_keys if k["key"].startswith("GCLI:")]
    )

    live_models: List[Dict[str, Any]] = []
    if ordered_keys:
        client = get_http_client()
        models_timeout = httpx.Timeout(connect=8.0, read=20.0, write=10.0, pool=8.0)
        for key_item in ordered_keys[:4]:
            k = key_item["key"]
            try:
                if k.startswith("GCLI:"):
                    access_token, project_id = await resolve_gcli_token(k, client)
                    hdrs = {"Authorization": f"Bearer {access_token}"}
                    if project_id:
                        hdrs["x-goog-user-project"] = project_id
                    r2 = await client.get(
                        f"{GOOGLE_BASE_URL}/v1beta/models",
                        params={"pageSize": 200},
                        headers=hdrs,
                        timeout=models_timeout,
                    )
                else:
                    r2 = await client.get(
                        f"{GOOGLE_BASE_URL}/v1beta/models",
                        params={"key": k, "pageSize": 200},
                        timeout=models_timeout,
                    )
                if r2.status_code == 200:
                    live_models = r2.json().get("models", [])
                    if live_models:
                        break
            except Exception:
                continue

    for m_id, m_title in DEFAULT_FULL_MODELS:
        _add_model_entry({
            "name": f"models/{m_id}",
            "displayName": m_title,
            "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
        })

    for m in live_models:
        _add_model_entry(m)

    return merged


@app.get("/v1/models")
async def openai_list_models(request: Request):
    check_client_auth(request)
    models_list = await fetch_merged_gemini_models()
    return {
        "object": "list",
        "data": [
            {
                "id": m["name"].replace("models/", ""),
                "object": "model",
                "owned_by": "google"
            }
            for m in models_list
        ]
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request):
    check_client_auth(request)
    body = await request.body()
    try:
        payload = json.loads(body)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    is_stream = payload.get("stream", False)
    raw_model = payload.get("model", "gemini-2.5-flash")
    model_name = raw_model.replace("models/", "")

    candidates = pool.get_candidates_for_model(model_name)
    if not candidates:
        raise HTTPException(status_code=503, detail=pool.no_candidate_detail(model_name))

    pool.total_requests += 1
    candidates = candidates[:min(len(candidates), 6)]
    gemini_payload = openai_req_to_gemini(payload)
    gemini_body_bytes = json.dumps(gemini_payload, ensure_ascii=False).encode("utf-8")

    if is_stream:
        return await openai_stream_via_native_retry(
            model_name=model_name,
            gemini_body=gemini_body_bytes,
            candidates=candidates
        )
    else:
        return await openai_nonstream_via_native_retry(
            model_name=model_name,
            gemini_body=gemini_body_bytes,
            candidates=candidates
        )


def detect_channel_label(url: str) -> str:
    if "aiplatform.googleapis.com" in url:
        m = re.search(r"/locations/([^/]+)/", url)
        if m:
            return f"Vertex-{m.group(1)}"
        return "Vertex"
    return "AIStudio"


def get_vertex_pricing_rates(
    model_name: str,
    used_ch: str,
    in_tok: int,
    now_ts: Optional[float] = None,
) -> Tuple[float, float, float]:
    """返回 Vertex AI 按百万 Tokens 的 (输入单价, 输出单价, 缓存读取单价)，含非 Global 节点 +10% 溢价"""
    m_low = (model_name or "").lower()
    is_non_global = (used_ch or "").startswith("Vertex-") and used_ch != "Vertex-global"
    region_mult = 1.1 if is_non_global else 1.0
    ts = time.time() if now_ts is None else now_ts
    is_2026_promo = time.gmtime(ts).tm_year < 2027

    if "argon" in m_low or "carbon" in m_low:
        base = (4.00, 20.00, 0.20)
    elif "neon" in m_low:
        base = (3.00, 15.00, 0.15)
    elif "hydrogen" in m_low or "helium" in m_low:
        base = (1.50, 7.50, 0.075)
    elif any(v in m_low for v in ("3.8", "3.7", "3.6")) and "flash" in m_low:
        base = (0.75, 3.75, 0.075) if is_2026_promo else (1.50, 7.50, 0.15)
    elif "lite" in m_low and any(v in m_low for v in ("3.5", "3.1", "gemini-3")):
        base = (0.25, 1.50, 0.025)
    elif "3.5" in m_low and "flash" in m_low:
        base = (1.50, 9.00, 0.15)
    elif "gemini-3" in m_low and "flash" in m_low:
        base = (0.50, 3.00, 0.05)
    elif ("3.1" in m_low or "gemini-3" in m_low) and "pro" in m_low:
        base = (2.00, 12.00, 0.20) if in_tok <= 200000 else (4.00, 18.00, 0.40)
    elif "lite" in m_low:
        return (0.10, 0.40, 0.01)
    elif "2.0" in m_low and "flash" in m_low:
        return (0.15, 0.60, 0.0375)
    elif "flash" in m_low:
        return (0.30, 2.50, 0.03)
    else:
        return (1.25, 10.00, 0.125) if in_tok <= 200000 else (2.50, 15.00, 0.25)

    return (base[0] * region_mult, base[1] * region_mult, base[2] * region_mult)


def record_usage_and_cost(
    key_item: Dict[str, Any],
    model_name: str,
    used_ch: str,
    usage: Optional[Dict[str, Any]],
    display_tag: Optional[str] = None,
):
    """根据 Google 返回的 usageMetadata 自动计算本条花费并扣减该账号的赠金账本"""
    if not usage or not isinstance(usage, dict):
        return
    in_tok = int(usage.get("promptTokenCount") or 0)
    cached_tok = int(usage.get("cachedContentTokenCount") or 0)
    out_tok = int(usage.get("candidatesTokenCount") or 0)
    think_tok = int(usage.get("thoughtsTokenCount") or 0)
    total_out = out_tok + think_tok
    if in_tok == 0 and total_out == 0:
        return

    billable_in = max(0, in_tok - cached_tok)

    if used_ch == "AIStudio":
        # 普通 AI Studio 通道走的是免费额度，不消耗 GCP 赠金
        cost_usd = 0.0
    else:
        # Vertex 赠金通道按 Google 官方分模型单价及节点地区溢价计算 (美元 / 百万 Tokens)
        in_rate, out_rate, cache_rate = get_vertex_pricing_rates(model_name, used_ch, in_tok)
        cost_usd = (billable_in * in_rate + cached_tok * cache_rate + total_out * out_rate) / 1_000_000.0

    key_item["last_cost_usd"] = round(cost_usd, 6)
    key_item["last_tokens"] = f"入{in_tok}/出{total_out}"
    old_spent = float(key_item.get("spent_usd") or 0.0)
    new_spent = round(old_spent + cost_usd, 6)
    key_item["spent_usd"] = new_spent

    cur_bal = key_item.get("balance_usd")
    if cur_bal is None:
        inferred = pool._infer_initial_balance(
            key_item.get("note", ""), key_item.get("tier", "pro"), key_item.get("channel", "vertex")
        )
        if inferred is not None:
            key_item["balance_usd"] = round(max(0.0, inferred - new_spent), 4)
    else:
        key_item["balance_usd"] = round(max(0.0, float(cur_bal) - cost_usd), 4)

    label = display_tag or model_name
    if cost_usd > 0:
        cny = cost_usd * 7.25
        key_item["last_error"] = f"OK ({label} via {used_ch}) | 本条 ${cost_usd:.4f} (≈¥{cny:.2f}) [入{in_tok}/出{total_out}]"
    else:
        key_item["last_error"] = f"OK ({label} via {used_ch}) | 本条 $0.00 (免费额度) [入{in_tok}/出{total_out}]"
    pool.save()


def extract_usage_from_stream_tail(tail_text: str) -> Optional[Dict[str, Any]]:
    """从原生流式响应末尾提取 usageMetadata"""
    if not tail_text or "usageMetadata" not in tail_text:
        return None
    try:
        matches = list(re.finditer(r'"usageMetadata"\s*:\s*\{', tail_text))
        if not matches:
            return None
        start_idx = matches[-1].end() - 1
        depth = 0
        for i in range(start_idx, len(tail_text)):
            ch = tail_text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(tail_text[start_idx:i + 1])
    except Exception:
        pass
    return None


async def build_targets_for_key(
    k: str,
    key_item: Dict[str, Any],
    model_name: str,
    action: str,
    query_str: str,
    version_prefix: str,
    raw_path: str,
    client: httpx.AsyncClient,
    max_vx_regions: Optional[int] = None,
) -> List[Tuple[str, Dict[str, str]]]:
    """根据 Key 类型与健康追踪器构建请求目标（Vertex 多区健康优先，跳过已确认 404 地区）"""
    ch = key_item.get("channel", "")
    if not ch:
        ch = "vertex" if (k.startswith("GCLI:") or k.startswith("AQ.")) else "aistudio"
    prefer_vertex = ch in ("vertex", "gcli")

    if k.startswith("GCLI:"):
        access_token, project_id = await resolve_gcli_token(k, client)
        vx_headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}
        ai_headers = {
            "Authorization": f"Bearer {access_token}",
            "x-goog-user-project": project_id,
            "Content-Type": "application/json"
        }
        if not model_name:
            ai_list_url = f"{GOOGLE_BASE_URL}/{version_prefix}/{raw_path}"
            if query_str:
                ai_list_url += f"?{query_str}"
            return [(ai_list_url, ai_headers)]

        ordered_regions = region_health.order_regions(model_name, VERTEX_REGIONS)
        if max_vx_regions is not None and max_vx_regions > 0:
            ordered_regions = ordered_regions[:max_vx_regions]

        vx_targets = []
        for loc, base_u in ordered_regions:
            u = f"{base_u}/projects/{project_id}/locations/{loc}/publishers/google/models/{model_name}:{action}"
            if query_str:
                u += f"?{query_str}"
            vx_targets.append((u, vx_headers))

        if prefer_vertex:
            return vx_targets

        ai_url = f"{GOOGLE_BASE_URL}/{version_prefix}/models/{model_name}:{action}"
        if query_str:
            ai_url += f"?{query_str}"
        # 严格通道隔离：设为 🌱 普通AIStudio通道 时不回退到 Vertex 赠金通道，防止误扣赠金
        return [(ai_url, ai_headers)]

    headers = {"Content-Type": "application/json"}
    ai_url = f"{GOOGLE_BASE_URL}/{version_prefix}/{raw_path}?key={k}"
    if query_str:
        ai_url += f"&{query_str}"

    if model_name and action:
        vx_url = f"{VERTEX_BASE_URL}/models/{model_name}:{action}?key={k}"
        if query_str:
            vx_url += f"&{query_str}"
        if prefer_vertex:
            return [(vx_url, headers), (ai_url, headers)]
        # 严格通道隔离：普通 AI Studio 通道不回退到 Vertex
        return [(ai_url, headers)]
    return [(ai_url, headers)]


async def _dispatch_upstream(
    *,
    method: str,
    model_name: str,
    action: str,
    query_str: str,
    version_prefix: str,
    raw_path: str,
    body: bytes,
    candidates: List[Dict[str, Any]],
    stream: bool,
) -> Tuple[Optional[httpx.Response], Optional[Dict[str, Any]], str, str, str, int, bytes]:
    """
    统一执行：模型级联 + Key轮询 + Vertex多区容灾(跳过404/避让429) + global 429/503 短退避重试。
    只有拿到上游 HTTP 200 才返回 ok_resp（流式模式下由调用方消费并 aclose），
    全部失败则返回真实 HTTP 状态码与错误响应体。
    """
    last_status = 503
    last_err_bytes = b'{"error": {"code": 503, "message": "All keys failed in pool"}}'
    client = get_http_client()
    can_cascade = (method == "POST") and (action in ("generateContent", "streamGenerateContent"))
    model_cascade = build_model_cascade(model_name, pool.flash_auto_fallback and can_cascade) or [model_name]
    stop_early = False
    multi_timeout = STREAM_MULTI_TIMEOUT if stream else NONSTREAM_MULTI_TIMEOUT
    single_timeout = STREAM_SINGLE_TIMEOUT if stream else NONSTREAM_SINGLE_TIMEOUT

    for m_idx, cur_model in enumerate(model_cascade):
        if stop_early:
            break
        active_candidates = candidates if m_idx == 0 else candidates[:min(len(candidates), 2)]
        if pool.free_exclude_pro and cur_model and not pool.is_pro_model(cur_model):
            active_candidates = [c for c in active_candidates if c.get("tier", "pro") != "pro"]
            if not active_candidates:
                continue
        max_vx = None if m_idx == 0 else 4
        cur_raw_path = (
            f"models/{cur_model}:{action}"
            if (cur_model and action and cur_model != model_name)
            else raw_path
        )

        for k_idx, key_item in enumerate(active_candidates):
            k = key_item["key"]
            key_item["last_used"] = time.strftime("%H:%M:%S")
            try:
                targets = await build_targets_for_key(
                    k, key_item, cur_model, action, query_str, version_prefix, cur_raw_path, client,
                    max_vx_regions=max_vx
                )
            except Exception as e:
                last_err_bytes = json.dumps({"error": {"code": 500, "message": str(e)}}, ensure_ascii=False).encode("utf-8")
                if m_idx == 0:
                    key_item["fail"] = key_item.get("fail", 0) + 1
                key_item["last_error"] = f"[{cur_model}] OAuth异常: {str(e)[:80]}"
                continue

            primary_status: Optional[int] = None
            primary_err_bytes: Optional[bytes] = None
            primary_err_text: Optional[str] = None
            has_more_models = m_idx < len(model_cascade) - 1
            has_more_keys = k_idx < len(active_candidates) - 1
            global_rate_limited = False
            global_fail_status = 429
            global_backoff_target: Optional[Tuple[str, Dict[str, str]]] = None

            async def _try_target(target_url: str, hdrs: Dict[str, str], req_timeout: httpx.Timeout):
                nonlocal primary_status, primary_err_bytes, primary_err_text
                nonlocal global_rate_limited, global_fail_status, global_backoff_target
                region_key = extract_region_key(target_url)
                resp = None
                try:
                    if stream:
                        req = client.build_request(
                            method=method,
                            url=target_url,
                            headers=hdrs,
                            content=body if method != "GET" else None,
                            timeout=req_timeout,
                        )
                        resp = await client.send(req, stream=True)
                    else:
                        resp = await client.request(
                            method=method,
                            url=target_url,
                            headers=hdrs,
                            content=body if method != "GET" else None,
                            timeout=req_timeout,
                        )
                except Exception as e:
                    if resp is not None:
                        try:
                            await resp.aclose()
                        except Exception:
                            pass
                    is_to = isinstance(e, httpx.TimeoutException)
                    region_health.mark_failure(cur_model, region_key, is_timeout=is_to)
                    if primary_err_bytes is None:
                        err_msg = f"上游超时: {e}" if is_to else str(e)
                        primary_err_bytes = json.dumps(
                            {"error": {"code": 504 if is_to else 502, "message": err_msg}},
                            ensure_ascii=False,
                        ).encode("utf-8")
                        primary_err_text = err_msg
                        if primary_status is None:
                            primary_status = 504 if is_to else 502
                    return False, None, ""

                if resp.status_code == 200:
                    region_health.mark_success(cur_model, region_key)
                    key_item["success"] = key_item.get("success", 0) + 1
                    used_ch = detect_channel_label(target_url)
                    tag = (cur_model or ("stream" if stream else "API")) if cur_model == model_name else f"{cur_model} [替补 {model_name}]"
                    key_item["last_error"] = f"OK ({tag} via {used_ch})"
                    return False, resp, used_ch

                try:
                    err_body = await resp.aread() if stream else resp.content
                finally:
                    if stream:
                        await resp.aclose()
                err_dec = err_body.decode("utf-8", "ignore")
                if should_prefer_error(primary_err_text, primary_status, resp.status_code, err_dec):
                    primary_status = resp.status_code
                    primary_err_bytes = err_body
                    primary_err_text = err_dec
                if resp.status_code in RETRYABLE_PROXY_STATUSES:
                    region_health.mark_failure(cur_model, region_key, status_code=resp.status_code)
                    if region_key and region_key.startswith("global:") and resp.status_code in (429, 503):
                        global_rate_limited = True
                        global_fail_status = resp.status_code
                        if global_backoff_target is None:
                            global_backoff_target = (target_url, hdrs)
                    return False, None, ""
                return True, None, ""

            for t_idx, (target_url, hdrs) in enumerate(targets):
                region_key = extract_region_key(target_url)
                if region_key and region_key.startswith("global:") and global_rate_limited:
                    # global:v1beta1 与 global:v1 共享同一 global DSQ 配额，不再 0 延迟连续撞击
                    region_health.mark_failure(cur_model, region_key, status_code=global_fail_status)
                    continue
                has_more_attempts = (t_idx < len(targets) - 1) or has_more_keys or has_more_models
                req_timeout = multi_timeout if has_more_attempts else single_timeout
                should_stop, ok_resp, used_ch = await _try_target(target_url, hdrs, req_timeout)
                if ok_resp is not None:
                    tag = (cur_model or ("stream" if stream else "API")) if cur_model == model_name else f"{cur_model} [替补 {model_name}]"
                    return ok_resp, key_item, cur_model, tag, used_ch, 200, b""
                if should_stop:
                    stop_early = True
                    break

            if (
                not stop_early
                and global_backoff_target is not None
                and not region_health.has_healthy_non_global(cur_model, VERTEX_REGIONS)
            ):
                g_url, g_hdrs = global_backoff_target
                backoff_delays = (2.0, 4.0)
                for b_idx, delay in enumerate(backoff_delays):
                    await asyncio.sleep(delay)
                    has_more_after = (b_idx < len(backoff_delays) - 1) or has_more_keys or has_more_models
                    req_timeout = multi_timeout if has_more_after else single_timeout
                    should_stop, ok_resp, used_ch = await _try_target(g_url, g_hdrs, req_timeout)
                    if ok_resp is not None:
                        tag = (cur_model or ("stream" if stream else "API")) if cur_model == model_name else f"{cur_model} [替补 {model_name}]"
                        return ok_resp, key_item, cur_model, tag, used_ch, 200, b""
                    if should_stop:
                        stop_early = True
                        break

            if primary_status:
                last_status = primary_status
            if primary_err_bytes:
                last_err_bytes = primary_err_bytes
            if m_idx == 0:
                key_item["fail"] = key_item.get("fail", 0) + 1
            key_item["last_error"] = f"[{cur_model}] HTTP {last_status}: {last_err_bytes.decode('utf-8', 'ignore')[:100]}"
            if stop_early:
                break

    return None, None, model_name, model_name, "", last_status, last_err_bytes


async def openai_nonstream_via_native_retry(
    model_name: str,
    gemini_body: bytes,
    candidates: List[Dict[str, Any]]
):
    ok_resp, key_item, cur_model, tag, used_ch, last_status, last_err_bytes = await _dispatch_upstream(
        method="POST",
        model_name=model_name,
        action="generateContent",
        query_str="",
        version_prefix="v1beta",
        raw_path=f"models/{model_name}:generateContent",
        body=gemini_body,
        candidates=candidates,
        stream=False,
    )
    if ok_resp is not None and key_item is not None:
        g_json = ok_resp.json()
        record_usage_and_cost(key_item, cur_model, used_ch, g_json.get("usageMetadata"), display_tag=tag)
        if not g_json.get("usageMetadata") and cur_model != model_name:
            pool.save()
        openai_resp = gemini_resp_to_openai(g_json, cur_model)
        return JSONResponse(content=openai_resp, status_code=200)

    last_err_text = last_err_bytes.decode("utf-8", "ignore")
    return JSONResponse(status_code=last_status, content={"error": {"message": last_err_text}})


async def openai_stream_via_native_retry(
    model_name: str,
    gemini_body: bytes,
    candidates: List[Dict[str, Any]]
):
    ok_resp, key_item, cur_model, tag, used_ch, last_status, last_err_bytes = await _dispatch_upstream(
        method="POST",
        model_name=model_name,
        action="streamGenerateContent",
        query_str="alt=sse",
        version_prefix="v1beta",
        raw_path=f"models/{model_name}:streamGenerateContent",
        body=gemini_body,
        candidates=candidates,
        stream=True,
    )
    if ok_resp is None or key_item is None:
        last_err_text = last_err_bytes.decode("utf-8", "ignore")
        return JSONResponse(status_code=last_status, content={"error": {"message": last_err_text}})

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    async def _sse_gen():
        last_usage = None
        recorded = False
        try:
            async for line in ok_resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    g_chunk = json.loads(data_str)
                    if "usageMetadata" in g_chunk:
                        last_usage = g_chunk["usageMetadata"]
                    cands = g_chunk.get("candidates", [])
                    if cands:
                        parts = cands[0].get("content", {}).get("parts", [])
                        text_piece = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
                        if text_piece:
                            oai_chunk = {
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": cur_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": text_piece},
                                    "finish_reason": None
                                }]
                            }
                            yield f"data: {json.dumps(oai_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                except Exception:
                    continue
            if last_usage:
                record_usage_and_cost(key_item, cur_model, used_ch, last_usage, display_tag=tag)
                recorded = True
            elif cur_model != model_name:
                pool.save()
            done_chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": cur_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            }
            yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8")
        finally:
            if not recorded and last_usage:
                record_usage_and_cost(key_item, cur_model, used_ch, last_usage, display_tag=tag)
            await ok_resp.aclose()

    return StreamingResponse(_sse_gen(), status_code=200, media_type="text/event-stream")


# ==================== 2. Google AI Studio 原生接口 (/v1beta/... & /v1/...) ====================
@app.api_route("/v1beta/{path:path}", methods=["GET", "POST"])
@app.api_route("/v1/{path:path}", methods=["GET", "POST"])
async def google_native_proxy(path: str, request: Request):
    check_client_auth(request)
    m_match = re.search(r"models/([^/:]+)(?::(.+))?", path)
    model_name = m_match.group(1) if m_match else ""
    action = m_match.group(2) if (m_match and m_match.group(2)) else ""

    if path.rstrip("/") == "models" and request.method == "GET":
        return {"models": await fetch_merged_gemini_models()}

    candidates = pool.get_candidates_for_model(model_name)
    if not candidates:
        raise HTTPException(status_code=503, detail=pool.no_candidate_detail(model_name))

    pool.total_requests += 1
    raw_body = await request.body()
    body = ensure_vertex_role(raw_body)
    version_prefix = "v1beta" if request.url.path.startswith("/v1beta") else "v1"

    query_items = [(k, v) for k, v in request.query_params.multi_items() if k.lower() != "key"]
    query_str = "&".join([f"{k}={v}" for k, v in query_items])

    is_stream = "streamGenerateContent" in path or request.query_params.get("alt") == "sse"
    candidates = candidates[:min(len(candidates), 6)]

    if is_stream:
        media_type = "text/event-stream" if request.query_params.get("alt") == "sse" else "application/json"
        return await stream_with_retry(
            method=request.method,
            model_name=model_name,
            action=action,
            query_str=query_str,
            version_prefix=version_prefix,
            raw_path=path,
            body=body,
            candidates=candidates,
            media_type=media_type,
        )
    else:
        return await request_with_retry(
            method=request.method,
            model_name=model_name,
            action=action,
            query_str=query_str,
            version_prefix=version_prefix,
            raw_path=path,
            body=body,
            candidates=candidates
        )


async def request_with_retry(
    method: str,
    model_name: str,
    action: str,
    query_str: str,
    version_prefix: str,
    raw_path: str,
    body: bytes,
    candidates: List[Dict[str, Any]]
):
    ok_resp, key_item, cur_model, tag, used_ch, last_status, last_content = await _dispatch_upstream(
        method=method,
        model_name=model_name,
        action=action,
        query_str=query_str,
        version_prefix=version_prefix,
        raw_path=raw_path,
        body=body,
        candidates=candidates,
        stream=False,
    )
    if ok_resp is not None and key_item is not None:
        if cur_model and method == "POST":
            try:
                g_json = ok_resp.json()
                record_usage_and_cost(key_item, cur_model, used_ch, g_json.get("usageMetadata"), display_tag=tag)
                if not g_json.get("usageMetadata") and cur_model != model_name:
                    pool.save()
            except Exception:
                pass
        return Response(content=ok_resp.content, status_code=200, media_type="application/json")

    return Response(content=last_content, status_code=last_status, media_type="application/json")


async def stream_with_retry(
    method: str,
    model_name: str,
    action: str,
    query_str: str,
    version_prefix: str,
    raw_path: str,
    body: bytes,
    candidates: List[Dict[str, Any]],
    media_type: str = "text/event-stream",
):
    ok_resp, key_item, cur_model, tag, used_ch, last_status, last_err_bytes = await _dispatch_upstream(
        method=method,
        model_name=model_name,
        action=action,
        query_str=query_str,
        version_prefix=version_prefix,
        raw_path=raw_path,
        body=body,
        candidates=candidates,
        stream=True,
    )
    if ok_resp is None or key_item is None:
        return Response(content=last_err_bytes, status_code=last_status, media_type="application/json")

    async def _raw_gen():
        tail_buf = ""
        recorded = False
        try:
            async for chunk in ok_resp.aiter_bytes():
                yield chunk
                try:
                    tail_buf = (tail_buf + chunk.decode("utf-8", "ignore"))[-6000:]
                except Exception:
                    pass
            if cur_model:
                usage = extract_usage_from_stream_tail(tail_buf)
                if usage:
                    record_usage_and_cost(key_item, cur_model, used_ch, usage, display_tag=tag)
                    recorded = True
                elif cur_model != model_name:
                    pool.save()
        finally:
            if cur_model and not recorded and tail_buf:
                usage = extract_usage_from_stream_tail(tail_buf)
                if usage:
                    record_usage_and_cost(key_item, cur_model, used_ch, usage, display_tag=tag)
            await ok_resp.aclose()

    return StreamingResponse(_raw_gen(), status_code=200, media_type=media_type)


GCLOUD_CLIENT_ID = "764086051850-6qr4p6gpi6hn506pt8ejuq83di341hur.apps.googleusercontent.com"
GCLOUD_CLIENT_SECRET = "d-FL95Q19q7MQmFpd7hHD0Ty"
GCLOUD_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
_oauth_pkce_store: Dict[str, str] = {}


@app.get("/api/admin/oauth/url", dependencies=[Depends(verify_admin)])
async def admin_get_oauth_url():
    import hashlib
    import secrets
    from urllib.parse import urlencode
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    state = secrets.token_urlsafe(16)
    _oauth_pkce_store["latest"] = verifier
    _oauth_pkce_store[state] = verifier
    params = {
        "response_type": "code",
        "client_id": GCLOUD_CLIENT_ID,
        "redirect_uri": GCLOUD_REDIRECT_URI,
        "scope": "openid https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/sqlservice.login",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    return {"url": "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)}


@app.post("/api/admin/oauth/exchange", dependencies=[Depends(verify_admin)])
async def admin_exchange_oauth(data: Dict[str, str]):
    from urllib.parse import urlparse, parse_qs
    raw_code = data.get("code", "").strip()
    note_input = data.get("note", "").strip()
    prefer_mode = data.get("mode", "auto").strip()  # vertex / aistudio / auto
    if not raw_code:
        raise HTTPException(status_code=400, detail="请粘贴授权码或完整回调链接")

    state = ""
    if "code=" in raw_code:
        parsed = urlparse(raw_code)
        qs = parse_qs(parsed.query)
        code = qs.get("code", [raw_code])[0]
        state = qs.get("state", [""])[0]
    else:
        code = raw_code

    verifier = _oauth_pkce_store.get(state) or _oauth_pkce_store.get("latest") or ""

    async with httpx.AsyncClient(timeout=40.0) as client:
        tok_payload = {
            "client_id": GCLOUD_CLIENT_ID,
            "client_secret": GCLOUD_CLIENT_SECRET,
            "code": code,
            "redirect_uri": GCLOUD_REDIRECT_URI,
            "grant_type": "authorization_code",
        }
        if verifier:
            tok_payload["code_verifier"] = verifier

        r_tok = await client.post("https://oauth2.googleapis.com/token", data=tok_payload)
        if r_tok.status_code != 200:
            raise HTTPException(status_code=400, detail=f"换取 Token 失败: {r_tok.text[:150]}")
        tok = r_tok.json()
        access_token = tok.get("access_token", "")
        refresh_token = tok.get("refresh_token", "")
        if not refresh_token:
            raise HTTPException(status_code=400, detail="未获取到 refresh_token，请重新点击第1步链接并确保勾选全部权限")

        headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}

        # 获取谷歌邮箱用于自动备注
        email = ""
        try:
            r_info = await client.get("https://www.googleapis.com/oauth2/v2/userinfo", headers=headers)
            if r_info.status_code == 200:
                email = r_info.json().get("email", "")
        except Exception:
            pass

        # 1. 自动扫描该账号下所有活跃的 Google Cloud 项目
        r_proj = await client.get(
            "https://cloudresourcemanager.googleapis.com/v1/projects?filter=lifecycleState:ACTIVE",
            headers=headers
        )
        projects = []
        if r_proj.status_code == 200:
            projects = r_proj.json().get("projects", [])

        if not projects:
            raise HTTPException(
                status_code=400,
                detail="该账号下还没有任何 Google Cloud 项目！请先在 Google AI Studio 或 Cloud Console 点一下创建项目。"
            )

        # 2. 自动为项目开启 Vertex AI API 与 Generative Language API (普通 AI Studio)
        chosen_pid = projects[0].get("projectId", "")
        test_body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "generationConfig": {"maxOutputTokens": 1}}
        working_model = ""
        chosen_channel = "vertex"
        chosen_tier = "pro"

        for p in projects[:5]:
            pid = p.get("projectId", "")
            if not pid:
                continue
            for svc in ["aiplatform.googleapis.com", "generativelanguage.googleapis.com"]:
                try:
                    await client.post(
                        f"https://serviceusage.googleapis.com/v1/projects/{pid}/services/{svc}:enable",
                        headers=headers,
                        json={}
                    )
                except Exception:
                    pass

            # 如果用户指定不想用赠金 (aistudio 普通模式)，优先测普通 AI Studio 通道
            if prefer_mode == "aistudio":
                ai_hdrs = {**headers, "x-goog-user-project": pid}
                for m in ["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash"]:
                    r_a = await client.post(f"{GOOGLE_BASE_URL}/v1beta/models/{m}:generateContent", headers=ai_hdrs, json=test_body)
                    if r_a.status_code == 200:
                        chosen_pid = pid
                        working_model = m
                        chosen_channel = "aistudio"
                        chosen_tier = "free"
                        break
                if working_model:
                    break

            # 测 Vertex 赠金通道
            for m in ["gemini-3.1-pro-preview", "gemini-2.5-pro", "gemini-3.8-flash", "gemini-2.5-flash"]:
                v_url = f"https://aiplatform.googleapis.com/v1/projects/{pid}/locations/global/publishers/google/models/{m}:generateContent"
                r_test = await client.post(v_url, headers=headers, json=test_body)
                if r_test.status_code == 200:
                    chosen_pid = pid
                    working_model = m
                    chosen_channel = "vertex"
                    chosen_tier = "pro" if "pro" in m else "free"
                    break
            if working_model:
                break

            # 如果 Vertex 没开通计费 (纯免费小号)，自动回退测试普通 AI Studio 免费通道！
            ai_hdrs = {**headers, "x-goog-user-project": pid}
            for m in ["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash"]:
                r_a = await client.post(f"{GOOGLE_BASE_URL}/v1beta/models/{m}:generateContent", headers=ai_hdrs, json=test_body)
                if r_a.status_code == 200:
                    chosen_pid = pid
                    working_model = m
                    chosen_channel = "aistudio"
                    chosen_tier = "free"
                    break
            if working_model:
                break

        if prefer_mode in ("vertex", "aistudio"):
            chosen_channel = prefer_mode
            if prefer_mode == "aistudio" and not working_model:
                chosen_tier = "free"

        cred_obj = {
            "client_id": GCLOUD_CLIENT_ID,
            "client_secret": GCLOUD_CLIENT_SECRET,
            "refresh_token": refresh_token,
            "type": "authorized_user",
            "project_id": chosen_pid,
        }
        gcli_key = "GCLI:" + base64.urlsafe_b64encode(json.dumps(cred_obj).encode("utf-8")).decode("utf-8")
        final_note = note_input or (f"{email} ({chosen_pid})" if email else f"Google授权号 ({chosen_pid})")
        ch_label = "🏛️Vertex赠金通道" if chosen_channel == "vertex" else "🌱普通AIStudio通道"

        existing = next((item for item in pool.keys if item["key"] == gcli_key), None)
        if not existing:
            bal_init = pool._infer_initial_balance(final_note, chosen_tier, chosen_channel)
            pool.keys.append({
                "key": gcli_key,
                "tier": chosen_tier,
                "channel": chosen_channel,
                "note": final_note,
                "enabled": True,
                "success": 1 if working_model else 0,
                "fail": 0,
                "last_error": f"✅ 已绑定 {ch_label} ({working_model or chosen_pid})",
                "last_used": time.strftime("%H:%M:%S"),
                "balance_usd": bal_init,
                "spent_usd": 0.0,
                "last_cost_usd": 0.0,
                "last_tokens": ""
            })
        else:
            existing["note"] = final_note
            existing["channel"] = chosen_channel
            existing["tier"] = chosen_tier
            existing["enabled"] = True
            existing["last_error"] = f"✅ 已绑定 {ch_label} ({working_model or chosen_pid})"
        pool.save()

        return {
            "ok": True,
            "msg": f"🎉 登录并绑定成功！项目【{chosen_pid}】已设为【{ch_label}】（你随时可以在下方列表里点击通道标签手动切换是否消耗赠金）！"
        }


# ==================== 3. 可视化中文管理面板 ====================
INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>酒馆 Gemini 智能分池轮询反代面板</title>
<style>
  :root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8; --primary: #3b82f6; --success: #10b981; --danger: #ef4444; --gold: #f59e0b; }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 20px; }
  .container { max-width: 1080px; margin: 0 auto; }
  .card { background: var(--card); border-radius: 12px; padding: 20px; margin-bottom: 20px; border: 1px solid #334155; }
  h1, h2, h3 { margin-top: 0; }
  input, textarea, select { width: 100%; background: #0f172a; border: 1px solid #334155; color: var(--text); padding: 10px 12px; border-radius: 8px; margin-bottom: 12px; max-width: 100%; }
  button { background: var(--primary); color: white; border: none; padding: 9px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; white-space: nowrap; }
  button:hover { opacity: 0.9; }
  button.danger { background: var(--danger); }
  button.secondary { background: #475569; }
  button.gold { background: #d97706; }
  .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }
  th, td { text-align: left; padding: 10px; border-bottom: 1px solid #334155; vertical-align: middle; }
  th { white-space: nowrap; color: #cbd5e1; }
  .badge { padding: 4px 10px; border-radius: 99px; font-size: 12px; font-weight: 600; display: inline-block; white-space: nowrap; }
  .badge.ok { background: rgba(16,185,129,0.2); color: #34d399; }
  .badge.off { background: rgba(239,68,68,0.2); color: #f87171; }
  .badge.pro { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); cursor: pointer; }
  .badge.free { background: rgba(56,189,248,0.2); color: #38bdf8; border: 1px solid rgba(56,189,248,0.4); cursor: pointer; }
  .badge.vx { background: rgba(168,85,247,0.2); color: #c084fc; border: 1px solid rgba(168,85,247,0.4); cursor: pointer; }
  .badge.ai { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.4); cursor: pointer; }
  .code-box { background: #090d16; padding: 10px 14px; border-radius: 8px; font-family: monospace; color: #38bdf8; word-break: break-all; margin: 6px 0; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .stat { background: #0f172a; padding: 14px; border-radius: 8px; border: 1px solid #334155; }
  .stat-val { font-size: 20px; font-weight: bold; color: #60a5fa; margin-top: 4px; }
  .form-two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .act-btns { display: flex; gap: 6px; align-items: center; }
  .drop-zone { border: 2px dashed #475569; background: #0f172a; border-radius: 12px; padding: 22px 16px; text-align: center; cursor: pointer; transition: border-color 0.2s, background 0.2s; margin-bottom: 10px; }
  .drop-zone:hover, .drop-zone.dragover { border-color: #38bdf8; background: rgba(56,189,248,0.12); }
  .import-log { background: #090d16; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; margin-top: 10px; font-size: 13px; line-height: 1.6; max-height: 220px; overflow-y: auto; }
  .drag-handle { cursor: grab; color: #94a3b8; user-select: none; font-size: 16px; line-height: 1; padding: 2px 4px; }
  .drag-handle:active { cursor: grabbing; }
  .order-cell { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
  .sort-btns { display: inline-flex; gap: 4px; align-items: center; }
  .sort-btn { background: #334155; color: #e2e8f0; border: none; border-radius: 6px; padding: 2px 6px; font-size: 12px; cursor: pointer; line-height: 1.2; }
  .sort-btn:disabled { opacity: 0.3; cursor: not-allowed; }
  tr.key-row.dragging { opacity: 0.45; }
  tr.key-row.drag-over-top { box-shadow: inset 0 3px 0 0 #38bdf8; }
  tr.key-row.drag-over-bottom { box-shadow: inset 0 -3px 0 0 #38bdf8; }

  /* 手机端自适应卡片布局，告别竖排挤成一团 */
  @media (max-width: 768px) {
    body { padding: 10px; }
    .card { padding: 14px; margin-bottom: 14px; }
    h2 { font-size: 18px; }
    h3 { font-size: 15px; }
    .grid { grid-template-columns: 1fr 1fr; gap: 8px; }
    .stat { padding: 10px; }
    .stat-val { font-size: 17px; }
    .form-two-col { grid-template-columns: 1fr; gap: 0; }
    button { white-space: normal; line-height: 1.3; }
    .sort-btn { padding: 4px 8px; flex: 0 0 auto; }
    table, thead, tbody, th, td, tr { display: block; }
    thead tr { display: none; }
    tbody tr {
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 10px;
      padding: 12px;
      margin-bottom: 12px;
    }
    tbody td {
      border-bottom: 1px solid rgba(51,65,85,0.5);
      padding: 7px 4px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      text-align: right;
      word-break: break-word;
    }
    tbody td:last-child { border-bottom: none; padding-top: 10px; }
    tbody td::before {
      content: attr(data-label);
      font-weight: 600;
      color: #94a3b8;
      font-size: 12px;
      white-space: nowrap;
      text-align: left;
      flex-shrink: 0;
    }
    .act-btns { width: 100%; justify-content: flex-end; flex-wrap: wrap; }
    .act-btns button { white-space: nowrap; flex: 1; text-align: center; padding: 7px 10px !important; }
  }
</style>
</head>
<body>
<div class="container">
  <div id="loginView" class="card" style="max-width:420px;margin:80px auto;">
    <h2>🔐 登录反代管理面板</h2>
    <p style="color:var(--muted);font-size:14px;">默认初始密码为 <code>123456</code>（强烈建议在 Render 环境变量 <code>ADMIN_PASSWORD</code> 修改为你自己的密码）</p>
    <input type="password" id="pwdInput" placeholder="请输入管理密码..." onkeydown="if(event.key==='Enter')doLogin()">
    <button onclick="doLogin()" style="width:100%;">进入面板</button>
  </div>

  <div id="mainView" style="display:none;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;flex-wrap:wrap;gap:10px;">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <h2 style="margin:0;">🍷 酒馆 (SillyTavern) Gemini 智能分池反代中心</h2>
        <span id="appVersionBadge" class="badge free" style="cursor:default;">v-</span>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="secondary" onclick="checkForUpdates(true)">🔍 检查更新</button>
        <button class="gold" onclick="changePassword()">🔑 修改密码</button>
        <button class="secondary" onclick="logout()">退出登录</button>
      </div>
    </div>

    <div id="updateBanner" class="card" style="display:none;border:1px solid #f59e0b;background:#1c1917;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <h3 id="updateTitle" style="margin:0;color:#fbbf24;">🆕 发现新版本！</h3>
        <button class="secondary" style="padding:5px 10px;font-size:12px;" onclick="dismissUpdateBanner()">暂不更新（本次忽略）</button>
      </div>
      <p style="margin:8px 0 4px;font-size:13px;color:#cbd5e1;"><b>本次更新内容：</b></p>
      <ul id="updateChangesList" style="margin:4px 0 10px 18px;padding:0;font-size:13px;color:#e2e8f0;line-height:1.6;"></ul>
      <div style="font-size:12px;color:#94a3b8;line-height:1.6;margin-bottom:10px;">
        💡 当前已关闭自动更新，不会未经允许重启你的服务。<br>
        • 如需更新：先确认已把 <code>PRO_API_KEYS</code> / <code>FREE_API_KEYS</code> / <code>KEEP_ALIVE_URL</code>（可填 <code>auto</code>）保存到 Render 环境变量，若你是 Fork 的仓库先点 GitHub <code>Sync fork</code>，再去 Render 后台点 <b>Manual Deploy -&gt; Deploy latest commit</b> 即可。
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <a id="updateRepoLink" href="https://github.com/xueyingsihua/aistudioapi" target="_blank" rel="noopener" style="display:inline-block;background:#d97706;color:#fff;padding:7px 14px;border-radius:8px;text-decoration:none;font-weight:600;font-size:13px;">🔗 前往 GitHub 查看更新</a>
      </div>
    </div>

    <div class="grid">
      <div class="stat"><div>💎 赠金/Pro池 (可用Pro)</div><div class="stat-val" style="color:#fbbf24" id="statPro">0</div></div>
      <div class="stat"><div>⚡ 免费/Flash池 (仅Flash)</div><div class="stat-val" style="color:#38bdf8" id="statFree">0</div></div>
      <div class="stat"><div>💰 剩余赠金 / 累计账单</div><div class="stat-val" style="color:#34d399;font-size:16px;" id="statCost">$0.00</div></div>
      <div class="stat"><div>📊 累计请求 / 保活</div><div class="stat-val" style="font-size:15px;" id="statReqs">0</div><div style="font-size:12px;color:#94a3b8;margin-top:2px;" id="statPing">-</div></div>
    </div>

    <div class="card">
      <h3>📌 酒馆 (SillyTavern) 填写指南（两种模式均已 100% 兼容 <code>GCLI:</code> / <code>AQ.</code> / <code>AIza</code> 密钥 & 强制密码保护）</h3>
      <p style="margin:4px 0;color:var(--muted);font-size:14px;">1. <b>Google AI Studio 原生模式（强烈推荐，支持全部原生参数与思考链）</b>：在酒馆选 <code>Chat Completion</code> -> <code>Google AI Studio</code>，反向代理地址 (Reverse Proxy) 填：</p>
      <div class="code-box" id="googleUrl"></div>
      <p style="margin:8px 0 4px;color:var(--muted);font-size:14px;">2. <b>OpenAI 兼容模式（底层已内置原生转换器，<code>GCLI:</code> 与 <code>AQ.</code> 密钥绝不报 401）</b>：在酒馆选 <code>Custom (OpenAI-compatible)</code>，API Endpoint 填：</p>
      <div class="code-box" id="openaiUrl"></div>
      <p style="margin:6px 0 0;color:#fbbf24;font-size:13px;">🔒 <b>安全锁已开启</b>：酒馆里的 <b>反向代理密码 / API Key</b> 必须填你的<b>面板管理密码</b>，不填或填错会被直接拦截，防止别人偷刷你的赠金！</p>
    </div>

    <div class="card" style="border: 1px solid rgba(245,158,11,0.5);">
      <h3>🌐 方式一：Google 账号网页一键授权登录（赠金大号 & 免费小号通用，全自动查项目 ID！）</h3>
      <p style="margin:4px 0 12px;color:var(--muted);font-size:13px;">
        无需开黑框！支持<b>40刀/300刀赠金号</b>（直接走 Vertex 花赠金，全系列 Pro/Flash 通吃），也支持<b>纯免费小号</b>（自动走普通 AI Studio 免费通道）。绑定后还可在下方列表随时一键切换是否用赠金！
      </p>
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px;">
        <button class="gold" onclick="startGoogleOAuth()" style="flex:1;min-width:220px;">1️⃣ 第一步：点击打开 Google 登录授权页（勾选“全选”并继续）</button>
        <select id="oauthModeSelect" style="flex:1;min-width:220px;margin:0;">
          <option value="auto">🤖 自动检测（有赠金走Vertex，免费小号走普通通道）</option>
          <option value="vertex">🏛️ 强制走 Vertex 赠金通道（花 GCP 赠金，支持 Pro）</option>
          <option value="aistudio">🌱 强制走普通 AI Studio 通道（不用赠金，走免费额度）</option>
        </select>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <input type="text" id="oauthCodeInput" placeholder="2️⃣ 第二步：把谷歌页面最后给你的授权码 (4/0A...) 粘贴到这里" style="margin:0;flex:2;min-width:220px;">
        <input type="text" id="oauthNoteInput" placeholder="备注（选填，留空自动填谷歌邮箱）" style="margin:0;flex:1;min-width:160px;">
        <button id="oauthBtn" onclick="submitGoogleOAuth()" style="background:#10b981;flex:1;min-width:180px;">3️⃣ 一键自动查项目 & 入池</button>
      </div>
    </div>

    <div class="card" style="border: 1px solid rgba(56,189,248,0.45);">
      <h3>📁 方式二：上传 / 拖拽 JSON 凭证文件（支持 GCP 服务账号 <code>service_account.json</code> & OAuth JSON，可一次拖多个！）</h3>
      <p style="margin:4px 0 12px;color:var(--muted);font-size:13px;">
        支持直接拖入或点击选择从 Google Cloud 下载的服务账号私钥 <code>.json</code>、OAuth/ADC <code>.json</code> 或本面板 <code>config_data.json</code> 备份，自动转为 <code>GCLI:</code> 凭证并入池（支持 Render 环境变量备份导出）。
      </p>
      <div class="form-two-col">
        <div>
          <label style="font-size:13px;color:var(--muted);display:block;margin-bottom:4px;">默认调用通道 / 测活策略：</label>
          <select id="jsonModeSelect">
            <option value="auto">🤖 自动检测（优先 Vertex 赠金通道，不行再测普通通道）</option>
            <option value="vertex">🏛️ 强制走 Vertex 赠金通道（花 GCP 赠金，支持 Pro）</option>
            <option value="aistudio">🌱 强制走普通 AI Studio 通道（不用赠金，走免费额度）</option>
          </select>
        </div>
        <div>
          <label style="font-size:13px;color:var(--muted);display:block;margin-bottom:4px;">备注前缀（选填，留空自动填项目 ID / 邮箱）：</label>
          <input type="text" id="jsonNoteInput" placeholder="例如：300刀服务账号 / 朋友送的号">
        </div>
      </div>
      <input type="file" id="jsonFileInput" accept=".json,application/json" multiple style="display:none;">
      <div id="jsonDropZone" class="drop-zone">
        <div style="font-size:26px;margin-bottom:6px;">📂</div>
        <div style="font-weight:600;color:#e2e8f0;">把 <code>.json</code> 凭证文件拖到这里，或点击此处选择文件</div>
        <div style="font-size:12px;color:var(--muted);margin-top:4px;">支持同时上传多个 .json 文件（单文件 ≤ 2MB）</div>
      </div>
      <label style="display:flex;align-items:flex-start;gap:8px;font-size:13px;color:#cbd5e1;cursor:pointer;margin-top:4px;">
        <input type="checkbox" id="jsonAutoTest" checked style="width:auto;margin:3px 0 0 0;">
        <span>⚡ 导入后自动测活并识别可用通道（推荐）</span>
      </label>
      <div id="jsonImportStatus" class="import-log" style="display:none;"></div>
    </div>

    <div class="card">
      <h3>➕ 方式三：批量粘贴 API Key / 原始 JSON 文本（支持直接贴 JSON 内容、<code>GCLI:</code>、<code>AQ.</code> 与 <code>AIza</code>）</h3>
      <div class="form-two-col">
        <div>
          <label style="font-size:13px;color:var(--muted);display:block;margin-bottom:4px;">选择账号层级分组：</label>
          <select id="newTier">
            <option value="pro">💎 赠金 / 付费层级（支持 Pro + Flash 全模型）</option>
            <option value="free">⚡ 免费层级（仅支持 Flash 模型，优先消耗）</option>
          </select>
        </div>
        <div>
          <label style="font-size:13px;color:var(--muted);display:block;margin-bottom:4px;">备注标签（选填，也可在Key后加 #备注）：</label>
          <input type="text" id="newNote" placeholder="例如：大号赠金300刀 / 小号免费">
        </div>
      </div>
      <textarea id="newKeys" rows="3" placeholder="一行一个 API Key，也可直接整段粘贴 service_account.json 内容，例如：&#10;GCLI:eyJxxxxxxxxxxxxxx#40刀赠金号&#10;AIzaSyxxxxxxxxxxxxxxx#免费小号"></textarea>
      <button onclick="addKeys()">添加到轮询池</button>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <h3>🔑 当前 Key 轮询池（支持拖拽或点 ⬆️/⬇️ 排序，点击「层级」或「调用通道」标签随时切换！）</h3>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button onclick="testAllKeys()">⚡ 一键测活 & 自动分池</button>
          <button class="gold" onclick="showExportModal()">📋 一键复制 Render 环境变量 (防重启丢失)</button>
          <button class="secondary" onclick="loadStatus()">🔄 刷新</button>
        </div>
      </div>
      <div id="exportBox" style="display:none;margin-top:12px;background:#090d16;padding:14px;border-radius:8px;border:1px solid #f59e0b;">
        <div style="font-size:13px;color:#fbbf24;margin-bottom:6px;">📦 <b>懒人一键导入（推荐，连变量名都不用手打！）：</b></div>
        <div style="font-size:12px;color:var(--muted);line-height:1.6;">
          复制下方整段内容 -> 去 Render 的 <b>Environment</b> 页面点 <b><code>Add from .env</code></b> 粘贴并点确认，即可一次性自动建好全部变量！<br>
          <span style="color:#94a3b8;">（值已自动加双引号保护 <code>#</code> 备注不被截断；如需永久开启保活，可先在下方保存保活后再复制，或把 <code>KEEP_ALIVE_URL</code> 引号内改为 <code>auto</code>）</span>
        </div>
        <textarea id="exportDotEnvVal" rows="4" readonly style="margin:8px 0;font-family:monospace;font-size:12px;line-height:1.5;"></textarea>
        <div style="margin-bottom:12px;">
          <button class="gold" style="padding:7px 14px;" onclick="copyText('exportDotEnvVal', '已复制完整 .env 备份块！去 Render 的 Environment 页面点「Add from .env」粘贴并点 Add Variables 即可一次性建好全部变量！')">📦 一键复制完整 .env 备份块 (给 Render Add from .env 用)</button>
        </div>
        <details style="border-top:1px solid #1e293b;padding-top:10px;">
          <summary style="font-size:12px;color:#94a3b8;cursor:pointer;margin-bottom:8px;">🔽 或者单条分别复制（老方法）</summary>
          <div style="font-size:12px;color:var(--muted);">环境变量名 <code>PRO_API_KEYS</code> 的值（点右侧按钮复制）：</div>
          <div style="display:flex;gap:8px;align-items:center;margin-bottom:8px;">
            <input type="text" id="exportProVal" readonly style="margin:0;font-family:monospace;font-size:12px;">
            <button class="secondary" style="white-space:nowrap;padding:7px 12px;" onclick="copyText('exportProVal')">复制 PRO_API_KEYS</button>
          </div>
          <div style="font-size:12px;color:var(--muted);">环境变量名 <code>FREE_API_KEYS</code> 的值（点右侧按钮复制）：</div>
          <div style="display:flex;gap:8px;align-items:center;margin-bottom:8px;">
            <input type="text" id="exportFreeVal" readonly style="margin:0;font-family:monospace;font-size:12px;">
            <button class="secondary" style="white-space:nowrap;padding:7px 12px;" onclick="copyText('exportFreeVal')">复制 FREE_API_KEYS</button>
          </div>
          <div style="font-size:12px;color:var(--muted);">环境变量名 <code>KEEP_ALIVE_URL</code> 的值（防更新/重启丢保活，填当前网址或 <code>auto</code>）：</div>
          <div style="display:flex;gap:8px;align-items:center;">
            <input type="text" id="exportKeepAliveVal" readonly style="margin:0;font-family:monospace;font-size:12px;">
            <button class="secondary" style="white-space:nowrap;padding:7px 12px;" onclick="copyText('exportKeepAliveVal')">复制 KEEP_ALIVE_URL</button>
          </div>
        </details>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>序号 / 排序</th><th>API Key</th><th>层级分组 (点击切换)</th><th>调用通道 (点击切换)</th><th>💰 赠金余额 / 单条账单 (点击校准)</th><th>备注</th><th>状态</th><th>成功/失败</th><th>最近状态 / 报错</th><th>操作</th></tr>
          </thead>
          <tbody id="keyTable"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h3>🌍 多区容灾与 Flash 接力设置</h3>
      <p style="color:var(--muted);font-size:14px;">每次请求会自动按健康状态轮询 Vertex 多区机房：遇 404 不支持机房将屏蔽 30 分钟；遇 429/503/超时则短暂冷却避让，仅剩 global 节点时自动短退避重试。</p>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin:10px 0;">
        <span id="regionHealthText" style="font-size:14px;color:var(--muted);">正在读取区域健康状态...</span>
        <button onclick="resetRegionCooldowns()" style="margin:0;width:auto;">🧹 清除区域冷却</button>
      </div>
      <label style="display:flex;align-items:flex-start;gap:8px;font-size:14px;cursor:pointer;margin-top:8px;">
        <input type="checkbox" id="flashFallbackToggle" onchange="toggleFlashFallback()" style="width:auto;margin:3px 0 0 0;">
        <span>⚡ 开启 Flash 高峰自动接力（当 gemini-helium / 4-hydrogen / 3.8 / 3.7 / 3.6 等轻量主力全池 503/429 时，自动顺延同系可用模型，不影响 Pro / Argon / Carbon / Neon）</span>
      </label>
      <label style="display:flex;align-items:flex-start;gap:8px;font-size:14px;cursor:pointer;margin-top:8px;">
        <input type="checkbox" id="freeExcludeProToggle" onchange="toggleFreeExcludePro()" style="width:auto;margin:3px 0 0 0;">
        <span>🛡️ 防误扣赠金保护：免费模型（gemini-helium / 4-hydrogen / Flash / Lite）严禁回退消耗【💎 赠金/Pro池】，仅使用免费小号（强烈推荐开启）</span>
      </label>
    </div>

    <div class="card">
      <h3>💓 Render 自动保活设置（可选，点保存后生效）</h3>
      <p style="color:var(--muted);font-size:14px;">需要 24 小时保活防休眠时，点击<b>「🎯 一键提取当前网址」</b>再点<b>「保存设置」</b>即可；如果不需要保活（节省每月免费时长），清空输入框点保存即可关闭。<br><span style="font-size:12px;color:#38bdf8;">💡 提示：在 Render 环境变量 <code>KEEP_ALIVE_URL</code> 填入你的网址或 <code>auto</code>，以后手动更新或容器重启也不会丢保活设置！</span></p>
      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <input type="text" id="keepAliveInput" placeholder="留空则不开启自动保活" style="margin:0;flex:1;min-width:220px;">
        <button class="secondary" onclick="fillCurrentUrl()" style="white-space:nowrap;">🎯 一键提取当前网址</button>
        <button onclick="saveKeepAlive()" style="white-space:nowrap;">💾 保存设置</button>
      </div>
      <p style="color:var(--muted);font-size:13px;margin-top:8px;">最近一次自检时间：<span id="pingTime">-</span></p>
    </div>
  </div>
</div>

<script>
let pwd = localStorage.getItem("admin_pwd") || "";
const origin = window.location.origin;
document.getElementById("openaiUrl").innerText = origin + "/v1";
document.getElementById("googleUrl").innerText = origin;

if (pwd) { checkAndLoad(); }

async function startGoogleOAuth() {
  const r = await fetch("/api/admin/oauth/url", { headers: {"x-admin-password": pwd} });
  if (!r.ok) { alert("获取登录链接失败"); return; }
  const data = await r.json();
  window.open(data.url, "_blank");
}

async function submitGoogleOAuth() {
  const code = document.getElementById("oauthCodeInput").value.trim();
  const note = document.getElementById("oauthNoteInput").value.trim();
  const mode = document.getElementById("oauthModeSelect").value;
  if (!code) { alert("请先粘贴第2步的 Google 授权码！"); return; }
  const btn = document.getElementById("oauthBtn");
  const oldText = btn.innerText;
  btn.innerText = "⏳ 正在自动扫描项目 & 激活通道...";
  btn.disabled = true;
  try {
    const r = await fetch("/api/admin/oauth/exchange", {
      method: "POST",
      headers: {"Content-Type": "application/json", "x-admin-password": pwd},
      body: JSON.stringify({code, note, mode})
    });
    const data = await r.json();
    if (r.ok && data.ok) {
      alert(data.msg);
      document.getElementById("oauthCodeInput").value = "";
      document.getElementById("oauthNoteInput").value = "";
      loadStatus();
    } else {
      alert("❌ 绑定失败：" + (data.detail || data.msg || "未知错误"));
    }
  } catch (e) {
    alert("请求异常：" + e);
  } finally {
    btn.innerText = oldText;
    btn.disabled = false;
  }
}

async function doLogin() {
  const val = document.getElementById("pwdInput").value.trim();
  const r = await fetch("/api/admin/login", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({password: val})
  });
  if (r.ok) {
    pwd = val;
    localStorage.setItem("admin_pwd", pwd);
    checkAndLoad();
  } else {
    alert("密码错误！");
  }
}

function logout() {
  localStorage.removeItem("admin_pwd");
  location.reload();
}

async function changePassword() {
  const newPwd = prompt("请输入新的管理密码（也是酒馆连接时填的密码）：", pwd);
  if (!newPwd || !newPwd.trim() || newPwd.trim() === pwd) return;
  const r = await fetch("/api/admin/password", {
    method: "POST",
    headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({new_password: newPwd.trim()})
  });
  if (r.ok) {
    pwd = newPwd.trim();
    localStorage.setItem("admin_pwd", pwd);
    alert("✅ 密码修改成功！建议顺手去 Render 的 Environment 里把 ADMIN_PASSWORD 也改成新密码，防止容器重建后还原。");
  } else {
    alert("修改失败！");
  }
}

async function checkAndLoad() {
  const r = await fetch("/api/admin/status", { headers: {"x-admin-password": pwd} });
  if (!r.ok) {
    localStorage.removeItem("admin_pwd");
    document.getElementById("loginView").style.display = "block";
    document.getElementById("mainView").style.display = "none";
    return;
  }
  document.getElementById("loginView").style.display = "none";
  document.getElementById("mainView").style.display = "block";
  const data = await r.json();
  renderData(data);
  checkForUpdates(false);
}

let latestUpdateVersion = "";
async function checkForUpdates(manual = false) {
  try {
    const r = await fetch("/api/admin/check-update" + (manual ? "?force=true" : ""), {
      headers: {"x-admin-password": pwd}
    });
    if (!r.ok) {
      if (manual) alert("❌ 检查更新失败（HTTP " + r.status + "）");
      return;
    }
    const info = await r.json();
    const banner = document.getElementById("updateBanner");
    if (!info.ok) {
      if (manual) alert("⚠️ 暂时连不上 GitHub 检查更新：" + (info.error || "网络异常"));
      return;
    }
    if (info.has_update) {
      latestUpdateVersion = info.latest_version || "";
      const dismissed = localStorage.getItem("dismissed_update_ver") || "";
      if (!manual && dismissed === latestUpdateVersion) {
        return;
      }
      document.getElementById("updateTitle").innerText =
        `🆕 发现新版本 v${info.latest_version}（当前运行 v${info.current_version}），是否更新由你自己决定`;
      const listEl = document.getElementById("updateChangesList");
      listEl.innerHTML = "";
      const logs = Array.isArray(info.latest_changelog) && info.latest_changelog.length > 0
        ? info.latest_changelog
        : ["本次版本有功能优化或问题修复，可前往 GitHub 查看详情。"];
      logs.forEach(item => {
        const li = document.createElement("li");
        li.textContent = String(item);
        listEl.appendChild(li);
      });
      const repoBtn = document.getElementById("updateRepoLink");
      if (repoBtn) repoBtn.href = info.repo_url || "https://github.com/xueyingsihua/aistudioapi";
      if (banner) banner.style.display = "block";
    } else {
      if (banner) banner.style.display = "none";
      if (manual) alert(`✅ 当前已是最新版本（v${info.current_version}），无需更新！`);
    }
  } catch (e) {
    if (manual) alert("⚠️ 检查更新异常：" + e);
  }
}

function dismissUpdateBanner() {
  if (latestUpdateVersion) {
    localStorage.setItem("dismissed_update_ver", latestUpdateVersion);
  }
  const banner = document.getElementById("updateBanner");
  if (banner) banner.style.display = "none";
}

async function loadStatus() {
  const r = await fetch("/api/admin/status", { headers: {"x-admin-password": pwd} });
  if (r.ok) renderData(await r.json());
}

function renderData(data) {
  const verEl = document.getElementById("appVersionBadge");
  if (verEl && data.app_version) verEl.innerText = "v" + data.app_version;
  const activePro = data.keys.filter(k => k.enabled && k.tier === "pro").length;
  const activeFree = data.keys.filter(k => k.enabled && k.tier === "free").length;
  document.getElementById("statPro").innerText = activePro + " 个启用";
  document.getElementById("statFree").innerText = activeFree + " 个启用";
  document.getElementById("statReqs").innerText = "请求 " + data.total_requests + " 次";
  document.getElementById("statPing").innerText = "保活: " + (data.keep_alive_url ? data.last_ping_status : "未开启");
  const spent = Number(data.total_spent_usd || 0);
  if (data.total_remain_usd !== null && data.total_remain_usd !== undefined) {
    document.getElementById("statCost").innerHTML = `剩 $${Number(data.total_remain_usd).toFixed(2)} <span style="font-size:12px;color:#94a3b8;font-weight:normal;">(已花 $${spent.toFixed(4)})</span>`;
  } else {
    document.getElementById("statCost").innerHTML = `已花 $${spent.toFixed(4)} <span style="font-size:12px;color:#94a3b8;font-weight:normal;">(≈¥${(spent*7.25).toFixed(2)})</span>`;
  }
  document.getElementById("pingTime").innerText = data.last_ping_time;
  document.getElementById("keepAliveInput").value = data.keep_alive_url || "";
  document.getElementById("exportProVal").value = data.pro_env_export || "";
  document.getElementById("exportFreeVal").value = data.free_env_export || "";
  const exportKaEl = document.getElementById("exportKeepAliveVal");
  if (exportKaEl) exportKaEl.value = data.keep_alive_url || "auto";
  const exportDotEl = document.getElementById("exportDotEnvVal");
  if (exportDotEl) exportDotEl.value = data.env_bundle_export || "";
  const flashEl = document.getElementById("flashFallbackToggle");
  if (flashEl) flashEl.checked = data.flash_auto_fallback !== false;
  const freeExclEl = document.getElementById("freeExcludeProToggle");
  if (freeExclEl) freeExclEl.checked = data.free_exclude_pro !== false;
  const regionEl = document.getElementById("regionHealthText");
  if (regionEl) {
    const cooling = Array.isArray(data.cooling_regions) ? data.cooling_regions : [];
    const totalR = data.total_vertex_regions || 11;
    if (cooling.length === 0) {
      regionEl.innerText = `✅ 当前全部 ${totalR} 个 Vertex 区域健康可用`;
    } else {
      const summary = cooling.slice(0, 6).map(c => `${c.model}@${c.region}[${c.reason || '冷却'}](${c.remain_sec}s)`).join("，");
      const more = cooling.length > 6 ? ` 等共 ${cooling.length} 项` : "";
      regionEl.innerText = `⏳ 当前冷却 ${cooling.length} 项：${summary}${more}`;
    }
  }

  const tbody = document.getElementById("keyTable");
  tbody.innerHTML = "";
  const totalKeys = data.keys.length;
  data.keys.forEach(item => {
    const isPro = item.tier === "pro";
    const tierBadge = isPro
      ? `<span class="badge pro" title="点击切换为免费/Flash池" onclick="switchTier(${item.index})">💎 赠金/Pro池</span>`
      : `<span class="badge free" title="点击切换为赠金/Pro池" onclick="switchTier(${item.index})">⚡ 免费/Flash池</span>`;
    const isVx = item.channel === "vertex";
    const chBadge = isVx
      ? `<span class="badge vx" title="当前走 Vertex 抵扣 GCP 赠金，点击可切换为普通 AIStudio 免费通道" onclick="switchChannel(${item.index})">🏛️ Vertex赠金通道</span>`
      : `<span class="badge ai" title="当前走普通 AIStudio 通道（不扣Vertex赠金），点击可切换为 Vertex 赠金通道" onclick="switchChannel(${item.index})">🌱 普通AIStudio通道</span>`;

    const lastCost = Number(item.last_cost_usd || 0);
    const itemSpent = Number(item.spent_usd || 0);
    const hasBal = item.balance_usd !== null && item.balance_usd !== undefined;
    let balTop = "";
    if (hasBal) {
      const b = Number(item.balance_usd);
      balTop = `<span style="color:#34d399;font-weight:700;">剩余 $${b.toFixed(4)}</span> <span style="color:#94a3b8;font-size:11px;">(≈¥${(b*7.25).toFixed(1)})</span>`;
    } else if (isVx) {
      balTop = `<span style="color:#fbbf24;border-bottom:1px dashed #fbbf24;">✏️ 点击输入初始赠金(如40)</span>`;
    } else {
      balTop = `<span style="color:#38bdf8;">🌱 免费白嫖通道 ($0)</span>`;
    }
    const costSub = (lastCost > 0 || itemSpent > 0)
      ? `<div style="font-size:11px;color:#cbd5e1;margin-top:3px;">本条: <b style="color:#fbbf24">$${lastCost.toFixed(4)}</b> (≈¥${(lastCost*7.25).toFixed(2)}) | 累计: $${itemSpent.toFixed(4)}</div>`
      : `<div style="font-size:11px;color:#64748b;margin-top:2px;">发消息后自动统计每条花费</div>`;

    const credBadge = item.cred_type === "service_account"
      ? `<span class="badge vx" style="cursor:default;font-size:10px;padding:2px 6px;margin-left:4px;">JSON服务账号</span>`
      : (item.cred_type === "authorized_user"
        ? `<span class="badge free" style="cursor:default;font-size:10px;padding:2px 6px;margin-left:4px;">OAuth</span>`
        : "");

    const tr = document.createElement("tr");
    tr.className = "key-row";
    tr.draggable = totalKeys > 1;
    tr.dataset.index = String(item.index);
    tr.innerHTML = `
      <td data-label="序号 / 排序">
        <div class="order-cell">
          <span class="drag-handle" title="按住上下拖拽排序">⠿</span>
          <span>#${item.index + 1}</span>
          <span class="sort-btns">
            <button type="button" class="sort-btn" title="上移" ${item.index === 0 ? "disabled" : ""} onclick="moveKey(${item.index}, ${item.index - 1})">⬆️</button>
            <button type="button" class="sort-btn" title="下移" ${item.index === totalKeys - 1 ? "disabled" : ""} onclick="moveKey(${item.index}, ${item.index + 1})">⬇️</button>
          </span>
        </div>
      </td>
      <td data-label="密钥"><code>${item.masked_key}</code>${credBadge}</td>
      <td data-label="层级分组 (点击切换)">${tierBadge}</td>
      <td data-label="调用通道 (点击切换)">${chBadge}</td>
      <td data-label="💰 赠金余额 / 账单" style="cursor:pointer;" title="点击校准/设置该账号的当前剩余赠金美元数" onclick="editBalance(${item.index}, '${hasBal ? item.balance_usd : ''}')">
        <div>${balTop}${costSub}</div>
      </td>
      <td data-label="备注" style="color:#94a3b8;font-size:13px;cursor:pointer;" title="点击修改备注" onclick="editNote(${item.index}, '${(item.note || '').replace(/'/g, "\\'")}')">
        <span style="border-bottom:1px dashed #64748b;padding-bottom:2px;">${item.note || '✏️ 点击加备注'}</span>
      </td>
      <td data-label="状态"><span class="badge ${item.enabled ? 'ok' : 'off'}">${item.enabled ? '启用中' : '已暂停'}</span></td>
      <td data-label="成功 / 失败"><span style="color:#34d399">${item.success}</span> / <span style="color:#f87171">${item.fail}</span></td>
      <td data-label="最近状态 / 报错" style="max-width:260px;font-size:12px;color:#cbd5e1;">${item.last_error || '待命'}</td>
      <td data-label="操作"><div class="act-btns">
        <button class="secondary" style="padding:5px 10px;font-size:12px;" onclick="testKey(${item.index})">测活&识别</button>
        <button class="secondary" style="padding:5px 10px;font-size:12px;" onclick="toggleKey(${item.index})">${item.enabled ? '暂停' : '启用'}</button>
        <button class="danger" style="padding:5px 10px;font-size:12px;" onclick="deleteKey(${item.index})">删除</button>
      </div></td>
    `;
    tr.addEventListener("dragstart", (e) => {
      if (e.target && e.target.closest("button")) {
        e.preventDefault();
        return;
      }
      draggingKeyIndex = item.index;
      tr.classList.add("dragging");
      if (e.dataTransfer) {
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", String(item.index));
      }
    });
    tr.addEventListener("dragend", () => {
      draggingKeyIndex = null;
      document.querySelectorAll("#keyTable tr").forEach(row => {
        row.classList.remove("dragging", "drag-over-top", "drag-over-bottom");
      });
    });
    tr.addEventListener("dragover", (e) => {
      if (draggingKeyIndex === null || draggingKeyIndex === item.index) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "move";
      const rect = tr.getBoundingClientRect();
      const isAfter = (e.clientY - rect.top) > (rect.height / 2);
      tr.classList.toggle("drag-over-top", !isAfter);
      tr.classList.toggle("drag-over-bottom", isAfter);
    });
    tr.addEventListener("dragleave", () => {
      tr.classList.remove("drag-over-top", "drag-over-bottom");
    });
    tr.addEventListener("drop", (e) => {
      if (draggingKeyIndex === null) return;
      e.preventDefault();
      e.stopPropagation();
      const fromIdx = draggingKeyIndex;
      const targetIdx = item.index;
      const rect = tr.getBoundingClientRect();
      const isAfter = (e.clientY - rect.top) > (rect.height / 2);
      const insertPos = isAfter ? targetIdx + 1 : targetIdx;
      let toIdx = fromIdx < insertPos ? insertPos - 1 : insertPos;
      toIdx = Math.max(0, Math.min(totalKeys - 1, toIdx));
      draggingKeyIndex = null;
      document.querySelectorAll("#keyTable tr").forEach(row => {
        row.classList.remove("dragging", "drag-over-top", "drag-over-bottom");
      });
      if (toIdx !== fromIdx) {
        moveKey(fromIdx, toIdx);
      }
    });
    tbody.appendChild(tr);
  });
}

function showExportModal() {
  const box = document.getElementById("exportBox");
  box.style.display = box.style.display === "none" ? "block" : "none";
}

function copyText(inputId, customMsg) {
  const el = document.getElementById(inputId);
  el.select();
  navigator.clipboard.writeText(el.value);
  alert(customMsg || "已复制到剪贴板！去 Render 的 Environment Variables 粘贴即可。");
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

let draggingKeyIndex = null;

function setupJsonDropZone() {
  const dropZone = document.getElementById("jsonDropZone");
  const fileInput = document.getElementById("jsonFileInput");
  if (!dropZone || !fileInput) return;

  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleJsonFiles(e.target.files);
      e.target.value = "";
    }
  });

  ["dragenter", "dragover"].forEach(evtName => {
    dropZone.addEventListener(evtName, (e) => {
      if (draggingKeyIndex !== null) return;
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach(evtName => {
    dropZone.addEventListener(evtName, (e) => {
      dropZone.classList.remove("dragover");
      if (draggingKeyIndex !== null) return;
      e.preventDefault();
      e.stopPropagation();
    });
  });

  dropZone.addEventListener("drop", (e) => {
    if (draggingKeyIndex !== null) return;
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files.length > 0) {
      handleJsonFiles(dt.files);
    }
  });

  // Prevent browser tab navigation if user drops slightly outside the dropzone
  ["dragover", "drop"].forEach(evtName => {
    window.addEventListener(evtName, (e) => {
      const mainView = document.getElementById("mainView");
      if (mainView && mainView.style.display !== "none") {
        e.preventDefault();
      }
    });
  });
}
setupJsonDropZone();

async function handleJsonFiles(fileList) {
  const statusEl = document.getElementById("jsonImportStatus");
  const filesArr = Array.from(fileList || []);
  if (!filesArr.length) return;

  const mode = (document.getElementById("jsonModeSelect") || {}).value || "auto";
  const note = ((document.getElementById("jsonNoteInput") || {}).value || "").trim();
  const autoTestEl = document.getElementById("jsonAutoTest");
  const auto_test = autoTestEl ? !!autoTestEl.checked : true;

  if (filesArr.length > 50) {
    alert("❌ 单次最多选择或拖入 50 个 JSON 文件");
    return;
  }

  const payloadFiles = [];
  const localErrors = [];
  for (const f of filesArr) {
    if (f.size > 2 * 1024 * 1024) {
      localErrors.push(`❌ <b>${escapeHtml(f.name)}</b>：文件超过 2MB 限制，已跳过`);
      continue;
    }
    try {
      const content = await f.text();
      payloadFiles.push({name: f.name, content});
    } catch (e) {
      localErrors.push(`❌ <b>${escapeHtml(f.name)}</b>：读取失败（${escapeHtml(e)}）`);
    }
  }

  if (statusEl) {
    statusEl.style.display = "block";
    statusEl.innerHTML = `<div style="color:#38bdf8;">⏳ 正在解析并导入 ${payloadFiles.length} 个 JSON 文件${auto_test ? "（含自动测活，请稍候）" : ""}...</div>`;
  }

  if (!payloadFiles.length) {
    if (statusEl) statusEl.innerHTML = localErrors.join("<br>") || "❌ 没有可读取的 JSON 文件";
    return;
  }

  try {
    const r = await fetch("/api/admin/keys/import-json", {
      method: "POST",
      headers: {"Content-Type": "application/json", "x-admin-password": pwd},
      body: JSON.stringify({files: payloadFiles, mode, note, auto_test})
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      if (statusEl) statusEl.innerHTML = `<div style="color:#f87171;">❌ 导入失败：${escapeHtml(data.detail || data.msg || ("HTTP " + r.status))}</div>`;
      return;
    }

    const lines = [...localErrors];
    lines.push(`<div style="font-weight:600;color:#e2e8f0;margin-bottom:4px;">📦 导入完成：新增 <b>${data.added}</b> 个，跳过重复 <b>${data.skipped}</b> 个，失败 <b>${data.failed + localErrors.length}</b> 个</div>`);
    (data.results || []).forEach(res => {
      const icon = res.status === "added" ? (res.tested_ok === false ? "⚠️" : "✅") : (res.status === "skipped" ? "⏭️" : "❌");
      const color = res.status === "added" ? (res.tested_ok === false ? "#fbbf24" : "#34d399") : (res.status === "skipped" ? "#94a3b8" : "#f87171");
      lines.push(`<div style="color:${color};">${icon} <b>${escapeHtml(res.file)}</b>：${escapeHtml(res.msg)}</div>`);
    });
    if (statusEl) statusEl.innerHTML = lines.join("");
    if (data.added > 0 && document.getElementById("jsonNoteInput")) {
      document.getElementById("jsonNoteInput").value = "";
    }
    await loadStatus();
  } catch (e) {
    if (statusEl) statusEl.innerHTML = `<div style="color:#f87171;">❌ 请求异常：${escapeHtml(e)}</div>`;
  }
}

async function addKeys() {
  const text = document.getElementById("newKeys").value;
  const tier = document.getElementById("newTier").value;
  const note = document.getElementById("newNote").value;
  if (!text.trim()) return;
  const r = await fetch("/api/admin/keys", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({keys: text, tier, note})
  });
  const res = await r.json().catch(() => ({}));
  if (!r.ok) {
    alert("❌ 添加失败：" + (res.detail || ("HTTP " + r.status)));
    return;
  }
  const added = Number(res.added || 0);
  const errs = Array.isArray(res.errors) ? res.errors : [];
  if (errs.length > 0 && added === 0) {
    alert("❌ 未能识别：\\n" + errs.join("\\n"));
    return;
  }
  if (added === 0) {
    alert("ℹ️ 未新增任何 Key（可能已存在重复凭证，或内容为空）。");
  } else if (errs.length > 0) {
    alert(`✅ 已新增 ${added} 个凭证，另有部分条目提示：\\n` + errs.join("\\n"));
  } else {
    alert(`✅ 已成功新增 ${added} 个密钥 / 凭证！`);
  }
  document.getElementById("newKeys").value = "";
  document.getElementById("newNote").value = "";
  loadStatus();
}

async function moveKey(fromIndex, toIndex) {
  const r = await fetch("/api/admin/keys/reorder", {
    method: "POST",
    headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({from_index: fromIndex, to_index: toIndex})
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({}));
    alert("❌ 调整顺序失败：" + (err.detail || ("HTTP " + r.status)));
    return;
  }
  loadStatus();
}

async function switchTier(index) {
  await fetch("/api/admin/keys/tier", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({index})
  });
  loadStatus();
}

async function switchChannel(index) {
  await fetch("/api/admin/keys/channel", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({index})
  });
  loadStatus();
}

async function editNote(index, oldNote) {
  const newNote = prompt("请输入新的备注（例如：赠金已用完 / 剩余20刀）：", oldNote || "");
  if (newNote === null) return;
  await fetch("/api/admin/keys/note", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({index, note: newNote.trim()})
  });
  loadStatus();
}

async function editBalance(index, oldBal) {
  const val = prompt("💰 请输入该账号当前的【剩余赠金美元数】（例如 40 或 36.8，输入后每发一条消息都会按官方 Token 单价自动实时扣减；清空确定则取消余额追踪）：", oldBal || "40");
  if (val === null) return;
  const r = await fetch("/api/admin/keys/balance", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({index, balance: val.trim()})
  });
  if (!r.ok) {
    const err = await r.json();
    alert(err.detail || "设置失败");
  }
  loadStatus();
}

async function toggleKey(index) {
  await fetch("/api/admin/keys/toggle", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({index})
  });
  loadStatus();
}

async function deleteKey(index) {
  if (!confirm("确定删除这个 Key 吗？")) return;
  await fetch("/api/admin/keys/delete", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({index})
  });
  loadStatus();
}

async function testKey(index) {
  const r = await fetch("/api/admin/keys/test", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({index, auto_detect: true})
  });
  const res = await r.json();
  alert(res.msg);
  loadStatus();
}

async function testAllKeys() {
  const r = await fetch("/api/admin/status", { headers: {"x-admin-password": pwd} });
  const data = await r.json();
  for (let i = 0; i < data.keys.length; i++) {
    await fetch("/api/admin/keys/test", {
      method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
      body: JSON.stringify({index: i, auto_detect: true})
    });
    await loadStatus();
  }
  alert("全部 Key 测活与 Pro/Free 层级自动识别完成！记得点一下【一键复制 Render 环境变量】备份哦！");
}

function fillCurrentUrl() {
  document.getElementById("keepAliveInput").value = window.location.origin;
}

async function saveKeepAlive() {
  const url = document.getElementById("keepAliveInput").value.trim();
  await fetch("/api/admin/keepalive", {
    method: "POST", headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({url})
  });
  alert(url ? "✅ 保活网址已保存并开启自动保活！" : "⏸️ 保活网址已清空，自动保活已关闭！");
  loadStatus();
}

async function toggleFlashFallback() {
  const el = document.getElementById("flashFallbackToggle");
  const enabled = !!(el && el.checked);
  const res = await fetch("/api/admin/flash-fallback", {
    method: "POST",
    headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({enabled})
  });
  if (!res.ok) {
    if (el) el.checked = !enabled;
    alert("❌ 设置保存失败（HTTP " + res.status + "）");
    return;
  }
  loadStatus();
}

async function toggleFreeExcludePro() {
  const el = document.getElementById("freeExcludeProToggle");
  const enabled = !!(el && el.checked);
  const res = await fetch("/api/admin/free-exclude-pro", {
    method: "POST",
    headers: {"Content-Type": "application/json", "x-admin-password": pwd},
    body: JSON.stringify({enabled})
  });
  if (!res.ok) {
    if (el) el.checked = !enabled;
    alert("❌ 设置保存失败（HTTP " + res.status + "）");
    return;
  }
  loadStatus();
}

async function resetRegionCooldowns() {
  const res = await fetch("/api/admin/regions/reset", {
    method: "POST",
    headers: {"x-admin-password": pwd}
  });
  if (!res.ok) {
    alert("❌ 清除冷却失败（HTTP " + res.status + "）");
    return;
  }
  alert("✅ 已清除全部区域冷却记录！");
  loadStatus();
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index_page():
    return INDEX_HTML
