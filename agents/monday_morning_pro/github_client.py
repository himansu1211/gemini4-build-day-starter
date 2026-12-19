"""Concurrent, TTL-cached GitHub REST API client using Python's standard library."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import re
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request

from .models import PullRequestRef, RepoRef

GITHUB_API_BASE = "https://api.github.com"
DEFAULT_TIMEOUT_SECONDS = 15
DEFAULT_CACHE_TTL_SECONDS = 180.0
DEFAULT_CACHE_MAX_ENTRIES = 128
MAX_RAW_FILE_BYTES = 250_000

_OWNER_REPO_SEGMENT = r"[A-Za-z0-9_.-]+"
_PR_URL_RE = re.compile(
    rf"(?:https?://)?(?:www\.)?github\.com/({_OWNER_REPO_SEGMENT})/({_OWNER_REPO_SEGMENT})/pull/(\d+)(?:[/?#].*)?$",
    re.IGNORECASE,
)
_PR_SLUG_RE = re.compile(
    rf"^({_OWNER_REPO_SEGMENT})/({_OWNER_REPO_SEGMENT})(?:#|/pull/)(\d+)$",
    re.IGNORECASE,
)
_REPO_URL_RE = re.compile(
    rf"(?:https?://)?(?:www\.)?github\.com/({_OWNER_REPO_SEGMENT})/({_OWNER_REPO_SEGMENT})(?:/.*)?$",
    re.IGNORECASE,
)
_REPO_SLUG_RE = re.compile(rf"^({_OWNER_REPO_SEGMENT})/({_OWNER_REPO_SEGMENT})$")
_LINKED_ISSUE_RE = re.compile(
    rf"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+(?:({_OWNER_REPO_SEGMENT}/{_OWNER_REPO_SEGMENT}))?#(\d+)\b",
    re.IGNORECASE,
)


class GitHubApiError(Exception):
    """Raised when the GitHub REST API rejects or fails a request."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def parse_pr_ref(raw_ref: str) -> PullRequestRef:
    """Parses a GitHub PR URL or shorthand (`owner/repo#123`) into a `PullRequestRef`.

    Raises:
        ValueError: If `raw_ref` does not match a recognized pull request reference.
    """
    cleaned = raw_ref.strip().rstrip("/")
    for pattern in (_PR_URL_RE, _PR_SLUG_RE):
        match = pattern.match(cleaned)
        if match:
            owner, repo, number_str = match.groups()
            return PullRequestRef(owner=owner, repo=repo, number=int(number_str))
    raise ValueError(
        f"Unrecognized pull request reference '{raw_ref}'. "
        "Expected 'owner/repo#123' or 'https://github.com/owner/repo/pull/123'."
    )


def parse_repo_ref(raw_ref: str) -> RepoRef:
    """Parses a GitHub repo URL, slug (`owner/repo`), or PR ref into a `RepoRef`.

    Raises:
        ValueError: If `raw_ref` does not identify a repository.
    """
    cleaned = raw_ref.strip().rstrip("/")
    # Accept a PR shorthand seamlessly by extracting its parent repository.
    if "#" in cleaned:
        try:
            return parse_pr_ref(cleaned).repo_ref
        except ValueError:
            pass

    for pattern in (_REPO_URL_RE, _REPO_SLUG_RE):
        match = pattern.match(cleaned)
        if match:
            owner, repo = match.groups()
            repo = repo[:-4] if repo.endswith(".git") else repo
            return RepoRef(owner=owner, repo=repo)

    raise ValueError(
        f"Unrecognized repository reference '{raw_ref}'. "
        "Expected 'owner/repo' or 'https://github.com/owner/repo'."
    )


def extract_linked_issue_refs(
    text: str,
    default_repo: RepoRef,
    limit: int = 3,
) -> list[tuple[str, str, int]]:
    """Extracts up to `limit` unique `(owner, repo, issue_number)` links from PR text."""
    seen: set[tuple[str, str, int]] = set()
    results: list[tuple[str, str, int]] = []
    for match in _LINKED_ISSUE_RE.finditer(text or ""):
        explicit_repo, num_str = match.groups()
        if explicit_repo:
            owner, repo = explicit_repo.split("/", 1)
        else:
            owner, repo = default_repo.owner, default_repo.repo
        key = (owner, repo, int(num_str))
        if key not in seen:
            seen.add(key)
            results.append(key)
            if len(results) >= limit:
                break
    return results


@dataclass(slots=True)
class _CacheEntry:
    expires_at: float
    value: Any


class _TTLCache:
    """Thread-safe bounded in-memory cache with per-entry expiration."""

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        max_entries: int = DEFAULT_CACHE_MAX_ENTRIES,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[bool, Any]:
        """Returns `(hit, value)` for `key`, evicting expired items on access."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False, None
            if entry.expires_at <= now:
                del self._entries[key]
                return False, None
            self._entries.move_to_end(key)
            return True, entry.value

    def set(self, key: str, value: Any) -> None:
        """Stores `value` under `key`, evicting the oldest entry if over capacity."""
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._entries[key] = _CacheEntry(expires_at=expires_at, value=value)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)


def _format_rate_limit_hint(headers: Any) -> str:
    """Formats a helpful GitHub rate-limit reset message from HTTP response headers."""
    remaining = headers.get("X-RateLimit-Remaining")
    reset_epoch = headers.get("X-RateLimit-Reset")
    if remaining != "0" or not reset_epoch:
        return ""
    try:
        reset_dt = datetime.fromtimestamp(int(reset_epoch), tz=timezone.utc)
        wait_seconds = max(0, int((reset_dt - datetime.now(tz=timezone.utc)).total_seconds()))
        return f" GitHub API rate limit exhausted; resets in ~{max(1, wait_seconds // 60)} min."
    except (TypeError, ValueError):
        return " GitHub API rate limit exhausted."


class GitHubClient:
    """Fault-tolerant GitHub REST client with TTL caching and concurrent PR fetching."""

    def __init__(
        self,
        token: Optional[str] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self._token = token if token is not None else os.environ.get("GITHUB_TOKEN", "").strip()
        self._timeout_seconds = timeout_seconds
        self._cache = _TTLCache(ttl_seconds=cache_ttl_seconds)

    def _build_headers(self, accept: str) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "User-Agent": "gemini4-monday-morning-pro/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request_bytes(self, path_or_url: str, accept: str = "application/vnd.github+json") -> bytes:
        url = (
            path_or_url
            if path_or_url.startswith("https://")
            else f"{GITHUB_API_BASE}{path_or_url}"
        )
        cache_key = f"{accept}:{url}"
        hit, cached = self._cache.get(cache_key)
        if hit:
            return cached

        req = urllib.request.Request(url, headers=self._build_headers(accept))
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_seconds) as resp:
                raw = resp.read(MAX_RAW_FILE_BYTES + 1)
                self._cache.set(cache_key, raw)
                return raw
        except urllib.error.HTTPError as exc:
            rate_hint = _format_rate_limit_hint(exc.headers)
            if exc.code == 404:
                raise GitHubApiError(
                    f"Not found on GitHub ({url}). Verify the repository is public and the PR/file exists.",
                    status_code=404,
                ) from exc
            if exc.code in (401, 403):
                raise GitHubApiError(
                    f"GitHub returned HTTP {exc.code}.{rate_hint or ' Access may require GITHUB_TOKEN.'}",
                    status_code=exc.code,
                ) from exc
            raise GitHubApiError(
                f"GitHub API error HTTP {exc.code} for {url}.{rate_hint}",
                status_code=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise GitHubApiError(f"Network error contacting GitHub: {exc}") from exc

    def get_json(self, path_or_url: str) -> Any:
        """Performs a cached GET request and decodes JSON."""
        raw = self._request_bytes(path_or_url, accept="application/vnd.github+json")
        return json.loads(raw.decode("utf-8"))

    def _safe_get_json(self, path: str, default: Any) -> tuple[Any, Optional[str]]:
        """Best-effort GET for non-critical enrichments such as check-runs."""
        try:
            return self.get_json(path), None
        except GitHubApiError as exc:
            return default, str(exc)

    def fetch_pr_bundle(self, ref: PullRequestRef) -> dict[str, Any]:
        """Concurrently fetches PR metadata, files, reviews, comments, commits, CI checks, and linked issues."""
        base = f"/repos/{ref.owner}/{ref.repo}/pulls/{ref.number}"
        pr = self.get_json(base)
        head_sha = (pr.get("head") or {}).get("sha", "")
        linked_refs = extract_linked_issue_refs(
            f"{pr.get('title') or ''}\n{pr.get('body') or ''}",
            default_repo=ref.repo_ref,
        )

        with ThreadPoolExecutor(max_workers=6) as pool:
            files_fut = pool.submit(self.get_json, f"{base}/files?per_page=100")
            reviews_fut = pool.submit(self._safe_get_json, f"{base}/reviews?per_page=50", [])
            comments_fut = pool.submit(self._safe_get_json, f"{base}/comments?per_page=50", [])
            commits_fut = pool.submit(self._safe_get_json, f"{base}/commits?per_page=30", [])
            checks_fut = (
                pool.submit(
                    self._safe_get_json,
                    f"/repos/{ref.owner}/{ref.repo}/commits/{head_sha}/check-runs?per_page=50",
                    {"check_runs": []},
                )
                if head_sha
                else None
            )
            status_fut = (
                pool.submit(
                    self._safe_get_json,
                    f"/repos/{ref.owner}/{ref.repo}/commits/{head_sha}/status",
                    {},
                )
                if head_sha
                else None
            )
            issue_futs = [
                (
                    f"{owner}/{repo}#{num}",
                    pool.submit(self._safe_get_json, f"/repos/{owner}/{repo}/issues/{num}", None),
                )
                for owner, repo, num in linked_refs
            ]

            files = files_fut.result()
            reviews, _ = reviews_fut.result()
            review_comments, _ = comments_fut.result()
            commits, _ = commits_fut.result()
            check_runs_payload, checks_err = checks_fut.result() if checks_fut else ({"check_runs": []}, None)
            combined_status, _ = status_fut.result() if status_fut else ({}, None)

            linked_issues: list[dict[str, Any]] = []
            for slug, fut in issue_futs:
                issue_data, _ = fut.result()
                if isinstance(issue_data, dict) and issue_data.get("title"):
                    linked_issues.append(
                        {
                            "ref": slug,
                            "title": issue_data.get("title", ""),
                            "state": issue_data.get("state", ""),
                            "labels": [lbl.get("name", "") for lbl in issue_data.get("labels", [])],
                            "body_excerpt": (issue_data.get("body") or "")[:600],
                            "url": issue_data.get("html_url", ""),
                        }
                    )

        return {
            "pr": pr,
            "files": files,
            "reviews": reviews,
            "review_comments": review_comments,
            "commits": commits,
            "check_runs": check_runs_payload.get("check_runs", []),
            "checks_warning": checks_err,
            "combined_status": combined_status,
            "linked_issues": linked_issues,
        }

    def fetch_file_at_ref(
        self,
        repo_ref: RepoRef,
        file_path: str,
        git_ref: str,
    ) -> tuple[str, bool]:
        """Fetches raw UTF-8 file text at `git_ref`, returning `(text, was_byte_truncated)`."""
        encoded_path = urllib.parse.quote(file_path.lstrip("/"), safe="/")
        encoded_ref = urllib.parse.quote(git_ref, safe="")
        raw = self._request_bytes(
            f"/repos/{repo_ref.owner}/{repo_ref.repo}/contents/{encoded_path}?ref={encoded_ref}",
            accept="application/vnd.github.raw+json",
        )
        was_truncated = len(raw) > MAX_RAW_FILE_BYTES
        content = raw[:MAX_RAW_FILE_BYTES].decode("utf-8", errors="replace")
        return content, was_truncated

    def list_pull_requests(
        self,
        repo_ref: RepoRef,
        state: str = "open",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Concurrently fetches repository metadata and recent pull requests."""
        safe_limit = max(1, min(limit, 30))
        safe_state = state if state in {"open", "closed", "all"} else "open"
        with ThreadPoolExecutor(max_workers=2) as pool:
            repo_fut = pool.submit(self._safe_get_json, f"/repos/{repo_ref.owner}/{repo_ref.repo}", {})
            pulls_fut = pool.submit(
                self.get_json,
                f"/repos/{repo_ref.owner}/{repo_ref.repo}/pulls"
                f"?state={safe_state}&sort=updated&direction=desc&per_page={safe_limit}",
            )
            repo_info, _ = repo_fut.result()
            pulls = pulls_fut.result()
        return {"repo": repo_info, "pulls": pulls}

    def search_pull_requests(
        self,
        repo_ref: RepoRef,
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Searches pull requests within `repo_ref` matching `query`."""
        safe_limit = max(1, min(limit, 15))
        full_query = f"repo:{repo_ref.slug} is:pr {query.strip()}"
        encoded_q = urllib.parse.quote(full_query, safe="")
        payload = self.get_json(f"/search/issues?q={encoded_q}&per_page={safe_limit}")
        return payload.get("items", [])
