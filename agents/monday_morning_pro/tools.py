"""ADK tool functions exposed to the Monday Morning PR Review & Triage agent."""

from datetime import datetime, timezone
from typing import Any, Optional

from google.adk.tools import ToolContext

from .github_client import GitHubApiError, GitHubClient, parse_pr_ref, parse_repo_ref
from .models import PullRequestRef, RepoRef
from .risk_analyzer import analyze_pr_risk, select_patches_with_budget, summarize_ci_checks

_CLIENT = GitHubClient()


def _resolve_pr_ref(
    pr_ref: str,
    tool_context: Optional[ToolContext],
) -> PullRequestRef:
    candidate = pr_ref.strip()
    if not candidate and tool_context is not None:
        candidate = str(tool_context.state.get("active_pr_ref", "")).strip()
    if not candidate:
        raise ValueError(
            "No pull request specified yet. Provide a GitHub PR URL or `owner/repo#number`."
        )
    return parse_pr_ref(candidate)


def _resolve_repo_ref(
    repo_ref: str,
    tool_context: Optional[ToolContext],
) -> RepoRef:
    candidate = repo_ref.strip()
    if not candidate and tool_context is not None:
        candidate = str(tool_context.state.get("active_repo_ref", "")).strip()
    if not candidate:
        raise ValueError(
            "No repository specified yet. Provide `owner/repo` or a GitHub URL."
        )
    return parse_repo_ref(candidate)


def _days_since(iso_timestamp: str) -> Optional[int]:
    if not iso_timestamp:
        return None
    try:
        dt = datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
        delta = datetime.now(tz=timezone.utc) - dt
        return max(0, delta.days)
    except ValueError:
        return None


def _summarize_reviews(reviews: list[dict[str, Any]], review_comments: list[dict[str, Any]]) -> dict[str, Any]:
    latest_verdicts: dict[str, str] = {}
    for rev in reviews or []:
        author = (rev.get("user") or {}).get("login")
        state = rev.get("state") or ""
        if author and state in {"APPROVED", "CHANGES_REQUESTED", "COMMENTED"}:
            latest_verdicts[author] = state

    recent_inline_comments = [
        {
            "author": (c.get("user") or {}).get("login", "unknown"),
            "path": c.get("path", ""),
            "line": c.get("line") or c.get("original_line"),
            "body_excerpt": (c.get("body") or "")[:300],
        }
        for c in (review_comments or [])[-8:]
    ]
    return {
        "reviewer_verdicts": latest_verdicts,
        "inline_comment_count": len(review_comments or []),
        "recent_inline_comments": recent_inline_comments,
    }


def _summarize_commits(raw_commits: list[dict[str, Any]], max_items: int = 12) -> dict[str, Any]:
    commits: list[dict[str, Any]] = []
    wip_or_fixup: list[str] = []
    for entry in raw_commits or []:
        commit_obj = entry.get("commit") or {}
        message = (commit_obj.get("message") or "").strip()
        headline = message.splitlines()[0] if message else ""
        sha = (entry.get("sha") or "")[:8]
        author = ((entry.get("author") or {}).get("login")) or (
            (commit_obj.get("author") or {}).get("name") or "unknown"
        )
        if headline.lower().startswith(("wip", "fixup!", "squash!", "temp", "debug")):
            wip_or_fixup.append(f"{sha}: {headline}")
        commits.append(
            {
                "sha": sha,
                "author": author,
                "date": (commit_obj.get("author") or {}).get("date", ""),
                "headline": headline[:140],
                "verified": bool(((commit_obj.get("verification") or {}).get("verified"))),
            }
        )

    return {
        "commit_count": len(commits),
        "wip_or_fixup_commits": wip_or_fixup,
        "commits": commits[-max_items:],
    }


def inspect_pull_request(
    pr_ref: str,
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Fetches a public GitHub pull request with CI checks, reviews, commits, linked issues, and static risk signals.

    Args:
        pr_ref: A GitHub pull request URL (e.g. "https://github.com/google/adk-python/pull/1")
            or shorthand (`"owner/repo#123"`).

    Returns:
        A structured dictionary containing PR metadata, CI check status, deterministic risk
        assessment, existing reviewer feedback, commit summaries, linked issues, and prioritized
        diff patches, or an `error` key if the PR cannot be fetched.
    """
    try:
        parsed_ref = parse_pr_ref(pr_ref)
        bundle = _CLIENT.fetch_pr_bundle(parsed_ref)
    except (ValueError, GitHubApiError) as exc:
        return {"error": str(exc)}

    if tool_context is not None:
        tool_context.state["active_pr_ref"] = parsed_ref.slug
        tool_context.state["active_repo_ref"] = parsed_ref.repo_ref.slug

    pr = bundle["pr"]
    files = bundle["files"]
    reviews = bundle["reviews"]
    ci_summary = summarize_ci_checks(bundle["check_runs"], bundle["combined_status"])
    risk_report = analyze_pr_risk(pr, files, ci_summary, reviews)
    review_summary = _summarize_reviews(reviews, bundle["review_comments"])
    commit_summary = _summarize_commits(bundle["commits"], max_items=10)
    prioritized_files = select_patches_with_budget(files)

    head = pr.get("head") or {}
    base = pr.get("base") or {}
    if tool_context is not None:
        tool_context.state["active_head_sha"] = head.get("sha", "")
        tool_context.state["active_base_sha"] = base.get("sha", "")

    return {
        "ref": parsed_ref.slug,
        "url": pr.get("html_url") or parsed_ref.html_url,
        "title": pr.get("title", ""),
        "author": (pr.get("user") or {}).get("login", "unknown"),
        "state": pr.get("state", ""),
        "draft": bool(pr.get("draft")),
        "merged": bool(pr.get("merged")),
        "base_branch": base.get("ref", ""),
        "head_branch": head.get("ref", ""),
        "head_sha": head.get("sha", ""),
        "base_sha": base.get("sha", ""),
        "created_at": pr.get("created_at", ""),
        "updated_at": pr.get("updated_at", ""),
        "labels": [lbl.get("name", "") for lbl in pr.get("labels", [])],
        "requested_reviewers": [
            r.get("login", "") for r in pr.get("requested_reviewers", []) if r.get("login")
        ],
        "totals": {
            "changed_files": int(pr.get("changed_files") or len(files)),
            "additions": int(pr.get("additions") or 0),
            "deletions": int(pr.get("deletions") or 0),
            "commits": int(pr.get("commits") or commit_summary["commit_count"]),
        },
        "description_excerpt": (pr.get("body") or "")[:2000],
        "linked_issues": bundle["linked_issues"],
        "ci_status": ci_summary,
        "checks_warning": bundle["checks_warning"],
        "review_summary": review_summary,
        "commit_summary": commit_summary,
        "risk_report": risk_report,
        "files": prioritized_files,
    }


def _resolve_branch_sha(
    parsed_ref: PullRequestRef,
    branch_key: str,
    tool_context: Optional[ToolContext],
) -> str:
    if tool_context is not None and tool_context.state.get("active_pr_ref") == parsed_ref.slug:
        cached_sha = str(tool_context.state.get(f"active_{branch_key}_sha", "")).strip()
        if cached_sha:
            return cached_sha
    pr = _CLIENT.get_json(f"/repos/{parsed_ref.owner}/{parsed_ref.repo}/pulls/{parsed_ref.number}")
    return (pr.get(branch_key) or {}).get("sha") or ""


def read_pr_file_context(
    file_path: str,
    pr_ref: str = "",
    start_line: int = 1,
    line_count: int = 150,
    version: str = "head",
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Reads a line-numbered slice of a file from the active or specified PR (`head` or `base`).

    Use this when a diff patch lacks surrounding function/class context to judge correctness or safety.

    Args:
        file_path: Path of the file inside the repository (e.g. `"src/auth.py"`).
        pr_ref: Optional PR URL or `owner/repo#123`. Omit to reuse the most recently inspected PR.
        start_line: 1-based starting line number (default `1`).
        line_count: Maximum number of lines to return (clamped to `1..250`, default `150`).
        version: Which commit snapshot to read: `"head"` (PR changes) or `"base"` (target branch).

    Returns:
        A dict containing line-numbered file content and total line count, or an `error` key.
    """
    try:
        parsed_ref = _resolve_pr_ref(pr_ref, tool_context)
        branch_key = "base" if version.lower() == "base" else "head"
        git_sha = _resolve_branch_sha(parsed_ref, branch_key, tool_context)
        if not git_sha:
            return {"error": f"Could not resolve {branch_key} commit SHA for {parsed_ref.slug}."}
        raw_text, byte_truncated = _CLIENT.fetch_file_at_ref(parsed_ref.repo_ref, file_path, git_sha)
    except (ValueError, GitHubApiError) as exc:
        return {"error": str(exc)}

    lines = raw_text.splitlines()
    total_lines = len(lines)
    safe_start = max(1, start_line)
    safe_count = max(1, min(line_count, 250))
    end_idx = min(total_lines, safe_start - 1 + safe_count)
    numbered_slice = [
        f"{idx}: {lines[idx - 1]}" for idx in range(safe_start, end_idx + 1)
    ]

    return {
        "pr_ref": parsed_ref.slug,
        "file_path": file_path,
        "version": branch_key,
        "sha": git_sha[:12],
        "start_line": safe_start,
        "end_line": end_idx,
        "total_lines": total_lines,
        "has_more_lines": end_idx < total_lines,
        "byte_truncated": byte_truncated,
        "content": "\n".join(numbered_slice),
    }


def _classify_triage_bucket(pr: dict[str, Any], stale_days: Optional[int]) -> str:
    if pr.get("draft"):
        return "DRAFT"
    if stale_days is not None and stale_days >= 14:
        return "STALE_OR_AGING"
    if not pr.get("requested_reviewers"):
        return "ACTIVE_REVIEW"
    return "NEEDS_FIRST_REVIEW"


def triage_repo_pull_requests(
    repo_ref: str = "",
    state: str = "open",
    limit: int = 10,
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Lists and prioritizes recent pull requests in a repository for a Monday Morning catch-up.

    Args:
        repo_ref: GitHub repository URL or `"owner/repo"`. Omit to reuse the active repo in session.
        state: Filter by `"open"`, `"closed"`, or `"all"` (default `"open"`).
        limit: Maximum number of PRs to fetch (`1..30`, default `10`).

    Returns:
        A dict with repository overview and PRs annotated with age, draft flag, labels, and triage bucket.
    """
    try:
        parsed_repo = _resolve_repo_ref(repo_ref, tool_context)
        data = _CLIENT.list_pull_requests(parsed_repo, state=state, limit=limit)
    except (ValueError, GitHubApiError) as exc:
        return {"error": str(exc)}

    if tool_context is not None:
        tool_context.state["active_repo_ref"] = parsed_repo.slug

    repo_info = data["repo"]
    items: list[dict[str, Any]] = []
    for pr in data["pulls"]:
        age_days = _days_since(pr.get("created_at", ""))
        idle_days = _days_since(pr.get("updated_at", ""))
        items.append(
            {
                "number": pr.get("number"),
                "ref": f"{parsed_repo.slug}#{pr.get('number')}",
                "title": pr.get("title", ""),
                "author": (pr.get("user") or {}).get("login", "unknown"),
                "state": pr.get("state", ""),
                "draft": bool(pr.get("draft")),
                "age_days": age_days,
                "days_since_update": idle_days,
                "labels": [lbl.get("name", "") for lbl in pr.get("labels", [])],
                "requested_reviewers": [
                    r.get("login", "") for r in pr.get("requested_reviewers", []) if r.get("login")
                ],
                "triage_bucket": _classify_triage_bucket(pr, idle_days),
                "url": pr.get("html_url", ""),
            }
        )

    return {
        "repo": parsed_repo.slug,
        "repo_description": repo_info.get("description") or "",
        "open_issues_and_prs_count": repo_info.get("open_issues_count"),
        "default_branch": repo_info.get("default_branch", ""),
        "filter_state": state,
        "returned_count": len(items),
        "pull_requests": items,
    }


def inspect_pr_commits(
    pr_ref: str = "",
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Inspects the commit sequence of a pull request to spot WIP/fixup commits or multi-author history.

    Args:
        pr_ref: Optional PR URL or `"owner/repo#123"`. Omit to reuse the active PR.

    Returns:
        A dict summarizing commit messages, authors, timestamps, and fixup/WIP commit alerts.
    """
    try:
        parsed_ref = _resolve_pr_ref(pr_ref, tool_context)
        raw_commits = _CLIENT.get_json(
            f"/repos/{parsed_ref.owner}/{parsed_ref.repo}/pulls/{parsed_ref.number}/commits?per_page=30"
        )
    except (ValueError, GitHubApiError) as exc:
        return {"error": str(exc)}

    summary = _summarize_commits(raw_commits, max_items=30)
    return {"pr_ref": parsed_ref.slug, **summary}


def find_related_prs(
    query: str,
    repo_ref: str = "",
    limit: int = 5,
    tool_context: Optional[ToolContext] = None,
) -> dict[str, Any]:
    """Searches pull requests in the repository for prior attempts, duplicates, or related changes.

    Args:
        query: Keywords to search (e.g. `"authentication timeout"` or `"Dockerfile"`).
        repo_ref: Optional `"owner/repo"` or URL. Omit to reuse the active repository.
        limit: Maximum matches to return (`1..15`, default `5`).

    Returns:
        A dict of matching pull requests with state, author, and URLs.
    """
    if not query.strip():
        return {"error": "Provide a non-empty search query."}
    try:
        parsed_repo = _resolve_repo_ref(repo_ref, tool_context)
        matches = _CLIENT.search_pull_requests(parsed_repo, query=query, limit=limit)
    except (ValueError, GitHubApiError) as exc:
        return {"error": str(exc)}

    return {
        "repo": parsed_repo.slug,
        "query": query,
        "matches": [
            {
                "number": item.get("number"),
                "title": item.get("title", ""),
                "state": item.get("state", ""),
                "author": (item.get("user") or {}).get("login", "unknown"),
                "updated_at": item.get("updated_at", ""),
                "url": item.get("html_url", ""),
            }
            for item in matches
        ],
    }
