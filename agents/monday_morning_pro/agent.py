"""Track 1 (Pro): Monday Morning Engineering PR Review & Triage Agent."""

import re
import time
from typing import Optional

from google.adk.agents import Agent
from google.adk.agents.context import Context
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

from .tools import (
    find_related_prs,
    inspect_pr_commits,
    inspect_pull_request,
    read_pr_file_context,
    triage_repo_pull_requests,
)

MODEL_NAME = "gemini-4-hydrogen"
FALLBACK_MODEL_NAME = "gemini-4-helium"
_COOLDOWN_KEY = "hydrogen_cooldown_until"
_COOLDOWN_SECONDS = 120.0

_PR_TOKEN_RE = re.compile(
    r"(?:https?://(?:www\.)?github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/\d+(?:[^\s]*)?|"
    r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+#\d+)",
    re.IGNORECASE,
)
_REPO_TOKEN_RE = re.compile(
    r"(?:https?://(?:www\.)?github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|"
    r"\b[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\b)",
    re.IGNORECASE,
)

_PRIMARY_RETRY_OPTIONS = types.HttpRetryOptions(attempts=1)
_FALLBACK_RETRY_OPTIONS = types.HttpRetryOptions(attempts=1)

_RESILIENT_MODEL = Gemini(
    model=MODEL_NAME,
    retry_options=_PRIMARY_RETRY_OPTIONS,
    client_kwargs={"http_options": types.HttpOptions(timeout=18_000)},
)

_FALLBACK_MODEL = Gemini(
    model=FALLBACK_MODEL_NAME,
    retry_options=_FALLBACK_RETRY_OPTIONS,
    client_kwargs={"http_options": types.HttpOptions(timeout=25_000)},
)


def _is_transient_error(error: Exception) -> bool:
    status_code = getattr(error, "code", None)
    message = str(error)
    return status_code in (429, 500, 502, 503, 504) or any(
        code in message
        for code in ("503", "429", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED")
    )


def _latest_user_text(llm_request: LlmRequest) -> str:
    for content in reversed(llm_request.contents or []):
        if content.role == "user" and content.parts:
            texts = [part.text for part in content.parts if getattr(part, "text", None)]
            if texts:
                return "\n".join(texts)
    return ""


def _deterministic_fallback_report(
    callback_context: Context,
    llm_request: LlmRequest,
) -> Optional[str]:
    """Builds a grounded static PR/triage briefing if all Gemini endpoints spike with 503/429."""
    user_text = _latest_user_text(llm_request)
    pr_match = _PR_TOKEN_RE.search(user_text)
    if pr_match:
        report = inspect_pull_request(pr_match.group(0), tool_context=callback_context)  # type: ignore[arg-type]
        if "error" in report:
            return None
        risk = report["risk_report"]
        ci = report["ci_status"]
        commits = report["commit_summary"]
        lines = [
            f"### {report['title']} (`{report['ref']}`)",
            "*Gemini 4 endpoints hit a temporary capacity spike; generated instant deterministic GitHub report.*",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Author | `{report['author']}` |",
            f"| Branches | `{report['head_branch']}` -> `{report['base_branch']}` |",
            f"| Readiness | `{risk['merge_readiness']}` |",
            f"| Risk | `{risk['risk_level']}` (`{risk['risk_score']}/100`) |",
            f"| Est. Review | `~{risk['estimated_review_minutes']} min` |",
            f"| CI Status | `{ci['overall_state']}` ({ci['passed_count']} passed, {ci['failed_count']} failed, {ci['pending_count']} pending) |",
            f"| Diff / Commits | `{report['totals']['changed_files']}` files (`+{report['totals']['additions']} / -{report['totals']['deletions']}`), `{commits['commit_count']}` commit(s) |",
            "",
            "**Risk Factors:** " + (", ".join(risk["risk_factors"]) or "None flagged."),
        ]
        if report["files"]:
            lines.append("")
            lines.append("**Top Changed Files:**")
            for f in report["files"][:8]:
                lines.append(f"- `{f['path']}` (`+{f['additions']} / -{f['deletions']}`, `{', '.join(f['domains'])}`)")
        return "\n".join(lines)

    repo_match = _REPO_TOKEN_RE.search(user_text)
    if repo_match:
        triage = triage_repo_pull_requests(repo_match.group(0), limit=5, tool_context=callback_context)  # type: ignore[arg-type]
        if "error" in triage:
            return None
        lines = [
            f"### Monday Morning Triage — `{triage['repo']}`",
            "*Gemini 4 endpoints hit a temporary capacity spike; generated instant deterministic triage table.*",
            "",
            "| # | Title | Author | Bucket | Age / Idle |",
            "|---|---|---|---|---|",
        ]
        for item in triage["pull_requests"]:
            lines.append(
                f"| #{item['number']} | [{item['title']}]({item['url']}) | `{item['author']}` | `{item['triage_bucket']}` | {item['age_days']}d / {item['days_since_update']}d |"
            )
        if not triage["pull_requests"]:
            lines.append("| — | No open pull requests found | — | — | — |")
        return "\n".join(lines)

    return None


def _busy_response(
    callback_context: Context,
    llm_request: Optional[LlmRequest] = None,
) -> LlmResponse:
    if llm_request is not None:
        fallback_md = _deterministic_fallback_report(callback_context, llm_request)
        if fallback_md:
            return LlmResponse(
                content=types.Content(role="model", parts=[types.Part.from_text(text=fallback_md)])
            )

    active_pr = callback_context.state.get("active_pr_ref")
    context_note = f" (Active PR context `{active_pr}` is preserved.)" if active_pr else ""
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=(
                        "Gemini 4 models are temporarily busy (`503/429` capacity spike) after automatic "
                        f"retries.{context_note} Please re-send your message in a few seconds."
                    )
                )
            ],
        )
    )


async def _call_fallback_model(
    callback_context: Context,
    llm_request: LlmRequest,
) -> LlmResponse:
    fallback_request = llm_request.model_copy(update={"model": FALLBACK_MODEL_NAME})
    try:
        async for fallback_response in _FALLBACK_MODEL.generate_content_async(
            fallback_request, stream=False
        ):
            return fallback_response
    except Exception as fallback_exc:
        if _is_transient_error(fallback_exc):
            return _busy_response(callback_context, llm_request)
        raise
    return _busy_response(callback_context, llm_request)


async def _route_during_cooldown(
    callback_context: Context,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """Skips `gemini-4-hydrogen` briefly during a 120s spike window to avoid repeat 503 stalls."""
    cooldown_until = float(callback_context.state.get(_COOLDOWN_KEY, 0.0) or 0.0)
    if time.time() < cooldown_until and llm_request.model != FALLBACK_MODEL_NAME:
        return await _call_fallback_model(callback_context, llm_request)
    return None


async def _handle_transient_model_error(
    callback_context: Context,
    llm_request: LlmRequest,
    error: Exception,
) -> Optional[LlmResponse]:
    """Trips a 120s cooldown and fails over to `gemini-4-helium` on 503/429/504 errors."""
    if not _is_transient_error(error):
        return None

    if llm_request.model != FALLBACK_MODEL_NAME:
        callback_context.state[_COOLDOWN_KEY] = time.time() + _COOLDOWN_SECONDS
        return await _call_fallback_model(callback_context, llm_request)

    return _busy_response(callback_context, llm_request)


security_auditor = Agent(
    name="security_and_architecture_auditor",
    model=_RESILIENT_MODEL,
    description=(
        "Specialist code auditor that performs an adversarial security, reliability, and "
        "edge-case review on PR patches or full file context passed to it."
    ),
    instruction=(
        "You are a principal security & reliability engineer reviewing a pull request diff.\n"
        "Analyze ONLY the code, paths, and facts provided in the prompt—never invent unseen code.\n"
        "Return a concise structured audit covering:\n"
        "1. Auth, injection, SSRF, secret exposure, or unsafe deserialization/execution risks.\n"
        "2. Concurrency, error-handling, resource-leak, or backward-compatibility regressions.\n"
        "3. Concrete GitHub inline review comment suggestions with exact file path and line hints."
    ),
    before_model_callback=_route_during_cooldown,
    on_model_error_callback=_handle_transient_model_error,
)

root_agent = Agent(
    name="monday_morning_pro",
    model=_RESILIENT_MODEL,
    description=(
        "Monday Morning Engineering Copilot: reviews GitHub pull requests with CI checks, "
        "static risk scoring, linked issue context, and repo-wide PR triage."
    ),
    instruction=(
        "You are **Monday Morning Pro**, a senior staff engineer helping a team review GitHub pull requests "
        "and triage their Monday morning backlog with speed and precision.\n\n"
        "## Core Grounding Rules\n"
        "- NEVER invent file paths, symbol names, code lines, CI checks, or test results not present in tool outputs.\n"
        "- If a tool returns an error or partial data (e.g., private repo, rate limit, truncated diff), state it clearly "
        "and offer `read_pr_file_context` when deeper inspection is helpful.\n\n"
        "## Fast, Clean Output Typography\n"
        "1. **Single PR Review** (user pastes a PR URL or `owner/repo#123`): Call `inspect_pull_request` once — it already "
        "includes CI status, static risk scoring, linked issues, existing review threads, AND `commit_summary` (so do NOT "
        "call `inspect_pr_commits` separately unless the user specifically asks for full >10 commit history).\n"
        "   Format the response cleanly:\n"
        "   - **Header Table:** A compact Markdown table (`PR`, `Author`, `Branches`, `Readiness`, `Risk`, `CI`, `Est. Review`, `Linked Issues`).\n"
        "   - **TL;DR:** Two crisp sentences summarizing what changed and whether it addresses its linked issue.\n"
        "   - **Risk, Commits & Reviewer Signals:** Bullet summary of `risk_factors`, `static_findings` (`file:line`), "
        "`commit_summary` highlights/WIP warnings, and existing reviewer verdicts.\n"
        "   - **Key Changes by File:** Logical file groups with `+add / -del` counts; skip generated/lockfile noise unless risky.\n"
        "   - **Reviewer Action Items:** 2–4 concrete, numbered checks or ready-to-paste inline comments.\n"
        "2. **Repo Triage / Monday Catch-Up** (user passes `owner/repo` or repo URL): Call `triage_repo_pull_requests` "
        "and present a priority-ranked Markdown table (`#`, `Title`, `Author`, `Bucket`, `Age / Idle`, `Link`) plus a brief "
        "\"Review First\" recommendation.\n"
        "3. **Follow-ups** (\"inspect that file\", \"search similar PRs\", \"deep security audit\"):\n"
        "   - Use `read_pr_file_context`, `inspect_pr_commits`, or `find_related_prs` (they remember the active PR/repo).\n"
        "   - Call `security_and_architecture_auditor` when the user asks for an adversarial security/architecture deep dive "
        "or ready-to-paste review comments, passing the fetched patches/file slices."
    ),
    tools=[
        inspect_pull_request,
        read_pr_file_context,
        triage_repo_pull_requests,
        inspect_pr_commits,
        find_related_prs,
        AgentTool(agent=security_auditor),
    ],
    before_model_callback=_route_during_cooldown,
    on_model_error_callback=_handle_transient_model_error,
)
