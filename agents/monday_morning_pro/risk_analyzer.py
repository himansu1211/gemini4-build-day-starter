"""Deterministic static risk analysis, CI summarization, and patch budgeting."""

from collections import Counter
from dataclasses import dataclass
import re
from typing import Any, Literal

from .models import MergeReadiness, RiskFinding, RiskLevel

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

_GENERATED_OR_LOCK_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|uv\.lock|Cargo\.lock|Pipfile\.lock|Gemfile\.lock|composer\.lock|go\.sum)$",
        r"\.(min\.js|min\.css|map|pb\.go|svg|png|jpg|jpeg|webp|ico|woff2?|pdf|lock)$",
        r"(^|/)(dist|build|vendor|node_modules|\.next)/",
    )
)

_DOMAIN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "security_auth",
        re.compile(
            r"(auth|oauth|jwt|token|session|secret|cred|rbac|acl|permission|crypto|tls|ssl|cors|security)",
            re.IGNORECASE,
        ),
    ),
    (
        "ci_cd",
        re.compile(r"(^|/)\.github/workflows/|Jenkinsfile|\.gitlab-ci\.ya?ml|\.circleci/", re.IGNORECASE),
    ),
    (
        "infrastructure",
        re.compile(
            r"(Dockerfile|docker-compose|cloudbuild|\.tf$|\.tfvars$|k8s/|helm/|deploy.*\.sh$|setup\.sh$)",
            re.IGNORECASE,
        ),
    ),
    (
        "database_migration",
        re.compile(r"(migration|alembic|prisma/migrations|flyway|liquibase|\.sql$)", re.IGNORECASE),
    ),
    (
        "dependencies",
        re.compile(
            r"(^|/)(requirements.*\.txt|pyproject\.toml|setup\.py|setup\.cfg|package\.json|go\.mod|Cargo\.toml|Gemfile|pom\.xml|build\.gradle)$",
            re.IGNORECASE,
        ),
    ),
    (
        "tests",
        re.compile(
            r"(^|/)(tests?|__tests__|spec)/|(_test\.py|\.test\.[jt]sx?|\.spec\.[jt]sx?|test_[^/]+\.py)$",
            re.IGNORECASE,
        ),
    ),
    (
        "documentation",
        re.compile(r"\.(md|rst|txt)$|(^|/)(README|CHANGELOG|LICENSE|docs/)", re.IGNORECASE),
    ),
    (
        "api_interface",
        re.compile(r"(router|routes|endpoint|controller|handler|schema|openapi|graphql|proto)", re.IGNORECASE),
    ),
)

_SOURCE_CODE_EXTENSIONS = (
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".cs",
    ".rb",
    ".php",
    ".cpp",
    ".c",
    ".sh",
)

_DOMAIN_PRIORITY_WEIGHT: dict[str, int] = {
    "security_auth": 100,
    "database_migration": 90,
    "ci_cd": 85,
    "infrastructure": 80,
    "api_interface": 70,
    "dependencies": 60,
    "source_code": 50,
    "tests": 25,
    "documentation": 10,
    "other": 15,
}


@dataclass(frozen=True, slots=True)
class _LineRule:
    severity: Literal["LOW", "MEDIUM", "HIGH"]
    category: str
    pattern: re.Pattern[str]
    message: str
    ignore_in_tests: bool = False


_LINE_RULES: tuple[_LineRule, ...] = (
    _LineRule(
        severity="HIGH",
        category="hardcoded_secret",
        pattern=re.compile(
            r"(AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|gh[pousr]_[A-Za-z0-9]{20,}|"
            r"sk-[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
        ),
        message="Looks like a hardcoded credential or private key material.",
    ),
    _LineRule(
        severity="HIGH",
        category="hardcoded_secret",
        pattern=re.compile(
            r"""\b(?:api_?key|secret_?key|access_?token|password)\s*[:=]\s*["'](?!paste-|your-|example|dummy|test|changeme|<)[A-Za-z0-9_\-./+=]{12,}["']""",
            re.IGNORECASE,
        ),
        message="Potential hardcoded secret or password literal assigned directly.",
        ignore_in_tests=True,
    ),
    _LineRule(
        severity="HIGH",
        category="unsafe_execution",
        pattern=re.compile(
            r"\b(?:eval|exec|os\.system|pickle\.loads)\s*\(|subprocess\.[A-Za-z_]+\([^)]*shell\s*=\s*True|dangerouslySetInnerHTML"
        ),
        message="Dynamic code/shell execution or unsafe deserialization pattern introduced.",
        ignore_in_tests=True,
    ),
    _LineRule(
        severity="MEDIUM",
        category="tls_or_error_hygiene",
        pattern=re.compile(r"verify\s*=\s*False|\bexcept\s*:|\bssl\._create_unverified_context\b"),
        message="Disables TLS verification or uses a bare `except:` clause.",
        ignore_in_tests=True,
    ),
    _LineRule(
        severity="LOW",
        category="debug_or_todo",
        pattern=re.compile(r"\b(?:TODO|FIXME|XXX|HACK)\b|\b(?:breakpoint|pdb\.set_trace)\s*\("),
        message="Contains unresolved TODO/FIXME marker or debugger breakpoint.",
    ),
)


def is_generated_or_lockfile(path: str) -> bool:
    """Returns True if `path` is a lockfile, minified bundle, binary asset, or build artifact."""
    return any(pattern.search(path) for pattern in _GENERATED_OR_LOCK_PATTERNS)


def classify_file_domains(path: str) -> tuple[str, ...]:
    """Classifies a file path into one or more semantic engineering domains."""
    matched = [name for name, pattern in _DOMAIN_RULES if pattern.search(path)]
    if not matched:
        if path.lower().endswith(_SOURCE_CODE_EXTENSIONS):
            return ("source_code",)
        return ("other",)
    if "tests" not in matched and "documentation" not in matched and path.lower().endswith(_SOURCE_CODE_EXTENSIONS):
        matched.append("source_code")
    return tuple(matched)


def scan_patch_additions(path: str, patch: str) -> list[RiskFinding]:
    """Scans added (`+`) lines in a unified diff patch for static risk and hygiene signals."""
    if not patch or is_generated_or_lockfile(path):
        return []

    in_test = "tests" in classify_file_domains(path)
    findings: list[RiskFinding] = []
    new_line = 0

    for raw_line in patch.splitlines():
        hunk_match = _HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            new_line = int(hunk_match.group(1))
            continue

        if raw_line.startswith(("+++", "---", "\\ No newline")):
            continue

        if raw_line.startswith("+"):
            added_code = raw_line[1:]
            for rule in _LINE_RULES:
                if rule.ignore_in_tests and in_test:
                    continue
                if rule.pattern.search(added_code):
                    findings.append(
                        RiskFinding(
                            severity=rule.severity,
                            category=rule.category,
                            file_path=path,
                            line_hint=f"L{new_line}" if new_line > 0 else "diff",
                            message=rule.message,
                            in_test_file=in_test,
                        )
                    )
            new_line += 1
        elif not raw_line.startswith("-"):
            new_line += 1

    return findings


def summarize_ci_checks(
    check_runs: list[dict[str, Any]],
    combined_status: dict[str, Any],
) -> dict[str, Any]:
    """Summarizes GitHub Check Runs and legacy commit statuses into a concise CI verdict."""
    passed: list[str] = []
    failed: list[dict[str, str]] = []
    pending: list[str] = []
    skipped: list[str] = []

    for run in check_runs or []:
        name = run.get("name") or "unnamed-check"
        status = (run.get("status") or "").lower()
        conclusion = (run.get("conclusion") or "").lower()
        if status != "completed":
            pending.append(name)
        elif conclusion in {"success", "neutral"}:
            passed.append(name)
        elif conclusion in {"skipped"}:
            skipped.append(name)
        else:
            failed.append(
                {
                    "name": name,
                    "conclusion": conclusion or "failed",
                    "url": run.get("html_url") or "",
                }
            )

    for status_item in (combined_status or {}).get("statuses") or []:
        ctx = status_item.get("context") or "status"
        state = (status_item.get("state") or "").lower()
        if state == "success" and ctx not in passed:
            passed.append(ctx)
        elif state == "pending" and ctx not in pending:
            pending.append(ctx)
        elif state in {"failure", "error"}:
            failed.append(
                {
                    "name": ctx,
                    "conclusion": state,
                    "url": status_item.get("target_url") or "",
                }
            )

    if failed:
        overall = "FAILING"
    elif pending:
        overall = "PENDING"
    elif passed:
        overall = "PASSING"
    elif skipped:
        overall = "SKIPPED_ONLY"
    else:
        overall = "NONE_REPORTED"

    return {
        "overall_state": overall,
        "passed_count": len(passed),
        "failed_count": len(failed),
        "pending_count": len(pending),
        "skipped_count": len(skipped),
        "failing_checks": failed[:10],
        "pending_checks": pending[:10],
        "passed_checks_sample": passed[:10],
    }


def _file_priority(file_entry: dict[str, Any]) -> tuple[int, int]:
    path = file_entry.get("filename") or ""
    if is_generated_or_lockfile(path):
        return (0, 0)
    domains = classify_file_domains(path)
    max_weight = max(_DOMAIN_PRIORITY_WEIGHT.get(domain, 15) for domain in domains)
    churn = int(file_entry.get("changes") or 0)
    return (max_weight, churn)


def select_patches_with_budget(
    files: list[dict[str, Any]],
    max_total_chars: int = 12_000,
    max_file_chars: int = 2_400,
) -> list[dict[str, Any]]:
    """Orders changed files by review priority and allocates patch excerpts within budget."""
    ordered = sorted(files, key=_file_priority, reverse=True)
    remaining_budget = max_total_chars
    results: list[dict[str, Any]] = []

    for item in ordered:
        path = item.get("filename") or ""
        domains = list(classify_file_domains(path))
        generated = is_generated_or_lockfile(path)
        raw_patch = item.get("patch") or ""

        if generated:
            patch_excerpt = "[generated or lockfile diff omitted for clarity]"
            truncated = bool(raw_patch)
        elif not raw_patch:
            patch_excerpt = "[binary or large GitHub diff unavailable via API]"
            truncated = False
        elif remaining_budget <= 0:
            patch_excerpt = "[patch omitted: prompt diff budget reached; use read_pr_file_context to inspect]"
            truncated = True
        else:
            allowance = min(max_file_chars, remaining_budget)
            truncated = len(raw_patch) > allowance
            patch_excerpt = raw_patch[:allowance]
            if truncated:
                patch_excerpt += "\n... [diff truncated; call read_pr_file_context for full file]"
            remaining_budget -= min(len(raw_patch), allowance)

        results.append(
            {
                "path": path,
                "status": item.get("status", "modified"),
                "additions": int(item.get("additions") or 0),
                "deletions": int(item.get("deletions") or 0),
                "domains": domains,
                "is_generated_or_lockfile": generated,
                "patch_truncated": truncated,
                "patch": patch_excerpt,
            }
        )

    return results


def _determine_merge_readiness(
    pr: dict[str, Any],
    ci_summary: dict[str, Any],
    reviews: list[dict[str, Any]],
) -> MergeReadiness:
    if pr.get("merged"):
        return "MERGED"
    if pr.get("state") == "closed":
        return "CLOSED"
    if pr.get("draft"):
        return "DRAFT"
    if pr.get("mergeable_state") == "dirty" or pr.get("mergeable") is False:
        return "CONFLICTS"
    if ci_summary["overall_state"] == "FAILING":
        return "BLOCKED_BY_CI"

    latest_by_reviewer: dict[str, str] = {}
    for rev in reviews or []:
        user = (rev.get("user") or {}).get("login")
        state = (rev.get("state") or "").upper()
        if user and state in {"APPROVED", "CHANGES_REQUESTED"}:
            latest_by_reviewer[user] = state

    verdicts = set(latest_by_reviewer.values())
    if "CHANGES_REQUESTED" in verdicts:
        return "CHANGES_REQUESTED"
    if "APPROVED" in verdicts and ci_summary["overall_state"] in {"PASSING", "NONE_REPORTED", "SKIPPED_ONLY"}:
        return "READY"
    return "NEEDS_REVIEW"


def _score_to_level(score: int) -> RiskLevel:
    if score >= 70:
        return "CRITICAL"
    if score >= 45:
        return "HIGH"
    if score >= 20:
        return "MEDIUM"
    return "LOW"


def analyze_pr_risk(
    pr: dict[str, Any],
    files: list[dict[str, Any]],
    ci_summary: dict[str, Any],
    reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    """Produces a deterministic static risk report and merge-readiness assessment."""
    domain_counts: Counter[str] = Counter()
    all_findings: list[RiskFinding] = []
    non_generated_churn = 0
    non_generated_files = 0
    source_code_changed = False
    tests_changed = False

    for file_item in files:
        path = file_item.get("filename") or ""
        domains = classify_file_domains(path)
        for domain in domains:
            domain_counts[domain] += 1

        if "tests" in domains:
            tests_changed = True
        if any(d in domains for d in ("source_code", "api_interface", "security_auth")):
            source_code_changed = True

        if not is_generated_or_lockfile(path):
            non_generated_files += 1
            non_generated_churn += int(file_item.get("additions") or 0) + int(file_item.get("deletions") or 0)
            all_findings.extend(scan_patch_additions(path, file_item.get("patch") or ""))

    score = 0
    risk_factors: list[str] = []

    if non_generated_churn > 800 or non_generated_files > 20:
        score += 20
        risk_factors.append(f"Large blast radius: {non_generated_files} non-generated files ({non_generated_churn} changed lines).")
    elif non_generated_churn > 250 or non_generated_files > 8:
        score += 10
        risk_factors.append(f"Moderate diff size: {non_generated_files} non-generated files ({non_generated_churn} changed lines).")

    sensitive_bumps: tuple[tuple[str, int, str], ...] = (
        ("security_auth", 22, "Modifies authentication, security, or permissions code."),
        ("database_migration", 20, "Includes database schema or migration changes."),
        ("ci_cd", 15, "Modifies CI/CD workflow definitions."),
        ("infrastructure", 15, "Modifies deployment, Docker, or infrastructure configuration."),
        ("dependencies", 10, "Updates project dependencies or package manifests."),
    )
    for domain_key, weight, label in sensitive_bumps:
        if domain_counts.get(domain_key, 0) > 0:
            score += weight
            risk_factors.append(f"{label} ({domain_counts[domain_key]} file(s))")

    missing_tests_warning = source_code_changed and not tests_changed
    if missing_tests_warning:
        score += 12
        risk_factors.append("Production source files changed with no test files added or updated.")

    if ci_summary["overall_state"] == "FAILING":
        score += 25
        failing_names = ", ".join(c["name"] for c in ci_summary["failing_checks"][:3])
        risk_factors.append(f"CI is failing ({failing_names}).")

    if pr.get("mergeable_state") == "dirty" or pr.get("mergeable") is False:
        score += 15
        risk_factors.append("Branch currently has merge conflicts with the base branch.")

    high_findings = [f for f in all_findings if f.severity == "HIGH"]
    med_findings = [f for f in all_findings if f.severity == "MEDIUM"]
    if high_findings:
        score += min(30, 18 * len(high_findings))
        risk_factors.append(f"Static scan flagged {len(high_findings)} high-severity pattern(s) in added lines.")
    elif med_findings:
        score += min(15, 7 * len(med_findings))
        risk_factors.append(f"Static scan flagged {len(med_findings)} medium-severity hygiene pattern(s).")

    clamped_score = min(100, score)
    estimated_minutes = max(2, min(60, 2 + non_generated_files + non_generated_churn // 90))
    merge_readiness = _determine_merge_readiness(pr, ci_summary, reviews)

    return {
        "risk_score": clamped_score,
        "risk_level": _score_to_level(clamped_score),
        "merge_readiness": merge_readiness,
        "estimated_review_minutes": estimated_minutes,
        "non_generated_files_changed": non_generated_files,
        "non_generated_lines_changed": non_generated_churn,
        "missing_tests_warning": missing_tests_warning,
        "domains_touched": dict(domain_counts),
        "risk_factors": risk_factors,
        "static_findings": [f.to_dict() for f in all_findings[:20]],
    }
