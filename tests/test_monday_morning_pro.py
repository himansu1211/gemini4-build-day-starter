"""Unit tests for the `monday_morning_pro` agent package."""

import asyncio
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agents.monday_morning_pro import tools as pr_tools
from agents.monday_morning_pro.agent import (
    FALLBACK_MODEL_NAME,
    _COOLDOWN_KEY,
    _busy_response,
    _handle_transient_model_error,
    _is_transient_error,
    _route_during_cooldown,
    root_agent,
)
from agents.monday_morning_pro.github_client import (
    _TTLCache,
    extract_linked_issue_refs,
    parse_pr_ref,
    parse_repo_ref,
)
from agents.monday_morning_pro.models import RepoRef
from agents.monday_morning_pro.risk_analyzer import (
    analyze_pr_risk,
    classify_file_domains,
    is_generated_or_lockfile,
    scan_patch_additions,
    select_patches_with_budget,
    summarize_ci_checks,
)


class TestGitHubRefParsing(unittest.TestCase):
    def test_parse_pr_url_variants(self) -> None:
        cases = (
            "https://github.com/google/adk-python/pull/42",
            "https://github.com/google/adk-python/pull/42/files?diff=split#diff-1",
            "github.com/google/adk-python/pull/42/",
            "google/adk-python#42",
            "google/adk-python/pull/42",
        )
        for raw in cases:
            with self.subTest(raw=raw):
                ref = parse_pr_ref(raw)
                self.assertEqual(ref.owner, "google")
                self.assertEqual(ref.repo, "adk-python")
                self.assertEqual(ref.number, 42)
                self.assertEqual(ref.slug, "google/adk-python#42")

    def test_parse_pr_ref_rejects_invalid(self) -> None:
        for invalid in ("", "not-a-pr", "https://github.com/google/adk-python"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    parse_pr_ref(invalid)

    def test_parse_repo_ref_variants(self) -> None:
        self.assertEqual(parse_repo_ref("OSCode-Community/gemini4-build-day-starter").slug, "OSCode-Community/gemini4-build-day-starter")
        self.assertEqual(parse_repo_ref("https://github.com/google/adk-python.git").slug, "google/adk-python")
        self.assertEqual(parse_repo_ref("https://github.com/google/adk-python/pulls").slug, "google/adk-python")
        self.assertEqual(parse_repo_ref("google/adk-python#99").slug, "google/adk-python")

    def test_extract_linked_issue_refs_deduplicates_and_caps(self) -> None:
        body = "Fixes #12, resolves #12, closes org/other#77, fixed #3, fixes #4"
        refs = extract_linked_issue_refs(body, RepoRef("acme", "web"), limit=3)
        self.assertEqual(refs, [("acme", "web", 12), ("org", "other", 77), ("acme", "web", 3)])


class TestTTLCache(unittest.TestCase):
    def test_cache_eviction_and_expiry(self) -> None:
        cache = _TTLCache(ttl_seconds=0.05, max_entries=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertEqual(cache.get("a"), (False, None))
        self.assertEqual(cache.get("b"), (True, 2))
        time.sleep(0.07)
        self.assertEqual(cache.get("b"), (False, None))


class TestRiskAnalyzer(unittest.TestCase):
    def test_domain_classification_and_lockfiles(self) -> None:
        self.assertTrue(is_generated_or_lockfile("frontend/package-lock.json"))
        self.assertFalse(is_generated_or_lockfile("src/auth/jwt_verify.py"))
        self.assertIn("security_auth", classify_file_domains("src/auth/jwt_verify.py"))
        self.assertIn("tests", classify_file_domains("tests/test_auth.py"))
        self.assertIn("ci_cd", classify_file_domains(".github/workflows/deploy.yml"))

    def test_scan_patch_additions_tracks_exact_line_numbers(self) -> None:
        patch = (
            "@@ -10,2 +25,5 @@ def connect():\n"
            "     timeout = 10\n"
            "-    verify = True\n"
            "+    verify = False\n"
            "+    api_key = \"super_secret_prod_token_12345\"\n"
            "+    # TODO: rotate\n"
        )
        findings = scan_patch_additions("src/client.py", patch)
        by_cat = {f.category: f for f in findings}
        self.assertEqual(by_cat["tls_or_error_hygiene"].line_hint, "L26")
        self.assertEqual(by_cat["hardcoded_secret"].line_hint, "L27")
        self.assertEqual(by_cat["hardcoded_secret"].severity, "HIGH")
        self.assertEqual(by_cat["debug_or_todo"].line_hint, "L28")

    def test_scan_patch_ignores_placeholder_example_env(self) -> None:
        patch = "@@ -1,0 +1,1 @@\n+GOOGLE_API_KEY=\"paste-your-gemini-api-key-here\"\n"
        self.assertEqual(scan_patch_additions("config/env.py", patch), [])

    def test_patch_budget_skips_lockfile_and_prioritizes_security(self) -> None:
        files = [
            {"filename": "package-lock.json", "changes": 9000, "additions": 9000, "deletions": 0, "patch": "+" * 8000},
            {"filename": "src/auth.py", "changes": 10, "additions": 8, "deletions": 2, "patch": "@@ -1,1 +1,2 @@\n+pass"},
        ]
        selected = select_patches_with_budget(files, max_total_chars=500, max_file_chars=250)
        self.assertEqual(selected[0]["path"], "src/auth.py")
        self.assertTrue(selected[1]["is_generated_or_lockfile"])
        self.assertIn("omitted", selected[1]["patch"])

    def test_ci_summary_and_risk_report(self) -> None:
        ci = summarize_ci_checks(
            [
                {"name": "unit-tests", "status": "completed", "conclusion": "failure", "html_url": "https://x/1"},
                {"name": "lint", "status": "completed", "conclusion": "success"},
            ],
            {"statuses": []},
        )
        self.assertEqual(ci["overall_state"], "FAILING")
        self.assertEqual(ci["failed_count"], 1)

        report = analyze_pr_risk(
            pr={"state": "open", "draft": False, "merged": False, "mergeable_state": "clean"},
            files=[{"filename": "src/auth/login.py", "additions": 40, "deletions": 5, "patch": "+x = 1"}],
            ci_summary=ci,
            reviews=[],
        )
        self.assertEqual(report["merge_readiness"], "BLOCKED_BY_CI")
        self.assertTrue(report["missing_tests_warning"])
        self.assertIn(report["risk_level"], ("HIGH", "CRITICAL"))


class TestAgentWiring(unittest.TestCase):
    def test_root_agent_structure(self) -> None:
        self.assertEqual(root_agent.name, "monday_morning_pro")
        self.assertEqual(root_agent.model.model, "gemini-4-hydrogen")
        self.assertIsNotNone(root_agent.on_model_error_callback)
        self.assertGreaterEqual(len(root_agent.tools), 6)

    def test_transient_error_detection_and_fallback(self) -> None:
        self.assertTrue(_is_transient_error(RuntimeError("503 UNAVAILABLE")))
        self.assertFalse(_is_transient_error(ValueError("bad schema")))

        fake_ctx = SimpleNamespace(state={"active_pr_ref": "acme/web#7"})
        req = LlmRequest(model="gemini-4-hydrogen")
        expected = LlmResponse(
            content=types.Content(role="model", parts=[types.Part.from_text(text="fallback ok")])
        )

        async def fake_gen(fallback_req: LlmRequest, stream: bool = False):
            self.assertEqual(fallback_req.model, FALLBACK_MODEL_NAME)
            self.assertFalse(stream)
            yield expected

        with patch(
            "agents.monday_morning_pro.agent._FALLBACK_MODEL",
            SimpleNamespace(generate_content_async=fake_gen),
        ):
            res = asyncio.run(_handle_transient_model_error(fake_ctx, req, RuntimeError("503 UNAVAILABLE")))
            self.assertIs(res, expected)
            self.assertGreater(fake_ctx.state[_COOLDOWN_KEY], time.time())

            routed = asyncio.run(_route_during_cooldown(fake_ctx, req))
            self.assertIs(routed, expected)

        non_transient = asyncio.run(_handle_transient_model_error(fake_ctx, req, ValueError("bad input")))
        self.assertIsNone(non_transient)

    def test_deterministic_fallback_report_on_double_spike(self) -> None:
        fake_ctx = SimpleNamespace(state={})
        req = LlmRequest(
            model="gemini-4-helium",
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Review https://github.com/acme/api/pull/7")],
                )
            ],
        )
        mock_report = {
            "ref": "acme/api#7",
            "title": "Harden auth",
            "author": "alice",
            "head_branch": "fix/auth",
            "base_branch": "main",
            "totals": {"changed_files": 1, "additions": 10, "deletions": 2},
            "ci_status": {"overall_state": "PASSING", "passed_count": 2, "failed_count": 0, "pending_count": 0},
            "commit_summary": {"commit_count": 1},
            "risk_report": {
                "merge_readiness": "NEEDS_REVIEW",
                "risk_level": "MEDIUM",
                "risk_score": 25,
                "estimated_review_minutes": 4,
                "risk_factors": ["Modifies auth code."],
            },
            "files": [{"path": "src/auth.py", "additions": 10, "deletions": 2, "domains": ["security_auth"]}],
        }
        with patch("agents.monday_morning_pro.agent.inspect_pull_request", return_value=mock_report):
            resp = _busy_response(fake_ctx, req)
        text = resp.content.parts[0].text
        self.assertIn("Harden auth", text)
        self.assertIn("PASSING", text)
        self.assertIn("src/auth.py", text)


class TestToolsWithSessionContext(unittest.TestCase):
    def test_inspect_and_follow_up_reuse_session_state(self) -> None:
        fake_bundle = {
            "pr": {
                "title": "Fix token check",
                "user": {"login": "alice"},
                "state": "open",
                "draft": False,
                "merged": False,
                "base": {"ref": "main", "sha": "base111"},
                "head": {"ref": "fix/auth", "sha": "head222"},
                "created_at": "2026-12-18T10:00:00Z",
                "updated_at": "2026-12-19T06:00:00Z",
                "labels": [{"name": "security"}],
                "requested_reviewers": [{"login": "bob"}],
                "changed_files": 1,
                "additions": 3,
                "deletions": 1,
                "commits": 1,
                "body": "Fixes #10",
                "html_url": "https://github.com/acme/api/pull/42",
            },
            "files": [
                {
                    "filename": "src/auth.py",
                    "status": "modified",
                    "additions": 3,
                    "deletions": 1,
                    "changes": 4,
                    "patch": "@@ -1,1 +1,2 @@\n+verify_token()",
                }
            ],
            "reviews": [],
            "review_comments": [],
            "commits": [
                {"sha": "head2222", "commit": {"message": "WIP: quick auth check", "author": {"name": "alice"}}}
            ],
            "check_runs": [{"name": "pytest", "status": "completed", "conclusion": "success"}],
            "checks_warning": None,
            "combined_status": {},
            "linked_issues": [{"ref": "acme/api#10", "title": "Auth bypass", "state": "open"}],
        }
        fake_ctx = SimpleNamespace(state={})

        with (
            patch.object(pr_tools._CLIENT, "fetch_pr_bundle", return_value=fake_bundle),
            patch.object(
                pr_tools._CLIENT,
                "get_json",
                return_value=[{"sha": "head2222", "commit": {"message": "Fix token check", "author": {"name": "alice"}}}],
            ) as mock_get_json,
            patch.object(
                pr_tools._CLIENT,
                "fetch_file_at_ref",
                return_value=("line1\nline2\n", False),
            ) as mock_fetch_file,
        ):
            report = pr_tools.inspect_pull_request("https://github.com/acme/api/pull/42", tool_context=fake_ctx)
            self.assertEqual(report["ref"], "acme/api#42")
            self.assertEqual(report["commit_summary"]["commit_count"], 1)
            self.assertEqual(len(report["commit_summary"]["wip_or_fixup_commits"]), 1)
            self.assertEqual(fake_ctx.state["active_pr_ref"], "acme/api#42")
            self.assertEqual(fake_ctx.state["active_repo_ref"], "acme/api")

            file_res = pr_tools.read_pr_file_context("src/auth.py", tool_context=fake_ctx)
            self.assertEqual(file_res["sha"], "head222")
            mock_fetch_file.assert_called_once()
            mock_get_json.assert_not_called()

            commits = pr_tools.inspect_pr_commits("", tool_context=fake_ctx)
            self.assertEqual(commits["pr_ref"], "acme/api#42")
            self.assertEqual(commits["commit_count"], 1)


if __name__ == "__main__":
    unittest.main()
