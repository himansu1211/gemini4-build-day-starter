"""Typed domain models for the Monday Morning PR Review & Triage agent."""

from dataclasses import asdict, dataclass
from typing import Any, Literal

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
MergeReadiness = Literal[
    "READY",
    "NEEDS_REVIEW",
    "BLOCKED_BY_CI",
    "CHANGES_REQUESTED",
    "CONFLICTS",
    "DRAFT",
    "MERGED",
    "CLOSED",
]


@dataclass(frozen=True, slots=True)
class RepoRef:
    """Canonical reference to a GitHub repository."""

    owner: str
    repo: str

    @property
    def slug(self) -> str:
        """Returns the repository slug in `owner/repo` format."""
        return f"{self.owner}/{self.repo}"

    @property
    def html_url(self) -> str:
        """Returns the canonical GitHub web URL for the repository."""
        return f"https://github.com/{self.owner}/{self.repo}"


@dataclass(frozen=True, slots=True)
class PullRequestRef:
    """Canonical reference to a GitHub pull request."""

    owner: str
    repo: str
    number: int

    @property
    def repo_ref(self) -> RepoRef:
        """Returns the parent repository reference."""
        return RepoRef(owner=self.owner, repo=self.repo)

    @property
    def slug(self) -> str:
        """Returns the pull request identifier in `owner/repo#number` format."""
        return f"{self.owner}/{self.repo}#{self.number}"

    @property
    def html_url(self) -> str:
        """Returns the canonical GitHub web URL for the pull request."""
        return f"https://github.com/{self.owner}/{self.repo}/pull/{self.number}"


@dataclass(frozen=True, slots=True)
class RiskFinding:
    """A single deterministic static-analysis finding on an added diff line."""

    severity: Literal["LOW", "MEDIUM", "HIGH"]
    category: str
    file_path: str
    line_hint: str
    message: str
    in_test_file: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serializes the finding to a JSON-friendly dictionary."""
        return asdict(self)
