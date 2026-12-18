"""Tests for the github-activity-digest workflow.

Pure helpers are tested directly; the fetch activities are tested against a fake
ConnectorClient; the workflow orchestration runs on the in-memory test worker with
mocked activities (no network, no credentials).
"""

import asyncio
import json
from datetime import timedelta

import pytest

import mistralai.workflows as workflows
from mistralai.workflows.testing import create_test_worker
from mistralai.workflows.testing.fixtures import WorkflowEnvironment
from worker.workflows.github_activity_digest import (
    DigestInput,
    GitHubActivityDigestWorkflow,
    PullRequestInfo,
    SummariesBatch,
    SummarizedPullRequest,
    _format_short_message,
    _extract_tool_items,
    _format_digest,
    _parse_repo,
    _parse_retry_after,
    _parse_since,
    _list_merged_pull_requests,
    _list_pending_pull_requests,
)

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=10)


def _tool_result(items: list[dict]) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(items)}]}


def _raw_pr(number: int, **overrides: object) -> dict:
    raw = {
        "number": number,
        "title": f"PR {number}",
        "body": f"Body {number}",
        "html_url": f"https://github.com/acme/widgets/pull/{number}",
        "user": {"login": "octocat"},
        "draft": False,
        "merged_at": None,
        "updated_at": "2025-06-01T12:00:00Z",
        "created_at": "2025-05-01T12:00:00Z",
    }
    raw.update(overrides)
    return raw


class FakeConnectorClient:
    """Stands in for ConnectorClient: serves canned list_pull_requests pages."""

    def __init__(self, pages: dict[int, list[dict]]) -> None:
        self.pages = pages
        self.calls: list[dict] = []

    async def call_tool(self, tool_name: str, arguments: dict | None = None) -> dict:
        assert tool_name == "list_pull_requests"
        assert arguments is not None
        self.calls.append(arguments)
        return _tool_result(self.pages.get(arguments["page"], []))


class TestPureHelpers:
    def test_parse_repo_accepts_owner_name(self) -> None:
        assert _parse_repo("sofa-framework/sofa") == ("sofa-framework", "sofa")

    @pytest.mark.parametrize("value", ["sofa", "a/b/c", "", "owner/re po"])
    def test_parse_repo_rejects_invalid(self, value: str) -> None:
        with pytest.raises(workflows.WorkflowError):
            _parse_repo(value)

    def test_parse_since_accepts_iso_date(self) -> None:
        assert _parse_since("2025-01-31") == "2025-01-31"

    @pytest.mark.parametrize("value", ["31-01-2025", "2025-02-30", "2025-1-1", ""])
    def test_parse_since_rejects_invalid(self, value: str) -> None:
        with pytest.raises(workflows.WorkflowError):
            _parse_since(value)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, 1.0),
            ("2.5", 2.5),
            ("0", 0.0),
            ("abc", 1.0),
            ("-3", 0.0),
        ],
    )
    def test_parse_retry_after(self, value: str | None, expected: float) -> None:
        assert _parse_retry_after(value) == expected

    def test_extract_tool_items_reads_bare_list(self) -> None:
        assert _extract_tool_items(_tool_result([{"number": 1}])) == [{"number": 1}]

    def test_extract_tool_items_reads_items_wrapper(self) -> None:
        result = {"content": [{"type": "text", "text": json.dumps({"items": [{"number": 2}]})}]}
        assert _extract_tool_items(result) == [{"number": 2}]

    @pytest.mark.parametrize(
        "result",
        [
            {},
            {"content": []},
            {"content": [{"type": "text", "text": "not json"}]},
            {"content": [{"type": "text", "text": json.dumps({"nope": 1})}]},
        ],
    )
    def test_extract_tool_items_rejects_malformed(self, result: dict) -> None:
        with pytest.raises(workflows.WorkflowError):
            _extract_tool_items(result)

    def test_format_short_message(self) -> None:
        message = _format_short_message("acme/widgets", "2025-06-01", 3, 5)
        assert "acme/widgets" in message
        assert "2025-06-01" in message
        assert "3 PRs fusionnées, 5 en attente de revue" in message
        assert "pièce jointe" in message
        assert len(message) < 2000

    def test_format_digest_sections_links_and_summaries(self) -> None:
        merged = [
            PullRequestInfo(
                number=1, title="Add feature", url="https://x/1", merged_at="2025-06-01T00:00:00Z"
            )
        ]
        pending = [PullRequestInfo(number=2, title="Fix bug", url="https://x/2")]
        digest = _format_digest("acme/widgets", "2025-01-01", merged, pending, {1: "Ajoute une feature."})
        assert "acme/widgets" in digest
        assert "2025-01-01" in digest
        assert "**PRs fusionnées (1)**" in digest
        assert "• #1 — Ajoute une feature. — https://x/1" in digest
        assert "**PRs en attente de revue (1)**" in digest
        assert "• #2 — Fix bug — https://x/2" in digest  # title fallback when no summary

    def test_format_digest_empty_sections(self) -> None:
        digest = _format_digest("acme/widgets", "2025-01-01", [], [], {})
        assert "Aucune PR fusionnée depuis cette date." in digest
        assert "Aucune PR en attente de revue." in digest


class TestFetchActivities:
    async def test_merged_filters_by_merge_date_and_stops_on_older_page(self) -> None:
        from worker.workflows.github_activity_digest import PAGE_SIZE

        fillers = [
            _raw_pr(100 + index, merged_at=None, updated_at="2025-06-05T00:00:00Z")
            for index in range(PAGE_SIZE - 3)
        ]
        client = FakeConnectorClient(
            {
                1: [
                    _raw_pr(1, merged_at="2025-06-10T00:00:00Z", updated_at="2025-06-10T00:00:00Z"),
                    _raw_pr(2, merged_at=None, updated_at="2025-06-09T00:00:00Z"),  # closed, unmerged
                    _raw_pr(3, merged_at="2025-01-01T00:00:00Z", updated_at="2025-06-08T00:00:00Z"),
                    *fillers,
                ],
                2: [
                    _raw_pr(4, merged_at="2024-12-31T00:00:00Z", updated_at="2024-12-31T00:00:00Z"),
                ],
            }
        )
        merged = await _list_merged_pull_requests("acme", "widgets", "2025-06-01", client)
        assert [pr.number for pr in merged] == [1]
        assert len(client.calls) == 2  # stopped when page 2 was entirely older than `since`
        assert client.calls[0]["state"] == "closed"

    async def test_merged_stops_on_short_page(self) -> None:
        client = FakeConnectorClient({1: [_raw_pr(1, merged_at="2025-06-10T00:00:00Z")]})
        merged = await _list_merged_pull_requests("acme", "widgets", "2025-06-01", client)
        assert [pr.number for pr in merged] == [1]
        assert len(client.calls) == 1

    async def test_pending_skips_drafts(self) -> None:
        client = FakeConnectorClient(
            {
                1: [
                    _raw_pr(1, draft=False),
                    _raw_pr(2, draft=True),
                    _raw_pr(3, draft=False),
                ]
            }
        )
        pending = await _list_pending_pull_requests("acme", "widgets", client)
        assert [pr.number for pr in pending] == [1, 3]
        assert client.calls[0]["state"] == "open"


class _MockActivities:
    """Activity mocks registered under the real activity names."""

    def __init__(self) -> None:
        self.posted: list[tuple[str | None, str, str, str]] = []

    def activities(self) -> list:
        post_calls = self.posted

        @workflows.activity(name="github-digest-fetch-merged")
        async def mock_fetch_merged(owner: str, repo: str, since: str) -> list[PullRequestInfo]:
            return [
                PullRequestInfo(
                    number=1,
                    title="Add feature",
                    url="https://x/1",
                    merged_at="2025-06-10T00:00:00Z",
                )
            ]

        @workflows.activity(name="github-digest-fetch-pending")
        async def mock_fetch_pending(owner: str, repo: str) -> list[PullRequestInfo]:
            return [PullRequestInfo(number=2, title="Fix bug", url="https://x/2")]

        @workflows.activity(name="github-digest-summarize")
        async def mock_summarize(batch: list[PullRequestInfo]) -> SummariesBatch:
            return SummariesBatch(
                summaries=[
                    SummarizedPullRequest(number=pr.number, summary=f"Résumé de la PR {pr.number}.")
                    for pr in batch
                ]
            )

        @workflows.activity(name="github-digest-post-discord")
        async def mock_post(
            discord_user_id: str | None,
            short_message: str,
            digest_markdown: str,
            filename: str,
        ) -> None:
            post_calls.append((discord_user_id, short_message, digest_markdown, filename))

        return [mock_fetch_merged, mock_fetch_pending, mock_summarize, mock_post]


class TestWorkflow:
    async def _run(self, temporal_env: WorkflowEnvironment, mocks: _MockActivities, data: DigestInput) -> dict:
        async with create_test_worker(
            temporal_env,
            workflows=[GitHubActivityDigestWorkflow],
            activities=mocks.activities(),
        ):
            handle = await temporal_env.client.start_workflow(
                "github-activity-digest",
                data.model_dump(),
                id=f"test-digest-{data.dry_run}",
                task_queue="test-task-queue",
                execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
            )
            return await asyncio.wait_for(handle.result(), timeout=15)

    async def test_digest_posts_to_discord(self, temporal_env: WorkflowEnvironment) -> None:
        mocks = _MockActivities()
        result = await self._run(
            temporal_env,
            mocks,
            DigestInput(repo="acme/widgets", since="2025-06-01", discord_user_id="42"),
        )
        assert result["merged_count"] == 1
        assert result["pending_count"] == 1
        assert result["posted"] is True
        assert "• #1 — Résumé de la PR 1. — https://x/1" in result["digest"]
        assert "• #2 — Résumé de la PR 2. — https://x/2" in result["digest"]
        assert len(mocks.posted) == 1
        user_id, short_message, digest_markdown, filename = mocks.posted[0]
        assert user_id == "42"
        assert "acme/widgets" in short_message
        assert "1 PRs fusionnées, 1 en attente de revue" in short_message
        assert digest_markdown == result["digest"]
        assert filename == "digest-acme-widgets-2025-06-01.md"

    async def test_dry_run_skips_discord(self, temporal_env: WorkflowEnvironment) -> None:
        mocks = _MockActivities()
        result = await self._run(
            temporal_env,
            mocks,
            DigestInput(repo="acme/widgets", since="2025-06-01", dry_run=True),
        )
        assert result["posted"] is False
        assert mocks.posted == []
        assert result["digest"]

    async def test_invalid_repo_fails(self, temporal_env: WorkflowEnvironment) -> None:
        mocks = _MockActivities()
        with pytest.raises(Exception):
            await self._run(
                temporal_env, mocks, DigestInput(repo="not-a-repo", since="2025-06-01")
            )
        assert mocks.posted == []
