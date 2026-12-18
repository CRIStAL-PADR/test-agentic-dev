"""Digest of a GitHub repository's pull request activity, posted to a Discord DM.

Inputs: a repository ("owner/name") and a date (YYYY-MM-DD). The workflow lists the PRs
merged since that date and the open PRs still awaiting review, generates a one-line
summary per PR with a Mistral model, formats the digest deterministically, and posts it
to a Discord DM (bot token read from the worker's environment, never from workflow input).
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta

import pydantic

import mistralai.workflows as workflows
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import get_mistral_client
from mistralai.workflows.plugins.mistralai.connectors import (
    ConnectorClient,
    connector,
    uses_connectors,
)

github = connector("github_app", auto_auth=False)

SUMMARY_MODEL = "mistral-small-latest"
PAGE_SIZE = 100
MAX_PAGES = 10
BODY_PREVIEW_CHARS = 1500
SUMMARY_BATCH_SIZE = 20
DISCORD_API_BASE_URL = "https://discord.com/api/v10"
DISCORD_MESSAGE_LIMIT = 2000
DISCORD_SEND_DELAY_SECONDS = 1.0
DISCORD_MAX_SEND_ATTEMPTS = 6

_REPO_PATTERN = re.compile(r"^(?P<owner>[A-Za-z0-9_.-]+)/(?P<name>[A-Za-z0-9_.-]+)$")
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

PR_FIELDS = [
    "number",
    "title",
    "body",
    "html_url",
    "user",
    "draft",
    "merged_at",
    "updated_at",
    "created_at",
]


class DigestInput(pydantic.BaseModel):
    repo: str
    since: str
    discord_user_id: str | None = None
    dry_run: bool = False


class PullRequestInfo(pydantic.BaseModel):
    number: int
    title: str
    body: str = ""
    url: str
    author: str = ""
    merged_at: str | None = None


class SummarizedPullRequest(pydantic.BaseModel):
    number: int
    summary: str


class SummariesBatch(pydantic.BaseModel):
    summaries: list[SummarizedPullRequest]


class DigestOutput(pydantic.BaseModel):
    digest: str
    merged_count: int
    pending_count: int
    posted: bool


def _parse_repo(value: str) -> tuple[str, str]:
    match = _REPO_PATTERN.match(value.strip())
    if match is None:
        raise workflows.WorkflowError(
            f"invalid_repo: expected 'owner/name', got {value!r}", non_retryable=True
        )
    return match.group("owner"), match.group("name")


def _parse_since(value: str) -> str:
    candidate = value.strip()
    if _DATE_PATTERN.match(candidate) is None:
        raise workflows.WorkflowError(
            f"invalid_since: expected YYYY-MM-DD, got {value!r}", non_retryable=True
        )
    try:
        date.fromisoformat(candidate)
    except ValueError:
        raise workflows.WorkflowError(
            f"invalid_since: not a real calendar date: {value!r}", non_retryable=True
        ) from None
    return candidate


def _extract_tool_items(result: object) -> list[dict]:
    """Unwrap the MCP result of a list tool into a list of raw PR dicts."""
    if not isinstance(result, dict):
        raise workflows.WorkflowError("unexpected_connector_result", non_retryable=True)
    content = result.get("content")
    if not isinstance(content, list) or not content:
        raise workflows.WorkflowError("empty_connector_result", non_retryable=True)
    text = content[0].get("text") if isinstance(content[0], dict) else None
    if not isinstance(text, str):
        raise workflows.WorkflowError("unexpected_connector_result", non_retryable=True)
    try:
        payload = json.loads(text)
    except ValueError:
        raise workflows.WorkflowError("unparsable_connector_result", non_retryable=True) from None
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        items = payload.get("items")
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
    raise workflows.WorkflowError("unexpected_connector_result", non_retryable=True)


def _parse_pull_request(raw: dict) -> PullRequestInfo | None:
    number = raw.get("number")
    url = raw.get("html_url")
    if not isinstance(number, int) or not isinstance(url, str):
        return None
    user = raw.get("user")
    author = ""
    if isinstance(user, dict):
        login = user.get("login")
        author = login if isinstance(login, str) else ""
    elif isinstance(user, str):
        author = user
    body = raw.get("body")
    merged_at = raw.get("merged_at")
    return PullRequestInfo(
        number=number,
        title=str(raw.get("title") or ""),
        body=body if isinstance(body, str) else "",
        url=url,
        author=author,
        merged_at=merged_at if isinstance(merged_at, str) else None,
    )


def _chunk_message(content: str, limit: int = DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Split a message into Discord-sized chunks, breaking on line boundaries."""
    if len(content) <= limit:
        return [content]
    chunks: list[str] = []
    current = ""
    for line in content.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
        current += line
    if current:
        chunks.append(current)
    return chunks


def _format_section(title: str, entries: list[tuple[PullRequestInfo, str]], empty: str) -> str:
    lines = [f"**{title} ({len(entries)})**"]
    if not entries:
        lines.append(empty)
    for pr, summary in entries:
        lines.append(f"• #{pr.number} — {summary} — {pr.url}")
    return "\n".join(lines)


def _format_digest(
    repo: str,
    since: str,
    merged: list[PullRequestInfo],
    pending: list[PullRequestInfo],
    summaries: dict[int, str],
) -> str:
    def entry(pr: PullRequestInfo) -> tuple[PullRequestInfo, str]:
        return pr, summaries.get(pr.number) or pr.title

    parts = [
        f"**Digest GitHub — {repo} (depuis le {since})**",
        _format_section(
            "PRs fusionnées",
            [entry(pr) for pr in merged],
            "Aucune PR fusionnée depuis cette date.",
        ),
        _format_section(
            "PRs en attente de revue",
            [entry(pr) for pr in pending],
            "Aucune PR en attente de revue.",
        ),
    ]
    return "\n\n".join(parts)


def _build_summary_messages(batch: list[PullRequestInfo]) -> list[dict]:
    listing = "\n\n".join(
        f"PR #{pr.number}\nTitre: {pr.title}\nDescription: {pr.body[:BODY_PREVIEW_CHARS]}"
        for pr in batch
    )
    return [
        {
            "role": "system",
            "content": (
                "Tu résumes des pull requests GitHub en français. "
                "Chaque résumé tient en UNE ligne (200 caractères maximum), "
                "reste fidèle au titre et à la description fournis, "
                "et n'invente aucun fait absent de ces textes."
            ),
        },
        {
            "role": "user",
            "content": (
                "Résume chacune des PRs suivantes en une ligne. "
                "Retourne exactement une entrée par PR, avec son numéro.\n\n"
                f"{listing}"
            ),
        },
    ]


async def _list_merged_pull_requests(
    owner: str, repo: str, since: str, client: ConnectorClient
) -> list[PullRequestInfo]:
    collected: list[PullRequestInfo] = []
    for page in range(1, MAX_PAGES + 1):
        result = await client.call_tool(
            tool_name="list_pull_requests",
            arguments={
                "owner": owner,
                "repo": repo,
                "state": "closed",
                "sort": "updated",
                "direction": "desc",
                "perPage": PAGE_SIZE,
                "page": page,
                "fields": PR_FIELDS,
            },
        )
        items = _extract_tool_items(result)
        if not items:
            break
        all_older = True
        for raw in items:
            updated = raw.get("updated_at")
            if isinstance(updated, str) and updated[:10] >= since:
                all_older = False
            pr = _parse_pull_request(raw)
            if pr is not None and pr.merged_at is not None and pr.merged_at[:10] >= since:
                collected.append(pr)
        if all_older or len(items) < PAGE_SIZE:
            break
    return collected


async def _list_pending_pull_requests(
    owner: str, repo: str, client: ConnectorClient
) -> list[PullRequestInfo]:
    collected: list[PullRequestInfo] = []
    for page in range(1, MAX_PAGES + 1):
        result = await client.call_tool(
            tool_name="list_pull_requests",
            arguments={
                "owner": owner,
                "repo": repo,
                "state": "open",
                "sort": "created",
                "direction": "desc",
                "perPage": PAGE_SIZE,
                "page": page,
                "fields": PR_FIELDS,
            },
        )
        items = _extract_tool_items(result)
        if not items:
            break
        for raw in items:
            if raw.get("draft") is True:
                continue
            pr = _parse_pull_request(raw)
            if pr is not None:
                collected.append(pr)
        if len(items) < PAGE_SIZE:
            break
    return collected


@workflows.activity(
    name="github-digest-fetch-merged",
    start_to_close_timeout=timedelta(seconds=120),
)
async def fetch_merged_pull_requests(
    owner: str,
    repo: str,
    since: str,
    client: ConnectorClient = Depends(github),
) -> list[PullRequestInfo]:
    return await _list_merged_pull_requests(owner, repo, since, client)


@workflows.activity(
    name="github-digest-fetch-pending",
    start_to_close_timeout=timedelta(seconds=120),
)
async def fetch_pending_pull_requests(
    owner: str,
    repo: str,
    client: ConnectorClient = Depends(github),
) -> list[PullRequestInfo]:
    return await _list_pending_pull_requests(owner, repo, client)


@workflows.activity(
    name="github-digest-summarize",
    start_to_close_timeout=timedelta(seconds=180),
)
async def summarize_pull_requests(batch: list[PullRequestInfo]) -> SummariesBatch:
    client = get_mistral_client()
    response = await client.chat.parse_async(
        response_format=SummariesBatch,
        model=SUMMARY_MODEL,
        messages=_build_summary_messages(batch),
    )
    if not response.choices or response.choices[0].message is None:
        raise workflows.WorkflowError("empty_summary_response", non_retryable=True)
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise workflows.WorkflowError("unparsable_summary_response", non_retryable=True)
    return parsed


def _parse_retry_after(value: str | None, default: float = 1.0) -> float:
    """Parse a Discord Retry-After header (seconds, possibly fractional)."""
    if value is None:
        return default
    try:
        seconds = float(value)
    except ValueError:
        return default
    return max(seconds, 0.0)


@workflows.activity(
    name="github-digest-post-discord",
    start_to_close_timeout=timedelta(seconds=900),
    retry_policy_max_attempts=1,
)
async def post_discord_dm(discord_user_id: str | None, content: str) -> None:
    import asyncio
    import os

    import httpx

    def require_ok(response: httpx.Response) -> None:
        if response.status_code in {200, 201, 204}:
            return
        detail = ""
        try:
            body = response.json()
            code = body.get("code")
            message = body.get("message")
            errors = body.get("errors")
            if code is not None or message:
                detail = f" (code {code}: {message})"
            if errors:
                detail += f" errors={json.dumps(errors)[:300]}"
        except ValueError:
            pass
        raise workflows.WorkflowError(
            f"discord_http_{response.status_code}{detail}", non_retryable=True
        )

    token = os.environ.get("DISCORD_BOT_TOKEN", "")
    if not token:
        raise workflows.WorkflowError("discord_bot_token_missing", non_retryable=True)
    user_id = discord_user_id or os.environ.get("DISCORD_USER_ID", "")
    if not user_id:
        raise workflows.WorkflowError("discord_user_id_missing", non_retryable=True)
    headers = {"Authorization": f"Bot {token}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(
        base_url=DISCORD_API_BASE_URL, timeout=15, follow_redirects=False
    ) as http:
        channel_response = await http.post(
            "/users/@me/channels", headers=headers, json={"recipient_id": user_id}
        )
        require_ok(channel_response)
        channel_id = channel_response.json().get("id")
        if not isinstance(channel_id, str):
            raise workflows.WorkflowError("discord_dm_channel_missing", non_retryable=True)
        for chunk in _chunk_message(content):
            # Rate limits are handled per chunk: only the refused message is retried,
            # after the delay Discord asks for, so already-sent chunks are never resent.
            for _attempt in range(DISCORD_MAX_SEND_ATTEMPTS):
                message_response = await http.post(
                    f"/channels/{channel_id}/messages",
                    headers=headers,
                    json={"content": chunk},
                )
                if message_response.status_code == 429:
                    delay = _parse_retry_after(message_response.headers.get("Retry-After"))
                    await asyncio.sleep(min(delay + 0.5, 30.0))
                    continue
                require_ok(message_response)
                break
            else:
                raise workflows.WorkflowError(
                    "discord_rate_limit_persistent", non_retryable=True
                )
            await asyncio.sleep(DISCORD_SEND_DELAY_SECONDS)


@workflows.workflow.define(name="github-activity-digest", on_behalf_of=True)
@uses_connectors(github)
class GitHubActivityDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, data: DigestInput) -> DigestOutput:
        owner, repo = _parse_repo(data.repo)
        since = _parse_since(data.since)

        merged = await fetch_merged_pull_requests(owner, repo, since)
        pending = await fetch_pending_pull_requests(owner, repo)

        summaries: dict[int, str] = {}
        all_pull_requests = [*merged, *pending]
        for start in range(0, len(all_pull_requests), SUMMARY_BATCH_SIZE):
            batch = all_pull_requests[start : start + SUMMARY_BATCH_SIZE]
            result = await summarize_pull_requests(batch)
            for item in result.summaries:
                summaries[item.number] = item.summary

        digest = _format_digest(f"{owner}/{repo}", since, merged, pending, summaries)

        posted = False
        if not data.dry_run:
            await post_discord_dm(data.discord_user_id, digest)
            posted = True

        return DigestOutput(
            digest=digest,
            merged_count=len(merged),
            pending_count=len(pending),
            posted=posted,
        )
