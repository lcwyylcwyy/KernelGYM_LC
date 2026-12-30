"""Canonical response protocol and kernel extraction helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class KernelExtractionResult:
    """Structured result shared by scoring and artifact generation."""

    kernel_code: str
    mode: str
    valid: bool
    error: str | None = None
    idea: str = ""
    summary: str = ""

    def to_dict(self) -> dict[str, str | bool | None]:
        return asdict(self)


_TAG_MARKER_RE = re.compile(
    r"</?\s*(?:idea|notes|kernel|summary)\s*>",
    re.IGNORECASE,
)

_TAGGED_PATTERNS = (
    (
        "tagged_idea_kernel_summary",
        "idea",
        re.compile(
            r"\A\s*<idea>\s*(?P<idea>.*?)\s*</idea\s*>\s*"
            r"<kernel>\s*(?P<kernel>.*?)\s*</kernel\s*>\s*"
            r"<summary>\s*(?P<summary>.*?)\s*</summary\s*>\s*\Z",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "tagged_notes_kernel_summary_legacy",
        "notes",
        re.compile(
            r"\A\s*<notes>\s*(?P<idea>.*?)\s*</notes\s*>\s*"
            r"<kernel>\s*(?P<kernel>.*?)\s*</kernel\s*>\s*"
            r"<summary>\s*(?P<summary>.*?)\s*</summary\s*>\s*\Z",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
)

_LEGACY_MARKER_PATTERNS = (
    re.compile(r"# Kernel Implementation\s*\n(.*?)(?=# End|$)", re.DOTALL),
    re.compile(r"```python\s*# Kernel\s*\n(.*?)```", re.DOTALL),
    re.compile(r"# Your implementation:\s*\n(.*?)(?=# End|$)", re.DOTALL),
    re.compile(r"# Generated kernel:\s*\n(.*?)(?=# End|$)", re.DOTALL),
)

_LEGACY_FENCE_RE = re.compile(
    r"```(?:\w+)?\s*\n?(.*?)```",
    re.DOTALL,
)


def _tag_count(text: str, tag: str, closing: bool = False) -> int:
    slash = r"/\s*" if closing else ""
    return len(
        re.findall(
            rf"<\s*{slash}{re.escape(tag)}\s*>",
            text,
            flags=re.IGNORECASE,
        )
    )


def _extract_tagged_response(text: str) -> KernelExtractionResult | None:
    if not _TAG_MARKER_RE.search(text):
        return None

    for mode, idea_tag, pattern in _TAGGED_PATTERNS:
        required_tags = (idea_tag, "kernel", "summary")
        if any(
            _tag_count(text, tag) != 1 or _tag_count(text, tag, closing=True) != 1
            for tag in required_tags
        ):
            continue

        match = pattern.fullmatch(text)
        if match is None:
            continue

        kernel_code = match.group("kernel").strip()
        if not kernel_code:
            return KernelExtractionResult(
                kernel_code="",
                mode="invalid_tagged_response",
                valid=False,
                error="empty <kernel> payload",
            )

        return KernelExtractionResult(
            kernel_code=kernel_code,
            mode=mode,
            valid=True,
            idea=match.group("idea").strip(),
            summary=match.group("summary").strip(),
        )

    return KernelExtractionResult(
        kernel_code="",
        mode="invalid_tagged_response",
        valid=False,
        error=(
            "tagged response must contain exactly one ordered "
            "idea/kernel/summary section"
        ),
    )


def extract_kernel_response(solution_str: str) -> KernelExtractionResult:
    """Extract a kernel while preserving compatibility with untagged data."""

    text = solution_str or ""
    tagged = _extract_tagged_response(text)
    if tagged is not None:
        return tagged

    for pattern in _LEGACY_MARKER_PATTERNS:
        match = pattern.search(text)
        if match:
            return KernelExtractionResult(
                kernel_code=match.group(1).strip(),
                mode="legacy_marker",
                valid=True,
            )

    code_blocks = _LEGACY_FENCE_RE.findall(text)
    if code_blocks:
        return KernelExtractionResult(
            kernel_code=code_blocks[-1].strip(),
            mode="legacy_fenced_block",
            valid=True,
        )

    raw = text.strip()
    return KernelExtractionResult(
        kernel_code=raw,
        mode="legacy_raw_response",
        valid=bool(raw),
        error=None if raw else "empty response",
    )


def extract_kernel_code(solution_str: str) -> str:
    """Return only kernel source for existing reward and grading callers."""

    return extract_kernel_response(solution_str).kernel_code
