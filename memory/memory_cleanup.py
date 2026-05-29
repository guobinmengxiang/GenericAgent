"""Memory cleanup module following the Memory Cleanup SOP (memory_cleanup_sop.md).

Implements the ROI-based cleanup process for L1 memory (global_mem_insight.txt):
  1. Parse lines and split by '|' into fragments
  2. Tag each fragment: redline / trigger / route / detail
  3. Apply the four-question filter to remove low-ROI fragments
  4. Compress survivors where possible
  5. Validate total line count ≤ 30
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class FragmentTag(Enum):
    REDLINE = "redline"
    TRIGGER = "trigger"
    ROUTE = "route"
    DETAIL = "detail"


@dataclass
class Fragment:
    text: str
    tag: FragmentTag
    roi_keep: bool = True
    compressed_text: Optional[str] = None

    @property
    def output_text(self) -> str:
        return self.compressed_text if self.compressed_text is not None else self.text


@dataclass
class MemoryLine:
    raw: str
    fragments: List[Fragment] = field(default_factory=list)
    is_section_header: bool = False
    is_blank: bool = False


MAX_L1_LINES = 30

# Patterns indicating a red-line rule (irreversible / fatal consequences)
_REDLINE_INDICATORS = [
    re.compile(r"禁", re.IGNORECASE),
    re.compile(r"不可逆", re.IGNORECASE),
    re.compile(r"红线", re.IGNORECASE),
    re.compile(r"严禁", re.IGNORECASE),
    re.compile(r"致命", re.IGNORECASE),
    re.compile(r"RULES", re.IGNORECASE),
    re.compile(r"会杀", re.IGNORECASE),
    re.compile(r"必须", re.IGNORECASE),
]

# Patterns indicating a route pointer (SOP / file reference)
_ROUTE_INDICATORS = [
    re.compile(r"_sop", re.IGNORECASE),
    re.compile(r"\.py\b", re.IGNORECASE),
    re.compile(r"\.md\b", re.IGNORECASE),
    re.compile(r"\.txt\b", re.IGNORECASE),
    re.compile(r"L[0-4]", re.IGNORECASE),
]

# Patterns indicating implementation detail (how-to specifics that belong in L3)
_DETAIL_INDICATORS = [
    re.compile(r"步骤\s*\d", re.IGNORECASE),
    re.compile(r"安装", re.IGNORECASE),
    re.compile(r"pip install", re.IGNORECASE),
    re.compile(r"npm install", re.IGNORECASE),
    re.compile(r"配置方法", re.IGNORECASE),
    re.compile(r"具体实现", re.IGNORECASE),
    re.compile(r"操作流程", re.IGNORECASE),
    re.compile(r"how\s*to", re.IGNORECASE),
]


def _classify_fragment(text: str) -> FragmentTag:
    """Classify a single fragment text into a tag category."""
    stripped = text.strip()
    if not stripped:
        return FragmentTag.DETAIL

    for pat in _REDLINE_INDICATORS:
        if pat.search(stripped):
            return FragmentTag.REDLINE

    for pat in _ROUTE_INDICATORS:
        if pat.search(stripped):
            return FragmentTag.ROUTE

    for pat in _DETAIL_INDICATORS:
        if pat.search(stripped):
            return FragmentTag.DETAIL

    return FragmentTag.TRIGGER


def parse_memory_lines(content: str) -> List[MemoryLine]:
    """Parse raw L1 memory content into structured MemoryLine objects.

    Each non-blank, non-header line is split by '|' into fragments which are
    then classified.
    """
    lines: List[MemoryLine] = []
    for raw_line in content.splitlines():
        ml = MemoryLine(raw=raw_line)

        stripped = raw_line.strip()
        if not stripped:
            ml.is_blank = True
            lines.append(ml)
            continue

        if stripped.startswith("[") and stripped.endswith("]"):
            ml.is_section_header = True
            lines.append(ml)
            continue

        if stripped.startswith("#"):
            ml.is_section_header = True
            lines.append(ml)
            continue

        parts = raw_line.split("|")
        for part in parts:
            text = part.strip()
            if not text:
                continue
            tag = _classify_fragment(text)
            ml.fragments.append(Fragment(text=text, tag=tag))

        lines.append(ml)
    return lines


def _load_l3_filenames(memory_dir: str) -> set:
    """Return a set of filenames present in the L3 memory directory."""
    if not os.path.isdir(memory_dir):
        return set()
    return {
        f for f in os.listdir(memory_dir)
        if f.endswith(('.md', '.py', '.txt')) and not f.startswith('.')
    }


def _load_file_access_stats(memory_dir: str) -> dict:
    """Load file_access_stats.json from the memory directory."""
    stats_path = os.path.join(memory_dir, "file_access_stats.json")
    if not os.path.isfile(stats_path):
        return {}
    try:
        with open(stats_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _is_covered_by_l3(fragment: Fragment, l3_files: set) -> bool:
    """Check if a fragment's content is already covered by an L3 SOP file.

    SOP question 2: "L3 SOP已覆盖？→ 有就只留触发词"
    """
    text = fragment.text.lower()
    for fname in l3_files:
        stem = fname.rsplit(".", 1)[0].lower()
        if stem in text or text in stem:
            return True
    return False


def _is_intuitive(fragment: Fragment) -> bool:
    """Check if a fragment describes something the agent could figure out on its own.

    SOP question 3: "没这词能自己想到读SOP吗？→ 能就删"
    Common-sense operations and general knowledge don't need memory entries.
    """
    intuitive_patterns = [
        re.compile(r"^(检查|查看|确认|打开|关闭)\s*$"),
        re.compile(r"常识", re.IGNORECASE),
        re.compile(r"通用知识", re.IGNORECASE),
        re.compile(r"显而易见", re.IGNORECASE),
        re.compile(r"自然而然", re.IGNORECASE),
        re.compile(r"一般.*都知道", re.IGNORECASE),
    ]
    for pat in intuitive_patterns:
        if pat.search(fragment.text):
            return True
    return False


def _compress_fragment(fragment: Fragment) -> str:
    """Attempt to compress a fragment to use fewer words while preserving trigger value.

    SOP question 4: "同样收益，能用更少词吗？→ 能就压缩"
    """
    text = fragment.text.strip()

    # Remove trailing punctuation that doesn't add meaning
    text = re.sub(r"[。，；、\.]{2,}$", "", text)
    text = re.sub(r"[。，；、]+$", "", text)

    # Remove redundant parenthetical explanations that restate the obvious
    text = re.sub(r"\s*（[^）]{20,}）", "", text)
    text = re.sub(r"\s*\([^)]{20,}\)", "", text)

    # Collapse multiple spaces
    text = re.sub(r"\s{2,}", " ", text)

    return text.strip()


def _find_redundant_fragments(lines: List[MemoryLine]) -> set:
    """Find fragments that are redundant (same content appears elsewhere).

    SOP low-ROI rule: "冗余：L3已覆盖的规则 / L1其他行已含的片段 → 重复交税不值"
    Returns a set of (line_index, fragment_index) tuples for redundant entries.
    """
    seen: dict = {}  # normalized_text -> (line_idx, frag_idx)
    redundant = set()

    for li, line in enumerate(lines):
        for fi, frag in enumerate(line.fragments):
            normalized = re.sub(r"\s+", "", frag.text.lower())
            if not normalized:
                continue
            if normalized in seen:
                redundant.add((li, fi))
            else:
                # Also check substring containment
                is_contained = False
                for existing_text in seen:
                    if normalized in existing_text or existing_text in normalized:
                        redundant.add((li, fi))
                        is_contained = True
                        break
                if not is_contained:
                    seen[normalized] = (li, fi)

    return redundant


@dataclass
class CleanupResult:
    """Result of running the memory cleanup process."""
    original_lines: List[MemoryLine]
    cleaned_lines: List[MemoryLine]
    removed_fragments: List[Fragment]
    compressed_fragments: List[Fragment]
    original_line_count: int
    cleaned_line_count: int
    is_within_limit: bool
    warnings: List[str] = field(default_factory=list)


def cleanup_memory(
    content: str,
    memory_dir: Optional[str] = None,
    max_lines: int = MAX_L1_LINES,
) -> CleanupResult:
    """Run the full memory cleanup SOP on L1 memory content.

    Steps (per SOP 整理流程):
      0. Assume task is already delivered (caller's responsibility)
      1. Parse lines, split by |, tag fragments
      2. Apply four-question filter on low-ROI fragments
      3. Check for redundancy
      4. Compress survivors
      5. Validate total line count ≤ max_lines

    Args:
        content: Raw text content of global_mem_insight.txt
        memory_dir: Path to the memory/ directory for L3 coverage checks.
                    If None, L3 coverage check is skipped.
        max_lines: Maximum allowed non-blank content lines (default 30).

    Returns:
        CleanupResult with detailed information about what was changed.
    """
    lines = parse_memory_lines(content)

    l3_files = _load_l3_filenames(memory_dir) if memory_dir else set()
    access_stats = _load_file_access_stats(memory_dir) if memory_dir else {}

    removed: List[Fragment] = []
    compressed: List[Fragment] = []
    warnings: List[str] = []

    # Step 1+2: Tag and filter each fragment using the four questions
    redundant_set = _find_redundant_fragments(lines)

    for li, line in enumerate(lines):
        if line.is_section_header or line.is_blank:
            continue

        for fi, frag in enumerate(line.fragments):
            # Redlines are always kept (high ROI by definition)
            if frag.tag == FragmentTag.REDLINE:
                continue

            # Question 1: "删了它，犯错概率真的上升吗？"
            # Implementation details that are already in L3 don't raise error probability
            if frag.tag == FragmentTag.DETAIL:
                if l3_files and _is_covered_by_l3(frag, l3_files):
                    frag.roi_keep = False
                    removed.append(frag)
                    continue

            # Question 2: "L3 SOP已覆盖？→ 有就只留触发词"
            # Route pointers to L3 are kept but compressed if verbose
            if frag.tag == FragmentTag.ROUTE:
                new_text = _compress_fragment(frag)
                if len(new_text) < len(frag.text):
                    frag.compressed_text = new_text
                    compressed.append(frag)
                continue

            # Question 3: "没这词能自己想到读SOP吗？→ 能就删"
            if _is_intuitive(frag):
                frag.roi_keep = False
                removed.append(frag)
                continue

            # Check redundancy ("冗余" → low ROI)
            if (li, fi) in redundant_set:
                frag.roi_keep = False
                removed.append(frag)
                continue

            # Question 4: "同样收益，能用更少词吗？→ 能就压缩"
            new_text = _compress_fragment(frag)
            if len(new_text) < len(frag.text):
                frag.compressed_text = new_text
                compressed.append(frag)

    # Build cleaned lines
    cleaned_lines: List[MemoryLine] = []
    for line in lines:
        if line.is_section_header or line.is_blank:
            cleaned_lines.append(line)
            continue

        kept_fragments = [f for f in line.fragments if f.roi_keep]
        if not kept_fragments:
            continue

        new_line = MemoryLine(
            raw=line.raw,
            fragments=kept_fragments,
            is_section_header=line.is_section_header,
            is_blank=line.is_blank,
        )
        cleaned_lines.append(new_line)

    # Step 4: Validate line count
    content_line_count = sum(
        1 for ln in cleaned_lines
        if not ln.is_blank and not ln.is_section_header
    )
    original_content_count = sum(
        1 for ln in lines
        if not ln.is_blank and not ln.is_section_header
    )
    is_within_limit = content_line_count <= max_lines

    if not is_within_limit:
        warnings.append(
            f"Cleaned memory has {content_line_count} content lines, "
            f"exceeding the {max_lines}-line limit. "
            f"Further manual compression needed."
        )

    return CleanupResult(
        original_lines=lines,
        cleaned_lines=cleaned_lines,
        removed_fragments=removed,
        compressed_fragments=compressed,
        original_line_count=original_content_count,
        cleaned_line_count=content_line_count,
        is_within_limit=is_within_limit,
        warnings=warnings,
    )


def render_cleaned_memory(result: CleanupResult) -> str:
    """Render the cleaned memory back to a string suitable for writing to
    global_mem_insight.txt.
    """
    output_lines: List[str] = []
    for line in result.cleaned_lines:
        if line.is_blank:
            output_lines.append("")
            continue
        if line.is_section_header:
            output_lines.append(line.raw)
            continue

        parts = [f.output_text for f in line.fragments if f.roi_keep]
        if parts:
            output_lines.append(" | ".join(parts))

    return "\n".join(output_lines)


def cleanup_memory_file(
    insight_path: str,
    memory_dir: Optional[str] = None,
    dry_run: bool = True,
    max_lines: int = MAX_L1_LINES,
) -> CleanupResult:
    """Convenience wrapper: read a file, clean it, optionally write back.

    Args:
        insight_path: Path to global_mem_insight.txt
        memory_dir: Path to the memory/ directory for L3 coverage checks.
        dry_run: If True (default), do not write changes back to the file.
        max_lines: Maximum allowed content lines.

    Returns:
        CleanupResult describing all changes.
    """
    with open(insight_path, "r", encoding="utf-8") as f:
        content = f.read()

    if memory_dir is None:
        memory_dir = os.path.dirname(insight_path) or "."

    result = cleanup_memory(content, memory_dir=memory_dir, max_lines=max_lines)

    if not dry_run:
        cleaned_text = render_cleaned_memory(result)
        with open(insight_path, "w", encoding="utf-8") as f:
            f.write(cleaned_text)

    return result
