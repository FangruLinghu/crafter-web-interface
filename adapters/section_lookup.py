"""Resolve numbered body sections in the Web task's Crafter process."""
import hashlib
import re
from functools import wraps

from src.utils.gap_resolution import APPENDIX_TEXT_LIMIT
from src.utils.paper_content import extract_inline, item_to_text


NUMBER = r"(?:(?:section|sec\.?)\s+|§\s*)?([0-9]+(?:\.[0-9]+)*)"
REFERENCE = re.compile(NUMBER + r"\.?", re.IGNORECASE)
HEADING = re.compile(NUMBER + r"(?=\s|$|[.:)–—-](?:\s|$))", re.IGNORECASE)


def body_section_candidate(number, partitions):
    sections = {}
    for section in partitions:
        if not isinstance(section, dict) or section.get("section_role") != "body":
            continue
        title = str(section.get("title") or "").strip()
        heading = HEADING.match(title)
        for item in section.get("items", []):
            if item.get("type") == "title":
                # MinerU can leave lower-level headings inside a parent partition.
                nested_title = extract_inline(item["content"].get("title_content", [])).strip()
                nested_heading = HEADING.match(nested_title)
                if nested_heading:
                    title, heading = nested_title, nested_heading
                continue
            if heading and (heading[1] == number or heading[1].startswith(number + ".")):
                text = item_to_text(item, include_table_html=True).strip()
                if text:
                    sections.setdefault(title, []).append(text)

    if not sections:
        return None
    full_text = "\n\n".join("\n".join(lines) for lines in sections.values())
    text = full_text[:APPENDIX_TEXT_LIMIT]
    return {
        "title": next(iter(sections)),
        "source_sections": list(sections),
        "source_type": "target_paper",
        "internal_text": text,
        "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text_truncated": len(text) < len(full_text),
    }


def install_section_lookup(gap_agent):
    original = gap_agent._resolve_from_appendix

    @wraps(original)
    def resolve(internal_ref, partitions):
        ref = REFERENCE.fullmatch(str(internal_ref).strip())
        if ref:
            return body_section_candidate(ref[1], partitions)
        return original(internal_ref, partitions)

    gap_agent._resolve_from_appendix = staticmethod(resolve)
