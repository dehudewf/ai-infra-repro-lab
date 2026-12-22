"""Contract validator & Markdown renderer for docs/research/terms-100.json.

Enforces:
  1. Exact count == 100 terms (T-001..T-100).
  2. Zero duplicate IDs or normalized English term names.
  3. Valid enums for category, level, source_origin, and scope.
  4. Non-empty brief and interview_hook for every term.
  5. Every `implemented` term's `lab_path` MUST exist on disk.
  6. Every `planned_p0` / `planned_p1` term's `lab_path` MUST appear in docs/03-system-skeleton.md.
  7. Every `reference_only` term has `lab_path == null` (honest boundary).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "docs/research/terms-100.json"
MD_PATH = ROOT / "docs/research/terms-100.md"
SKELETON_PATH = ROOT / "docs/03-system-skeleton.md"

VALID_CATEGORIES = {
    "GPU Architecture & Execution",
    "CUDA / Triton / Kernel Eng",
    "Domestic NPU / GPU Stacks",
    "Attention & Model Internals",
    "LLM & VLM Serving",
    "Quantization & Numerics",
    "Distributed & Comm",
    "Compiler & Runtime",
    "Profiling, Bench & SLO",
}
VALID_LEVELS = {"core", "intermediate", "frontier"}
VALID_SOURCES = {"ai_tech_blog_terms_100", "web_search_2026", "official_vendor_docs"}
VALID_SCOPES = {"implemented", "planned_p0", "planned_p1", "reference_only"}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def validate(data: dict) -> list[str]:
    errors: list[str] = []
    terms = data.get("terms")
    if not isinstance(terms, list):
        return ["Missing or invalid `terms` array."]
    if len(terms) != 100:
        errors.append(f"Expected exactly 100 terms, got {len(terms)}.")

    skeleton_text = SKELETON_PATH.read_text(encoding="utf-8") if SKELETON_PATH.exists() else ""
    seen_ids: set[str] = set()
    seen_names: set[str] = set()

    for idx, t in enumerate(terms, 1):
        expected_id = f"T-{idx:03d}"
        tid = t.get("id", "")
        if tid != expected_id:
            errors.append(f"Row {idx}: expected id {expected_id}, got {tid!r}")
        if tid in seen_ids:
            errors.append(f"Duplicate id: {tid}")
        seen_ids.add(tid)

        name = (t.get("term") or "").strip()
        if not name:
            errors.append(f"{tid}: empty term")
        nkey = norm(name)
        if nkey in seen_names:
            errors.append(f"{tid}: duplicate normalized term {name!r}")
        seen_names.add(nkey)

        for field in ("zh_name", "brief", "interview_hook"):
            if not (t.get(field) or "").strip():
                errors.append(f"{tid}: missing {field}")

        if t.get("category") not in VALID_CATEGORIES:
            errors.append(f"{tid}: invalid category {t.get('category')!r}")
        if t.get("level") not in VALID_LEVELS:
            errors.append(f"{tid}: invalid level {t.get('level')!r}")
        if t.get("source_origin") not in VALID_SOURCES:
            errors.append(f"{tid}: invalid source_origin {t.get('source_origin')!r}")

        scope = t.get("scope")
        lab_path = t.get("lab_path")
        if scope not in VALID_SCOPES:
            errors.append(f"{tid}: invalid scope {scope!r}")
        elif scope == "reference_only":
            if lab_path is not None:
                errors.append(f"{tid}: reference_only must have lab_path=null (got {lab_path!r})")
        else:
            if not lab_path or not isinstance(lab_path, str):
                errors.append(f"{tid}: scope={scope} requires non-empty lab_path")
            elif scope == "implemented":
                if not (ROOT / lab_path).exists():
                    errors.append(f"{tid}: implemented lab_path does not exist on disk: {lab_path}")
            else:
                # planned_p0 / planned_p1 must be traceable in 03-system-skeleton.md
                base_token = lab_path.rstrip("/").split("/")[-1]
                if base_token not in skeleton_text and lab_path not in skeleton_text:
                    errors.append(f"{tid}: planned lab_path {lab_path!r} not referenced in 03-system-skeleton.md")
    return errors


def render_md(data: dict) -> str:
    terms = data["terms"]
    cat_cnt = Counter(t["category"] for t in terms)
    lvl_cnt = Counter(t["level"] for t in terms)
    scope_cnt = Counter(t["scope"] for t in terms)
    src_cnt = Counter(t["source_origin"] for t in terms)

    lines = [
        "# AI Infra 100 专业术语封口清单（Single Source of Truth）",
        "",
        "> **自动渲染产物**：请修改 `docs/research/terms-100.json` 后运行 `python3 scripts/check_terms_contract.py --render-md`，勿手改本表。",
        f"> **版本 / 日期**：`{data['version']}` · `{data['updated_at']}`  ",
        f"> **来源诚实说明**：{data['provenance_note']}",
        "",
        "## 统计汇总（合计 = 100）",
        "",
        "| 维度 | 分布 |",
        "| :--- | :--- |",
        "| **Level** | " + " · ".join(f"`{k}`: **{lvl_cnt[k]}**" for k in ("core", "intermediate", "frontier")) + " |",
        "| **Scope** | " + " · ".join(f"`{k}`: **{scope_cnt[k]}**" for k in ("implemented", "planned_p0", "planned_p1", "reference_only")) + " |",
        "| **Source** | " + " · ".join(f"`{k}`: **{src_cnt[k]}**" for k in ("ai_tech_blog_terms_100", "web_search_2026", "official_vendor_docs")) + " |",
        "",
        "| Category | 数量 |",
        "| :--- | ---: |",
    ]
    for cat in sorted(cat_cnt.keys()):
        lines.append(f"| {cat} | {cat_cnt[cat]} |")
    lines += [
        "| **合计** | **100** |",
        "",
        "## 封口明细（`T-001`–`T-100`）",
        "",
        "| ID | Term | 中文 | Category | Level | Scope | Lab 映射 | 一句话释义 | 面试追问锚点 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for t in terms:
        lp = f"`{t['lab_path']}`" if t["lab_path"] else "—"
        lines.append(
            f"| {t['id']} | **{t['term']}** | {t['zh_name']} | {t['category']} | "
            f"`{t['level']}` | `{t['scope']}` | {lp} | {t['brief']} | {t['interview_hook']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-md", action="store_true")
    args = ap.parse_args()

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    errors = validate(data)
    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        sys.exit(1)

    if args.render_md:
        MD_PATH.write_text(render_md(data), encoding="utf-8")
        print(f"[RENDERED] {MD_PATH}")

    scope_cnt = Counter(t["scope"] for t in data["terms"])
    print(f"[PASS] terms-100 contract valid: 100/100 unique terms | scopes={dict(scope_cnt)}")


if __name__ == "__main__":
    main()
