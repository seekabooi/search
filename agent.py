#!/usr/bin/env python3
"""
agent.py — 论文搜索智能体（支持按需加载 skill + 优化循环）
v2.1 改进：
- 关键词生成强制使用 2-4 个原子词组合，避免长句
- 字段搜索失败时自动回退到 all: 搜索，保证召回
- 增强领域原子词要求（LLM, 3D, transformer 等）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set

import requests
from zhipuai import ZhipuAI

# ============================================================
# 0. 技能加载模块（按需披露）
# ============================================================
SKILLS_DIR = Path(__file__).resolve().parent / "skills"

def parse_skill_md(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {"name": path.parent.name, "description": "(no frontmatter)", "body": text}
    end = text.index("\n---\n", 4)
    fm = text[4:end]
    body = text[end + len("\n---\n"):]
    meta = {}
    for line in fm.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip().strip("'\"")
    meta["body"] = body.strip()
    return meta

def load_catalog() -> dict[str, dict]:
    catalog = {}
    if not SKILLS_DIR.exists():
        return catalog
    for skill_md in SKILLS_DIR.glob("*/SKILL.md"):
        meta = parse_skill_md(skill_md)
        catalog[meta["name"]] = meta
    return catalog

def build_skills_prompt(catalog: dict) -> str:
    if not catalog:
        return ""
    lines = ["\n## 可用技能（按需加载）"]
    for s in catalog.values():
        lines.append(f"- **{s['name']}**: {s['description']}")
    lines.append("调用 `read_skill` 工具可加载技能的完整内容（包含详细操作指南）。")
    return "\n".join(lines)


# ============================================================
# 1. 配置
# ============================================================
ZHIPU_API_KEY = ""
MODEL = "glm-4-plus"
MAX_ROUNDS = 12
MAX_ACTIONS_PER_ROUND = 5
SEARCH_MAX_RESULTS = 10
EXPAND_MAX_RESULTS = 5
MAX_EXPAND_BATCH = 3
RELEVANCE_THRESHOLD = 0.10

INIT_ADD_LIMIT = 6
ADD_STEP = 0
MAX_ADD_LIMIT = 6

CUTOFF_DATE = "2024-10-01"

client = ZhipuAI(api_key=ZHIPU_API_KEY)

LOG_FILE = None


# ============================================================
# 2. 工具实现（改进搜索精度 + 自动回退）
# ============================================================
def search_arxiv(query: str, max_results: int = 10) -> Tuple[List[Dict], str]:
    """
    搜索 arXiv，优先使用字段限定，若结果为零则自动回退到 all: 搜索。
    """
    # 先尝试字段搜索（ti: / abs:）
    papers = _search_arxiv_with_query(query, max_results, use_field=True)
    if not papers:
        log_result(f"  字段搜索无结果，尝试回退到 all: 搜索")
        papers = _search_arxiv_with_query(query, max_results, use_field=False)
    return papers, ""


def _search_arxiv_with_query(query: str, max_results: int, use_field: bool) -> List[Dict]:
    """实际执行 arXiv API 请求"""
    if use_field:
        terms = query.split()
        if len(terms) > 0:
            # 使用 (ti:term AND abs:term) 对每个词，然后 AND 连接
            field_query = "+AND+".join([f"(ti:{term}+OR+abs:{term})" for term in terms])
            url = f"http://export.arxiv.org/api/query?search_query={field_query}&max_results={max_results}&sortBy=relevance&sortOrder=descending"
        else:
            url = f"http://export.arxiv.org/api/query?search_query=all:{query}&max_results={max_results}&sortBy=relevance&sortOrder=descending"
    else:
        url = f"http://export.arxiv.org/api/query?search_query=all:{query}&max_results={max_results}&sortBy=relevance&sortOrder=descending"

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
    except Exception as e:
        return []
    ns = {"arxiv": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(resp.text)
    except ET.ParseError:
        return []
    entries = root.findall("arxiv:entry", ns)
    papers = []
    for entry in entries:
        title = entry.find("arxiv:title", ns)
        title = title.text.strip().replace("\n", " ") if title is not None else "No title"
        authors = [a.find("arxiv:name", ns).text for a in entry.findall("arxiv:author", ns) if a.find("arxiv:name", ns) is not None]
        arxiv_id_elem = entry.find("arxiv:id", ns)
        arxiv_id = arxiv_id_elem.text.split("/")[-1] if arxiv_id_elem is not None else "unknown"
        summary = entry.find("arxiv:summary", ns)
        abstract = summary.text.strip().replace("\n", " ") if summary is not None else ""
        published = entry.find("arxiv:published", ns)
        published = published.text[:10] if published is not None else ""

        if published and published >= CUTOFF_DATE:
            log_result(f"  Search过滤论文 {arxiv_id}: 日期 {published} >= {CUTOFF_DATE}")
            continue

        papers.append({
            "arxiv_id": arxiv_id,
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "published": published,
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        })
    return papers


def expand_paper(arxiv_id: str, max_results: int = 5) -> Tuple[List[Dict], str]:
    original_id = arxiv_id
    clean_id = arxiv_id.split('v')[0] if 'v' in arxiv_id else arxiv_id
    log_result(f"    Expand开始: {original_id} -> {clean_id}")

    s2_id = f"ARXIV:{clean_id}"
    url = f"https://api.semanticscholar.org/graph/v1/paper/{s2_id}/references"
    params = {
        "fields": "title,authors,year,externalIds,venue,citationCount",
        "limit": max_results,
        "offset": 0
    }

    try:
        resp = requests.get(url, params=params, timeout=30)
        log_result(f"    Expand请求: {url}, 状态码: {resp.status_code}")
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        log_result(f"    Expand失败: {e}")
        return [], f"ERROR: {e}"

    refs = data.get("data", [])
    log_result(f"    Expand响应: 原始返回 {len(refs)} 条引用记录")

    if not refs:
        log_result(f"    Expand结果: 论文 {clean_id} 没有参考文献")
        return [], "No references found."

    papers = []
    for ref in refs:
        paper = ref.get("citedPaper", {})
        title = paper.get("title", "No title")
        authors = [a.get("name", "") for a in paper.get("authors", [])]
        year = paper.get("year", "unknown")
        venue = paper.get("venue", "")
        citation_count = paper.get("citationCount", 0)
        ext_ids = paper.get("externalIds", {})
        arxiv_id_ref = ext_ids.get("ArXiv", "").strip()

        if not arxiv_id_ref:
            log_result(f"    Expand跳过（非arXiv论文）: {title[:80]}")
            continue

        papers.append({
            "arxiv_id": arxiv_id_ref,
            "title": title,
            "authors": authors,
            "year": year,
            "venue": venue,
            "citation_count": citation_count,
            "abstract": ""
        })

    log_result(f"    Expand结果: 有效 {len(papers)} 篇")
    return papers, ""


def fetch_abstract(arxiv_id: str) -> Tuple[str, str]:
    clean_id = arxiv_id.split('v')[0] if 'v' in arxiv_id else arxiv_id
    url = f"http://export.arxiv.org/api/query?id_list={clean_id}&max_results=1"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
    except Exception as e:
        log_result(f"    获取摘要失败 {clean_id}: {e}")
        return "", ""
    ns = {"arxiv": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(resp.text)
    except:
        return "", ""
    entry = root.find("arxiv:entry", ns)
    if entry is None:
        return "", ""
    summary = entry.find("arxiv:summary", ns)
    abstract = summary.text.strip().replace("\n", " ") if summary is not None else ""
    published = entry.find("arxiv:published", ns)
    published = published.text[:10] if published is not None else ""
    return abstract, published


def generate_summary(abstract: str, title: str) -> str:
    if not abstract:
        return "无摘要"
    prompt = f"""请用一句简短的中文总结以下学术论文的核心内容，不要包含作者、年份等信息。
论文标题：{title}
摘要：{abstract[:800]}
只返回一句话，不要有其他内容。"""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
            temperature=0.2,
        )
        summary = resp.choices[0].message.content.strip()
        return summary
    except Exception as e:
        log_result(f"    生成摘要失败: {e}")
        return abstract[:150].strip() + "..."


# ============================================================
# 3. 相关性计算（增强任务区分）
# ============================================================
def compute_relevance(query: str, title: str, abstract: str) -> float:
    prompt = f"""评估以下论文与用户查询的相关性，只返回 0.0 到 1.0 之间的数字（保留两位小数）。

用户查询：{query}

论文标题：{title}
论文摘要：{abstract[:500]}

评分标准：
- 1.0：直接相关，论文核心讨论查询中的关键技术/问题
- 0.7-0.9：高度相关，论文主要涉及查询主题
- 0.4-0.6：中等相关，论文部分涉及或可作为背景引用
- 0.1-0.3：弱相关，仅偶然提及
- 0.0：完全不相关

重要提示：
- 如果查询是关于“场景理解”，而论文主要关注“场景生成、渲染、重建或4D/动态场景”，应给予较低评分。
- 如果查询要求“leveraging/利用 foundation models”，论文必须涉及预训练基础模型（如CLIP、ImageBind、LLM等），否则降低评分。
只返回一个数字，不要有其他文字。"""

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0.1,
        )
        score_text = resp.choices[0].message.content.strip()
        score_match = re.search(r'0?\.\d+|1\.0|0', score_text)
        if score_match:
            score = float(score_match.group())
            return min(max(score, 0.0), 1.0)
        else:
            log_result(f"  相关性评分解析失败: {score_text}, 使用默认 0.3")
            return 0.3
    except Exception as e:
        log_result(f"  模型相关性评分失败: {e}, 使用默认 0.3")
        return 0.3


# ============================================================
# 4. 论文池管理（增加标题领域词过滤）
# ============================================================
class PaperPool:
    def __init__(self, user_query: str):
        self.user_query = user_query
        self.papers: dict[str, dict] = {}
        self.expanded: set[str] = set()
        self.domain_terms = self._extract_domain_terms(user_query)

    def _extract_domain_terms(self, query: str) -> List[str]:
        words = re.findall(r'\b[A-Za-z]{3,}\b', query)
        stopwords = {"the", "and", "for", "that", "with", "how", "can", "does", "not", "use", "show", "give", "find", "list", "all", "papers", "research", "about", "have", "been", "are", "this", "from", "please", "note", "than", "well", "but", "may", "has", "its", "more", "which", "also", "such", "you", "your", "their", "any", "other", "will", "what", "some", "these", "those", "still", "very", "into", "over", "just", "new", "only", "there", "when", "who", "after", "before", "same", "both", "few", "most", "between", "while", "during", "through", "without", "within", "along", "among", "above", "below", "under", "again", "further", "then", "once", "here", "where", "why", "too", "rather"}
        terms = [w for w in words if w.lower() not in stopwords and len(w) >= 4]
        return terms[:4] if terms else ["3d", "scene", "understanding"]

    def _contains_domain(self, title: str) -> bool:
        title_lower = title.lower()
        for term in self.domain_terms:
            if term.lower() in title_lower:
                return True
        return True

    def add_papers(self, new_papers: list[dict], max_add: int = None) -> int:
        candidates = []
        for p in new_papers:
            aid = p["arxiv_id"]
            if aid in self.papers:
                continue
            abstract = p.get("abstract", "")
            published = p.get("published", "")
            if not abstract:
                log_result(f"    补充摘要: {aid}")
                abstract, published = fetch_abstract(aid)
                if not abstract:
                    log_result(f"    无法获取摘要，跳过: {aid}")
                    continue
                if published and published >= CUTOFF_DATE:
                    log_result(f"    过滤论文 {aid}: 日期 {published} >= {CUTOFF_DATE}")
                    continue
            else:
                if published and published >= CUTOFF_DATE:
                    log_result(f"    过滤论文 {aid}: 日期 {published} >= {CUTOFF_DATE}")
                    continue

            if not self._contains_domain(p["title"]):
                log_result(f"    领域词不匹配（跳过）: {p['title'][:60]}")
                continue

            rel = compute_relevance(self.user_query, p["title"], abstract)
            if rel < RELEVANCE_THRESHOLD:
                log_result(f"    过滤论文 {aid}: '{p['title'][:60]}' 相关性 {rel:.2f} < {RELEVANCE_THRESHOLD}")
                continue

            summary = generate_summary(abstract, p["title"])
            candidates.append({
                "arxiv_id": aid,
                "title": p["title"],
                "authors": p.get("authors", []),
                "abstract": abstract,
                "published": published,
                "relevance": rel,
                "summary": summary,
                "expanded": False
            })

        if not candidates:
            return 0

        candidates.sort(key=lambda x: x["relevance"], reverse=True)
        if max_add is not None and max_add > 0:
            candidates = candidates[:max_add]

        added = 0
        for p in candidates:
            if p["arxiv_id"] not in self.papers:
                self.papers[p["arxiv_id"]] = p
                added += 1
                log_result(f"  新增论文 {p['arxiv_id']}: {p['title'][:60]} (rel={p['relevance']:.2f})")
        return added

    def mark_expanded(self, arxiv_id: str):
        if arxiv_id in self.papers:
            self.papers[arxiv_id]["expanded"] = True
            self.expanded.add(arxiv_id)
            log_result(f"  标记已扩展: {arxiv_id}")
        else:
            log_result(f"  尝试标记不在池中的论文为已扩展: {arxiv_id}")

    def get_unexpanded(self, limit: int = 5) -> list[tuple[str, float]]:
        candidates = [(aid, p["relevance"]) for aid, p in self.papers.items() if not p.get("expanded", False)]
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:limit]

    def get_summary(self, max_papers: int = 15) -> str:
        if not self.papers:
            return "论文池为空。"
        sorted_papers = sorted(self.papers.values(), key=lambda x: x["relevance"], reverse=True)[:max_papers]
        lines = [f"当前论文池共 {len(self.papers)} 篇，以下是其中相关性最高的 {len(sorted_papers)} 篇："]
        for i, p in enumerate(sorted_papers, 1):
            abstract_snippet = p["abstract"][:150].strip()
            if len(p["abstract"]) > 150:
                abstract_snippet += "..."
            kw = p.get("summary", "无总结")
            lines.append(
                f"[{i}] {p['title']}\n"
                f"     arXiv ID: {p['arxiv_id']} | 相关性: {p['relevance']:.2f} | 已扩展: {p['expanded']}\n"
                f"     一句话总结: {kw}"
            )
        return "\n".join(lines)


# ============================================================
# 5. 动作解析与模型决策（强调原子词关键词）
# ============================================================
def parse_actions_json(text: str) -> Optional[List[Dict]]:
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
            return data.get("actions", [])
        except json.JSONDecodeError as e:
            log_result(f"JSON代码块解析失败: {e}")

    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        json_str = text[start:end + 1]
        try:
            data = json.loads(json_str)
            return data.get("actions", [])
        except json.JSONDecodeError as e:
            log_result(f"纯JSON解析失败: {e}")

    try:
        data = json.loads(text.strip())
        return data.get("actions", [])
    except json.JSONDecodeError:
        pass

    log_result(f"所有JSON解析方法均失败，原始输出: {text[:200]}")
    return None


def generate_actions(user_query: str,
                     pool_summary: str,
                     history: List[Dict[str, str]],
                     round_num: int,
                     catalog: dict,
                     skill_loaded: bool,
                     pool_size: int,
                     used_keywords: Set[str]) -> List[Dict]:
    base_prompt = (
        "你是一个专业的学术论文搜索助手。动态决定每一步是使用 Search 还是 Expand 工具来获取更多相关论文。\n\n"
        "可用工具：\n"
        "1. Search：在 arXiv 上搜索论文，参数 keywords（列表，每个是英文短语）。\n"
        "2. Expand：对一篇已拥有的论文扩展其参考文献，参数 arxiv_ids（arXiv ID 列表）。\n"
        "3. read_skill：加载一个技能的完整内容（参数 name）。\n\n"
    )
    if not skill_loaded and catalog:
        base_prompt += (
            "**重要规则：你尚未加载任何技能。第一步必须调用 read_skill 加载 'academic-search' 技能。**\n\n"
        )
    else:
        base_prompt += (
            "规则：\n"
            "- 技能已加载，请严格遵循技能内容中的搜索策略。\n"
            "- **关键词必须是由 2-3 个核心原子词组成的短查询**，如 'LLM data synthesis', '3D scene foundation model', 'video generation diffusion'。\n"
            "- 原子词包括：领域标签（LLM, VLM, 3D, video）、任务术语（synthesis, scaling, understanding）、方法名（diffusion, transformer）等。\n"
            "- **绝对不允许使用已经搜索过的关键词**。如果当前轮次提供的已用关键词列表中包含你想用的词，必须重新组合新的原子词短语。\n"
            "- **禁止使用超过 4 个词的长短语，禁止出现介词、冠词或自然语言句子。**\n"
            "- 如果论文池信息不足，优先使用 Search 探索新方向，且必须从技能表的扩展词中选择原子概念并重新组合。\n"
            "- **绝对目标：必须至少收集到 50 篇相关论文。只要论文池总数少于 50 篇，就绝对不允许返回空动作列表。**\n"
            "- 最多返回3个动作。\n\n"
        )

    skills_prompt = build_skills_prompt(catalog) if catalog else ""
    if skills_prompt and not skill_loaded:
        skills_prompt += "\n**注意**：请先使用 read_skill 加载技能。"
    system_prompt = base_prompt + skills_prompt

    used_kw_str = ", ".join(sorted(used_keywords)) if used_keywords else "无"
    user_message = (
        f"用户研究需求：{user_query}\n"
        f"当前是第 {round_num} 轮。\n"
        f"论文池状态：\n{pool_summary}\n"
        f"目前论文池共有 {pool_size} 篇论文，目标至少 50 篇。\n"
        f"已经搜索过的关键词：{used_kw_str}\n"
        f"**警告：绝对不能使用上述任何一个关键词，必须生成全新的 2-3 个原子词组合！**\n"
        f"请生成由 2-3 个核心原子词组成的新英文搜索短语。"
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-12:])
    messages.append({"role": "user", "content": user_message})

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=500,
            temperature=0.3,
        )
        text = resp.choices[0].message.content
        log_result(f"模型原始输出：{text}")

        actions = parse_actions_json(text)
        if actions is None:
            log_result(f"JSON 解析失败，回退到默认动作")
            if not skill_loaded and catalog:
                return [{"tool": "read_skill", "name": "academic-search"}]
            else:
                return [{"tool": "Search", "keywords": [user_query]}]
        return actions
    except Exception as e:
        log_result(f"模型调用失败：{e}")
        if not skill_loaded and catalog:
            return [{"tool": "read_skill", "name": "academic-search"}]
        else:
            return [{"tool": "Search", "keywords": [user_query]}]

# ============================================================
# 5.5 智能生成搜索关键词（原子词组合，并考虑技能扩展）
# ============================================================
def generate_search_keywords(user_query: str, pool: "PaperPool", skill_content: str, used_keywords: Set[str]) -> List[str]:
    top_papers = sorted(pool.papers.values(), key=lambda x: x["relevance"], reverse=True)[:5]
    papers_context = ""
    if top_papers:
        papers_context = "当前论文池中相关性较高的论文：\n"
        for i, p in enumerate(top_papers, 1):
            papers_context += f"{i}. 标题: {p['title']}\n   摘要片段: {p.get('abstract', '')[:150]}...\n"
    else:
        papers_context = "论文池为空。\n"

    skill_context = ""
    if skill_content:
        skill_context = f"已加载的技能指导（摘要）：\n{skill_content[:800]}...\n"

    used_str = ", ".join(sorted(used_keywords)) if used_keywords else "无"

    prompt = f"""你是学术搜索专家。根据以下信息，生成 2-3 个由 2-4 个原子词组成的精准英文搜索短语。
要求：
- 每个短语必须是核心概念的组合，例如 "3D scene understanding LLM" 或 "foundation model 3D Gaussian Splatting"。
- 必须包含领域原子词（如 LLM, transformer, 3D, video, agent, foundation model 等）并结合具体任务术语。
- 不要重复已经搜索过的关键词。
- 参考技能扩展表中的概念和术语，但重新组合成新的短语。
- 输出 JSON 数组，例如：["keyword1", "keyword2"]

用户原始需求：{user_query}
{papers_context}
{skill_context}
已经搜索过的关键词：{used_str}
请生成 2-3 个新的、不同的原子词组合搜索短语。"""

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.4,
        )
        text = resp.choices[0].message.content.strip()
        arr_match = re.search(r'\[.*\]', text, re.DOTALL)
        if arr_match:
            keywords = json.loads(arr_match.group())
            if isinstance(keywords, list) and len(keywords) > 0:
                log_result(f"  智能生成关键词: {keywords}")
                return keywords[:3]
    except Exception as e:
        log_result(f"  智能生成关键词失败: {e}")

    words = re.findall(r'\b[A-Za-z]{3,}\b', user_query)
    fallback = [' '.join(words[i:i+3]) for i in range(0, len(words), 3) if len(' '.join(words[i:i+3])) > 5]
    if not fallback:
        fallback = [user_query]
    log_result(f"  回退使用简单关键词: {fallback[:2]}")
    return fallback[:2]


# ============================================================
# 6. 日志辅助
# ============================================================
def log_result(message: str):
    global LOG_FILE
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


# ============================================================
# 7. 主搜索循环
# ============================================================
def run_agent(user_query: str):
    global LOG_FILE
    date_str = datetime.now().strftime("%Y-%m-%d")
    LOG_FILE = Path(f"{date_str}.log")
    log_result(f"=== 新任务: {user_query} ===")
    print(f"日志文件: {LOG_FILE}")

    catalog = load_catalog()
    skill_loaded = False
    skill_content = ""

    pool = PaperPool(user_query)
    print(f"\n用户需求: {user_query}")

    history = []
    prev_final_tool_type = None
    last_search_keywords_used = []
    used_search_keywords_set = set()
    force_search_next = False

    for round_num in range(1, MAX_ROUNDS + 1):
        round_title = f"=== 第 {round_num} 轮开始 ==="
        print(f"\n{round_title}")
        log_result(round_title)

        round_add_limit = min(INIT_ADD_LIMIT + ADD_STEP * (round_num - 1), MAX_ADD_LIMIT)
        log_result(f"本轮论文添加上限: {round_add_limit}")

        pool_summary = pool.get_summary()
        print(f"[论文池状态]\n{pool_summary}")

        if force_search_next:
            log_result("强制搜索模式：论文池不足50篇，自动生成搜索关键词")
            new_keywords = generate_search_keywords(user_query, pool, skill_content, used_search_keywords_set)
            raw_actions = [{"tool": "Search", "keywords": new_keywords}]
            force_search_next = False
        else:
            print(f"\n[模型决策] 正在生成动作...")
            raw_actions = generate_actions(user_query, pool_summary, history, round_num,
                                           catalog, skill_loaded, len(pool.papers),
                                           used_search_keywords_set)
            raw_actions = raw_actions[:MAX_ACTIONS_PER_ROUND]

        # 处理 read_skill
        read_skill_actions = [act for act in raw_actions if act.get("tool") == "read_skill"]
        if read_skill_actions and not skill_loaded:
            skill_name = read_skill_actions[0].get("name")
            if skill_name and skill_name in catalog:
                skill_content = catalog[skill_name]["body"]
                skill_loaded = True
                history.append({
                    "role": "assistant",
                    "content": f"已加载技能「{skill_name}」，内容如下：\n\n{skill_content}\n\n请遵循其中的指导策略，继续使用 Search 或 Expand 工具。"
                })
                print(f"\n  [技能加载] 已加载 {skill_name}，共 {len(skill_content)} 字符")
                log_result(f"第{round_num}轮 加载技能 {skill_name}")
                continue
            else:
                print(f"\n  [错误] 未知技能: {skill_name}")
                log_result(f"第{round_num}轮 尝试加载未知技能: {skill_name}")

        raw_actions = [act for act in raw_actions if act.get("tool") in ("Search", "Expand")]

        if not raw_actions:
            if len(pool.papers) < 50:
                log_result("模型返回空动作，但论文池不足50篇，强制生成搜索关键词继续")
                new_keywords = generate_search_keywords(user_query, pool, skill_content, used_search_keywords_set)
                raw_actions = [{"tool": "Search", "keywords": new_keywords}]
            else:
                print("[模型决策] 决定结束搜索（无动作）。")
                log_result(f"第{round_num}轮 模型返回空动作，任务结束")
                break

        if not raw_actions:
            raw_tool_type = 'none'
        else:
            tool_names = [act.get("tool") for act in raw_actions if act.get("tool")]
            if all(t == "Search" for t in tool_names):
                raw_tool_type = 'search'
            elif all(t == "Expand" for t in tool_names):
                raw_tool_type = 'expand'
            else:
                raw_tool_type = 'mixed'

        forced = False
        if prev_final_tool_type is not None and prev_final_tool_type in ('search', 'expand') and raw_tool_type == prev_final_tool_type:
            log_result(f"检测到连续两轮动作相同（{prev_final_tool_type}），强制切换为相反工具")
            if prev_final_tool_type == 'search':
                unexpanded = pool.get_unexpanded(limit=MAX_EXPAND_BATCH)
                if unexpanded:
                    expand_ids = [aid for aid, _ in unexpanded]
                    raw_actions = [{"tool": "Expand", "arxiv_ids": expand_ids}]
                    raw_tool_type = 'expand'
                    forced = True
                    log_result(f"    强制转换为 Expand，目标 ID: {expand_ids}")
                else:
                    new_keywords = generate_search_keywords(user_query, pool, skill_content, used_search_keywords_set)
                    raw_actions = [{"tool": "Search", "keywords": new_keywords}]
                    raw_tool_type = 'search'
                    forced = True
                    log_result(f"    无未扩展论文，改为智能搜索，关键词: {new_keywords}")
            else:
                new_keywords = generate_search_keywords(user_query, pool, skill_content, used_search_keywords_set)
                raw_actions = [{"tool": "Search", "keywords": new_keywords}]
                raw_tool_type = 'search'
                forced = True
                log_result(f"    强制转换为 Search，智能关键词: {new_keywords}")
        # --- 硬性关键词去重：若模型返回的关键词已在 used_search_keywords_set 中，强制替换 ---
        for act in raw_actions:
            if act.get("tool") == "Search":
                keywords = act.get("keywords", [])
                new_keywords = []
                for kw in keywords:
                    if kw in used_search_keywords_set:
                        log_result(f"  检测到重复关键词 '{kw}'，自动替换")
                    else:
                        new_keywords.append(kw)
                if not new_keywords:
                    # 所有关键词都重复，用智能生成替换
                    new_keywords = generate_search_keywords(user_query, pool, skill_content, used_search_keywords_set)
                    log_result(f"  所有关键词均重复，智能生成新关键词: {new_keywords}")
                act["keywords"] = new_keywords
        # -------------------------------------------------------------------------------------urll';ml
        action_desc = json.dumps(raw_actions, ensure_ascii=False)
        print(f"[模型决策] 本轮动作：{action_desc}")
        log_result(f"第{round_num}轮 动作：{action_desc}")

        round_new_papers = []
        feedback_lines = []

        for act in raw_actions:
            tool = act.get("tool")
            if tool == "Search":
                keywords = act.get("keywords", [])
                if not isinstance(keywords, list):
                    keywords = [keywords]
                for kw in keywords:
                    used_search_keywords_set.add(kw)
                last_search_keywords_used = keywords.copy()
                print(f"\n  [Search] 关键词: {keywords}")
                for kw in keywords:
                    papers, _ = search_arxiv(kw, max_results=SEARCH_MAX_RESULTS)
                    if papers:
                        print(f"    关键词 '{kw}': 找到 {len(papers)} 篇")
                        round_new_papers.extend(papers)
                    else:
                        print(f"    关键词 '{kw}': 无结果")
                feedback_lines.append(f"Search {keywords}: 找到 {sum(1 for p in round_new_papers if p['arxiv_id'] not in pool.papers)} 篇新论文候选")

            elif tool == "Expand":
                arxiv_ids = act.get("arxiv_ids", [])
                if not isinstance(arxiv_ids, list):
                    arxiv_ids = [arxiv_ids]
                original_count = len(arxiv_ids)
                arxiv_ids = [aid for aid in arxiv_ids if aid not in pool.expanded]
                if original_count > len(arxiv_ids):
                    log_result(f"    过滤已扩展论文: {set(arxiv_ids).symmetric_difference(set(act.get('arxiv_ids', [])))}")
                if not arxiv_ids:
                    unexpanded = pool.get_unexpanded(limit=MAX_EXPAND_BATCH)
                    if unexpanded:
                        arxiv_ids = [aid for aid, _ in unexpanded]
                        print(f"  [Expand] 模型指定ID均已扩展，自动选取未扩展: {arxiv_ids}")
                    else:
                        print(f"  [Expand] 无未扩展论文，跳过")
                        feedback_lines.append("Expand: 无未扩展论文可用")
                        continue
                arxiv_ids = arxiv_ids[:MAX_EXPAND_BATCH]
                for aid in arxiv_ids:
                    print(f"  [Expand] 扩展论文: {aid}")
                    refs, _ = expand_paper(aid, max_results=EXPAND_MAX_RESULTS)
                    if refs:
                        round_new_papers.extend(refs)
                    pool.mark_expanded(aid)
                feedback_lines.append(f"Expand {arxiv_ids}: 获取到 {sum(1 for p in round_new_papers if p['arxiv_id'] not in pool.papers)} 篇新论文候选")

            else:
                print(f"  未知工具 '{tool}'，忽略")

        if round_new_papers:
            added = pool.add_papers(round_new_papers, max_add=round_add_limit)
            any_new_papers = added > 0
        else:
            added = 0
            any_new_papers = False

        feedback_lines.append(f"本轮实际加入 {added} 篇（上限 {round_add_limit}）")
        print(f"[本轮结果] {feedback_lines[-1]}")
        log_result(f"第{round_num}轮 结果: {feedback_lines[-1]}")

        if not raw_actions:
            final_tool_type = 'none'
        else:
            tool_names_final = [act.get("tool") for act in raw_actions if act.get("tool")]
            if all(t == "Search" for t in tool_names_final):
                final_tool_type = 'search'
            elif all(t == "Expand" for t in tool_names_final):
                final_tool_type = 'expand'
            else:
                final_tool_type = 'mixed'
        prev_final_tool_type = final_tool_type

        history.append({
            "role": "assistant",
            "content": f"第{round_num}轮执行动作：{action_desc}\n结果：{feedback_lines[-1]}"
        })

        print(f"\n[本轮结束] 当前论文池共 {len(pool.papers)} 篇")
        log_result(f"第{round_num}轮结束，论文池总量：{len(pool.papers)} 篇")

        if round_num >= 3 and not any_new_papers:
            last_two_actions = history[-2:] if len(history) >= 2 else []
            no_new_count = sum(1 for h in last_two_actions if "实际加入 0 篇" in h.get("content", ""))
            if no_new_count >= 2:
                if len(pool.papers) < 50:
                    print("\n[早停延缓] 论文池不足50篇，强制继续搜索。")
                    log_result("连续两轮无新增论文，但论文池不足50篇，强制生成新关键词搜索")
                    force_search_next = True
                else:
                    print("\n[早停] 连续两轮无新增论文，停止搜索。")
                    log_result("连续两轮无新增论文，提前结束")
                    break

    # 最终输出
    print("\n" + "="*50)
    print("最终论文池")
    print("="*50)
    sorted_papers = sorted(pool.papers.values(), key=lambda x: x["relevance"], reverse=True)
    for i, p in enumerate(sorted_papers[:50], 1):
        print(f"{i}. {p['title']} ({p['arxiv_id']}) [相关性: {p['relevance']:.2f}]")
        print(f"   总结: {p.get('summary', '无总结')}")
    if len(sorted_papers) > 50:
        print(f"... 共 {len(sorted_papers)} 篇")

    log_result("=== 最终论文池（含总结） ===")
    for p in sorted_papers:
        log_result(f"{p['title']} ({p['arxiv_id']}) [相关性: {p['relevance']:.2f}] 总结: {p.get('summary', '无总结')}")
    log_result("=== 任务结束 ===\n")


def main():
    parser = argparse.ArgumentParser(prog="paper-scout-agent")
    parser.add_argument("prompt", nargs="+", help="搜索查询")
    args = parser.parse_args()
    user_query = " ".join(args.prompt)
    run_agent(user_query)


if __name__ == "__main__":
    main()