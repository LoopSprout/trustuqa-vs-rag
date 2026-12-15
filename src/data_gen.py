"""Generate the self-contained controlled benchmark.

All entities, facts and questions are synthetic (so the LLM cannot answer from
parametric knowledge).  The generated files are:

    data/sources/tables/{books,employees,movies}.tsv   (tab separated)
    data/sources/kg.txt                                 (h \t r \t t)
    data/sources/tkg.txt                                (h \t r \t t \t start \t end)
    data/benchmark/questions.json                       (questions + gold answers/evidence/queries)

Every question carries:
  - gold_answer (list of strings; ["无法回答"] for unanswerable questions)
  - gold_type: "set" | "number" | "unanswerable"
  - gold_evidence: list of evidence unit ids used by the RAG baselines
  - gold_queries: list of TrustUQA LLM-query strings (validated by the adapter)
  - target_type: table answer column (or None)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- data
BOOKS_COLS = ["书名", "作者", "出版年", "页数", "评分", "体裁"]
BOOKS_ROWS = [
    ["星海彼岸", "沈青禾", "2008", "302", "9.3", "科幻"],
    ["旧城灯火", "陆知微", "1993", "191", "9.4", "小说"],
    ["长夜将明", "顾南乔", "1991", "359", "9.0", "小说"],
    ["雾港迷踪", "苏砚", "1999", "467", "9.1", "推理"],
    ["风起云间", "苏砚", "2012", "291", "8.5", "小说"],
    ["时间拾遗", "周衡", "1988", "210", "9.1", "科普"],
    ["万物简录", "叶疏桐", "2014", "440", "9.1", "历史"],
    ["孤岛纪年", "林渡", "1982", "360", "9.2", "小说"],
    ["银河信使", "沈青禾", "2012", "380", "9.2", "科幻"],
    ["银月谜案", "苏砚", "2006", "420", "9.3", "推理"],
    ["长河落日", "温以宁", "1991", "535", "9.0", "小说"],
    ["量子微光", "周衡", "2006", "372", "9.2", "科普"],
]

EMP_COLS = ["姓名", "部门", "职级", "薪资", "入职年", "城市"]
EMP_ROWS = [
    ["张伟", "研发部", "P6", "32000", "2018", "云州"],
    ["李娜", "研发部", "P7", "42000", "2015", "云州"],
    ["王强", "研发部", "P5", "25000", "2021", "临海"],
    ["刘洋", "产品部", "P6", "30000", "2019", "青川"],
    ["陈静", "产品部", "P7", "40000", "2016", "青川"],
    ["杨帆", "设计部", "P5", "24000", "2020", "松原"],
    ["赵敏", "设计部", "P6", "31000", "2017", "松原"],
    ["周杰", "运营部", "P4", "18000", "2022", "临海"],
    ["吴磊", "研发部", "P8", "55000", "2012", "云州"],
    ["郑爽", "运营部", "P6", "29000", "2018", "青川"],
    ["孙悦", "产品部", "P5", "26000", "2021", "松原"],
    ["马超", "研发部", "P6", "33000", "2020", "临海"],
]

MOVIE_COLS = ["电影", "导演", "年份", "票房", "类型", "时长"]
MOVIE_ROWS = [
    ["星海远征", "陈屿", "2019", "46.9", "科幻", "125"],
    ["旧梦阑珊", "林知秋", "1993", "0.3", "剧情", "171"],
    ["风起长安", "姜远", "2010", "6.6", "喜剧", "132"],
    ["灵珠闹海", "赵一舟", "2019", "50.4", "动画", "110"],
    ["孤狼行动", "吴戈", "2017", "56.9", "动作", "123"],
    ["微光之城", "文清", "2018", "31.0", "剧情", "117"],
    ["梦之边境", "陆鸣", "2010", "4.6", "科幻", "148"],
    ["时空回响", "陆鸣", "2014", "8.7", "科幻", "169"],
    ["云端少女", "白川", "2001", "4.9", "动画", "125"],
    ["月下奇缘", "刘远", "1995", "0.5", "喜剧", "95"],
    ["碧海突围", "林超", "2018", "36.5", "动作", "138"],
    ["功夫梦影", "周正", "2004", "1.7", "喜剧", "95"],
]

TABLES: Dict[str, Dict[str, Any]] = {
    "books": {"cols": BOOKS_COLS, "rows": BOOKS_ROWS},
    "employees": {"cols": EMP_COLS, "rows": EMP_ROWS},
    "movies": {"cols": MOVIE_COLS, "rows": MOVIE_ROWS},
}

# ---------------------------------------------------------------- knowledge graph
KG_TRIPLES: List[Tuple[str, str, str]] = [
    # 沈知远
    ("沈知远", "出生于", "云州"), ("沈知远", "就读于", "北辰大学"), ("沈知远", "任职于", "星河科技"),
    ("沈知远", "研究领域", "人工智能"), ("沈知远", "获颁", "华光奖"), ("沈知远", "导师", "顾北辰"),
    # 林若溪
    ("林若溪", "出生于", "临海"), ("林若溪", "就读于", "云州理工大学"), ("林若溪", "任职于", "青川生物"),
    ("林若溪", "研究领域", "生物工程"), ("林若溪", "获颁", "星火奖"), ("林若溪", "导师", "苏蔓"),
    # 周予安
    ("周予安", "出生于", "青川"), ("周予安", "就读于", "北辰大学"), ("周予安", "任职于", "远山能源"),
    ("周予安", "研究领域", "新能源"), ("周予安", "获颁", "青藤奖"), ("周予安", "导师", "顾北辰"),
    # 顾北辰
    ("顾北辰", "出生于", "云州"), ("顾北辰", "就读于", "北辰大学"), ("顾北辰", "任职于", "北辰大学"),
    ("顾北辰", "研究领域", "人工智能"), ("顾北辰", "获颁", "华光奖"),
    # 苏蔓
    ("苏蔓", "出生于", "临海"), ("苏蔓", "就读于", "临海工程学院"), ("苏蔓", "任职于", "青川生物"),
    ("苏蔓", "研究领域", "生物工程"), ("苏蔓", "获颁", "华光奖"),
    # 陈一鸣
    ("陈一鸣", "出生于", "松原"), ("陈一鸣", "就读于", "云州理工大学"), ("陈一鸣", "任职于", "星河科技"),
    ("陈一鸣", "研究领域", "量子计算"), ("陈一鸣", "获颁", "星火奖"), ("陈一鸣", "导师", "沈知远"),
    # 许清和
    ("许清和", "出生于", "星港"), ("许清和", "就读于", "北辰大学"), ("许清和", "任职于", "北辰大学"),
    ("许清和", "研究领域", "材料科学"), ("许清和", "获颁", "青藤奖"),
    # 唐雪
    ("唐雪", "出生于", "青川"), ("唐雪", "就读于", "临海工程学院"), ("唐雪", "任职于", "远山能源"),
    ("唐雪", "研究领域", "新能源"), ("唐雪", "获颁", "星火奖"), ("唐雪", "导师", "周予安"),
    # 江阔
    ("江阔", "出生于", "云州"), ("江阔", "就读于", "云州理工大学"), ("江阔", "任职于", "星河科技"),
    ("江阔", "研究领域", "人工智能"), ("江阔", "获颁", "青藤奖"), ("江阔", "导师", "沈知远"),
    # 白露
    ("白露", "出生于", "星港"), ("白露", "就读于", "北辰大学"), ("白露", "任职于", "临海智库"),
    ("白露", "研究领域", "量子计算"), ("白露", "获颁", "华光奖"),
    # 机构总部
    ("星河科技", "总部位于", "云州"), ("青川生物", "总部位于", "临海"), ("远山能源", "总部位于", "青川"),
    ("北辰大学", "总部位于", "云州"), ("云州理工大学", "总部位于", "云州"),
    ("临海工程学院", "总部位于", "临海"), ("临海智库", "总部位于", "星港"),
]

# ------------------------------------------------------------ temporal knowledge graph
# (h, r, t, start, end) -- inclusive interval
TKG_FACTS: List[Tuple[str, str, str, int, int]] = [
    ("沈知远", "担任", "首席执行官", 2015, 2020),
    ("林若溪", "担任", "技术总监", 2018, 2022),
    ("周予安", "担任", "财务总监", 2016, 2019),
    ("顾北辰", "担任", "首席科学家", 2014, 2023),
    ("苏蔓", "担任", "首席科学家", 2020, 2024),
    ("陈一鸣", "担任", "技术总监", 2021, 2025),
    ("许清和", "担任", "首席执行官", 2021, 2026),
    ("唐雪", "担任", "财务总监", 2020, 2023),
    ("江阔", "担任", "技术总监", 2015, 2019),
    ("白露", "担任", "首席科学家", 2019, 2022),
    ("沈知远", "担任", "首席科学家", 2021, 2024),
    ("林若溪", "担任", "首席执行官", 2023, 2026),
    ("顾北辰", "担任", "顾问", 2024, 2026),
    ("周予安", "担任", "首席执行官", 2020, 2023),
]


# --------------------------------------------------------------------------- helpers
def fmt_num(x: float) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def row_ev(table: str, idx0: int) -> str:
    return f"table:{table}:row:{idx0 + 1}"


def kg_ev(idx0: int) -> str:
    return f"kg:t:{idx0}"


def tkg_ev(idx0: int) -> str:
    return f"tkg:{idx0}"


def table_answer(table: str, target_col: str, rows_idx: List[int]) -> List[str]:
    cols = TABLES[table]["cols"]
    j = cols.index(target_col)
    return [TABLES[table]["rows"][i][j] for i in rows_idx]


def make_q(
    qid: str,
    source: str,
    source_id: str,
    category: str,
    question: str,
    answerable: bool,
    gold_answer: List[str],
    gold_type: str,
    gold_evidence: List[str],
    gold_queries: List[str],
    target_type: Optional[str] = None,
    numeric_tol: float = 0.0,
    notes: str = "",
) -> Dict[str, Any]:
    return {
        "id": qid,
        "source": source,
        "source_id": source_id,
        "category": category,
        "question": question,
        "answerable": answerable,
        "gold_answer": gold_answer,
        "gold_type": gold_type,
        "gold_evidence": sorted(set(gold_evidence)),
        "gold_queries": gold_queries,
        "target_type": target_type,
        "numeric_tol": numeric_tol,
        "notes": notes,
    }


# ------------------------------------------------------------------- table questions
def build_table_questions() -> List[Dict[str, Any]]:
    qs: List[Dict[str, Any]] = []
    # ---------------- books ----------------
    rows = BOOKS_ROWS
    def b_idx(pred): return [i for i, r in enumerate(rows) if pred(r)]
    def b_ev(idxs): return [row_ev("books", i) for i in idxs]

    idx = b_idx(lambda r: r[5] == "推理")
    qs.append(make_q("tab_books_01", "table", "books", "lookup_by_category",
                     "体裁是推理的书有哪些？", True, table_answer("books", "书名", idx), "set",
                     b_ev(idx), ["get_information(relation='体裁', tail_entity='推理')"], "书名"))
    idx = b_idx(lambda r: int(r[2]) > 2005)
    qs.append(make_q("tab_books_02", "table", "books", "lookup_by_number",
                     "出版年大于 2005 年的书有哪些？", True, table_answer("books", "书名", idx), "set",
                     b_ev(idx), ["get_information(relation='出版年', tail_entity>'2005')"], "书名"))
    idx = b_idx(lambda r: r[5] == "科幻" and int(r[2]) > 2005)
    qs.append(make_q("tab_books_03", "table", "books", "multi_condition",
                     "体裁是科幻且出版年大于 2005 年的书有哪些？", True, table_answer("books", "书名", idx), "set",
                     b_ev(idx),
                     ["get_information(relation='体裁', tail_entity='科幻', key='出版年', value>'2005')"], "书名"))
    idx = b_idx(lambda r: r[5] == "小说")
    qs.append(make_q("tab_books_04", "table", "books", "count",
                     "体裁是小说的书有多少本？", True, [str(len(idx))], "number",
                     b_ev(idx),
                     ["get_information(relation='体裁', tail_entity='小说')", "count(set='output_of_query1')"], None))
    all_idx = list(range(len(rows)))
    vals = [float(r[4]) for r in rows]
    qs.append(make_q("tab_books_05", "table", "books", "max",
                     "所有书籍中最高的评分是多少？", True, [fmt_num(max(vals))], "number",
                     b_ev(all_idx),
                     ["get_information(relation='评分')", "max(set='output_of_query1')"], None))
    vals = [float(r[3]) for r in rows]
    qs.append(make_q("tab_books_06", "table", "books", "min",
                     "所有书籍中最少的页数是多少？", True, [fmt_num(min(vals))], "number",
                     b_ev(all_idx),
                     ["get_information(relation='页数')", "min(set='output_of_query1')"], None))
    vals = [float(r[3]) for r in rows]
    qs.append(make_q("tab_books_07", "table", "books", "mean",
                     "所有书籍的平均页数是多少？", True, [fmt_num(round(sum(vals) / len(vals), 2))], "number",
                     b_ev(all_idx),
                     ["get_information(relation='页数')", "mean(set='output_of_query1')"], None, numeric_tol=0.05))
    idx = b_idx(lambda r: r[5] == "小说")
    qs.append(make_q("tab_books_08", "table", "books", "negation_count",
                     "不是小说的书有多少本？", True, [str(len(rows) - len(idx))], "number",
                     b_ev(all_idx),
                     ["get_information(relation='体裁', tail_entity='小说')",
                      "set_negation(set='output_of_query1')",
                      "count(set='output_of_query2')"], None))
    qs.append(make_q("tab_books_09", "table", "books", "unanswerable",
                     "《星海彼岸》的译者是谁？", False, ["无法回答"], "unanswerable", [], [], None))

    # ---------------- employees ----------------
    rows = EMP_ROWS
    def e_idx(pred): return [i for i, r in enumerate(rows) if pred(r)]
    def e_ev(idxs): return [row_ev("employees", i) for i in idxs]

    idx = e_idx(lambda r: r[1] == "产品部")
    qs.append(make_q("tab_emp_01", "table", "employees", "lookup_by_category",
                     "部门是产品部的员工有哪些？", True, table_answer("employees", "姓名", idx), "set",
                     e_ev(idx), ["get_information(relation='部门', tail_entity='产品部')"], "姓名"))
    idx = e_idx(lambda r: int(r[3]) > 30000)
    qs.append(make_q("tab_emp_02", "table", "employees", "lookup_by_number",
                     "薪资高于 30000 的员工有哪些？", True, table_answer("employees", "姓名", idx), "set",
                     e_ev(idx), ["get_information(relation='薪资', tail_entity>'30000')"], "姓名"))
    idx = e_idx(lambda r: r[1] == "研发部" and int(r[3]) > 30000)
    qs.append(make_q("tab_emp_03", "table", "employees", "multi_condition",
                     "部门是研发部且薪资高于 30000 的员工有哪些？", True, table_answer("employees", "姓名", idx), "set",
                     e_ev(idx),
                     ["get_information(relation='部门', tail_entity='研发部', key='薪资', value>'30000')"], "姓名"))
    idx = e_idx(lambda r: r[1] == "研发部")
    qs.append(make_q("tab_emp_04", "table", "employees", "count",
                     "部门是研发部的员工有多少人？", True, [str(len(idx))], "number",
                     e_ev(idx),
                     ["get_information(relation='部门', tail_entity='研发部')", "count(set='output_of_query1')"], None))
    all_idx = list(range(len(rows)))
    vals = [float(r[3]) for r in rows]
    qs.append(make_q("tab_emp_05", "table", "employees", "max",
                     "所有员工中最高的薪资是多少？", True, [fmt_num(max(vals))], "number",
                     e_ev(all_idx),
                     ["get_information(relation='薪资')", "max(set='output_of_query1')"], None))
    qs.append(make_q("tab_emp_06", "table", "employees", "min",
                     "所有员工中最低的薪资是多少？", True, [fmt_num(min(vals))], "number",
                     e_ev(all_idx),
                     ["get_information(relation='薪资')", "min(set='output_of_query1')"], None))
    qs.append(make_q("tab_emp_07", "table", "employees", "mean",
                     "所有员工的平均薪资是多少？", True, [fmt_num(round(sum(vals) / len(vals), 2))], "number",
                     e_ev(all_idx),
                     ["get_information(relation='薪资')", "mean(set='output_of_query1')"], None, numeric_tol=0.05))
    idx = e_idx(lambda r: r[1] == "研发部")
    qs.append(make_q("tab_emp_08", "table", "employees", "negation_count",
                     "不是研发部的员工有多少人？", True, [str(len(rows) - len(idx))], "number",
                     e_ev(all_idx),
                     ["get_information(relation='部门', tail_entity='研发部')",
                      "set_negation(set='output_of_query1')",
                      "count(set='output_of_query2')"], None))
    qs.append(make_q("tab_emp_09", "table", "employees", "unanswerable",
                     "张伟的毕业院校是哪所？", False, ["无法回答"], "unanswerable", [], [], None))

    # ---------------- movies ----------------
    rows = MOVIE_ROWS
    def m_idx(pred): return [i for i, r in enumerate(rows) if pred(r)]
    def m_ev(idxs): return [row_ev("movies", i) for i in idxs]

    idx = m_idx(lambda r: r[4] == "科幻")
    qs.append(make_q("tab_mov_01", "table", "movies", "lookup_by_category",
                     "类型是科幻的电影有哪些？", True, table_answer("movies", "电影", idx), "set",
                     m_ev(idx), ["get_information(relation='类型', tail_entity='科幻')"], "电影"))
    idx = m_idx(lambda r: float(r[3]) > 10)
    qs.append(make_q("tab_mov_02", "table", "movies", "lookup_by_number",
                     "票房高于 10 亿的电影有哪些？", True, table_answer("movies", "电影", idx), "set",
                     m_ev(idx), ["get_information(relation='票房', tail_entity>'10')"], "电影"))
    idx = m_idx(lambda r: r[4] == "科幻" and int(r[2]) > 2010)
    qs.append(make_q("tab_mov_03", "table", "movies", "multi_condition",
                     "类型是科幻且年份大于 2010 的电影有哪些？", True, table_answer("movies", "电影", idx), "set",
                     m_ev(idx),
                     ["get_information(relation='类型', tail_entity='科幻', key='年份', value>'2010')"], "电影"))
    idx = m_idx(lambda r: r[4] == "喜剧")
    qs.append(make_q("tab_mov_04", "table", "movies", "count",
                     "类型是喜剧的电影有多少部？", True, [str(len(idx))], "number",
                     m_ev(idx),
                     ["get_information(relation='类型', tail_entity='喜剧')", "count(set='output_of_query1')"], None))
    all_idx = list(range(len(rows)))
    vals = [float(r[3]) for r in rows]
    qs.append(make_q("tab_mov_05", "table", "movies", "max",
                     "所有电影中最高的票房是多少？", True, [fmt_num(max(vals))], "number",
                     m_ev(all_idx),
                     ["get_information(relation='票房')", "max(set='output_of_query1')"], None))
    vals = [float(r[5]) for r in rows]
    qs.append(make_q("tab_mov_06", "table", "movies", "min",
                     "所有电影中最短的时长是多少？", True, [fmt_num(min(vals))], "number",
                     m_ev(all_idx),
                     ["get_information(relation='时长')", "min(set='output_of_query1')"], None))
    vals = [float(r[3]) for r in rows]
    qs.append(make_q("tab_mov_07", "table", "movies", "mean",
                     "所有电影的平均票房是多少？", True, [fmt_num(round(sum(vals) / len(vals), 2))], "number",
                     m_ev(all_idx),
                     ["get_information(relation='票房')", "mean(set='output_of_query1')"], None, numeric_tol=0.05))
    idx = m_idx(lambda r: r[4] == "动作")
    qs.append(make_q("tab_mov_08", "table", "movies", "negation_count",
                     "不是动作片的电影有多少部？", True, [str(len(rows) - len(idx))], "number",
                     m_ev(all_idx),
                     ["get_information(relation='类型', tail_entity='动作')",
                      "set_negation(set='output_of_query1')",
                      "count(set='output_of_query2')"], None))
    qs.append(make_q("tab_mov_09", "table", "movies", "unanswerable",
                     "《星海远征》的配乐是谁？", False, ["无法回答"], "unanswerable", [], [], None))
    return qs


# ---------------------------------------------------------------------- KG questions
def build_kg_questions() -> List[Dict[str, Any]]:
    T = KG_TRIPLES
    def ev_for(**kw):
        out = []
        for i, (h, r, t) in enumerate(T):
            ok = True
            if "h" in kw and h != kw["h"]: ok = False
            if "r" in kw and r != kw["r"]: ok = False
            if "t" in kw and t != kw["t"]: ok = False
            if ok: out.append(kg_ev(i))
        return out
    def heads(**kw):
        return sorted({h for h, r, t in T if all(
            (k == "h" and h == v) or (k == "r" and r == v) or (k == "t" and t == v)
            for k, v in kw.items() if k in ("h", "r", "t"))}, )

    qs: List[Dict[str, Any]] = []
    def vals(h=None, r=None, t=None):
        return sorted({t_ for h_, r_, t_ in T if (h is None or h_ == h) and (r is None or r_ == r) and (t is None or t_ == t)})
    def heads_with(r=None, t=None):
        return sorted({h_ for h_, r_, t_ in T if (r is None or r_ == r) and (t is None or t_ == t)})
    # 1-hop forward
    qs.append(make_q("kg_01", "kg", "kg", "one_hop", "沈知远出生于哪个城市？", True,
                     vals(h="沈知远", r="出生于"), "set",
                     ev_for(h="沈知远", r="出生于"),
                     ["get_information(relation='出生于', head_entity='沈知远')"]))
    qs.append(make_q("kg_02", "kg", "kg", "one_hop", "林若溪获得过什么奖？", True,
                     vals(h="林若溪", r="获颁"), "set",
                     ev_for(h="林若溪", r="获颁"),
                     ["get_information(relation='获颁', head_entity='林若溪')"]))
    qs.append(make_q("kg_03", "kg", "kg", "one_hop", "顾北辰在哪所大学就读？", True,
                     vals(h="顾北辰", r="就读于"), "set",
                     ev_for(h="顾北辰", r="就读于"),
                     ["get_information(relation='就读于', head_entity='顾北辰')"]))
    qs.append(make_q("kg_04", "kg", "kg", "one_hop", "苏蔓的研究领域是什么？", True,
                     vals(h="苏蔓", r="研究领域"), "set",
                     ev_for(h="苏蔓", r="研究领域"),
                     ["get_information(relation='研究领域', head_entity='苏蔓')"]))
    qs.append(make_q("kg_05", "kg", "kg", "one_hop", "陈一鸣任职于哪家公司？", True,
                     vals(h="陈一鸣", r="任职于"), "set",
                     ev_for(h="陈一鸣", r="任职于"),
                     ["get_information(relation='任职于', head_entity='陈一鸣')"]))
    # 1-hop reverse
    qs.append(make_q("kg_06", "kg", "kg", "one_hop_reverse", "谁出生于临海？", True,
                     heads_with(r="出生于", t="临海"), "set",
                     ev_for(r="出生于", t="临海"),
                     ["get_information(relation='出生于', tail_entity='临海')"]))
    qs.append(make_q("kg_07", "kg", "kg", "one_hop_reverse", "谁获得了青藤奖？", True,
                     heads_with(r="获颁", t="青藤奖"), "set",
                     ev_for(r="获颁", t="青藤奖"),
                     ["get_information(relation='获颁', tail_entity='青藤奖')"]))
    qs.append(make_q("kg_08", "kg", "kg", "one_hop_reverse", "谁的研究领域是量子计算？", True,
                     heads_with(r="研究领域", t="量子计算"), "set",
                     ev_for(r="研究领域", t="量子计算"),
                     ["get_information(relation='研究领域', tail_entity='量子计算')"]))
    # intersection
    ans9 = sorted(set(heads_with(r="获颁", t="华光奖")) & set(heads_with(r="出生于", t="云州")))
    qs.append(make_q("kg_09", "kg", "kg", "intersection", "获得华光奖的人中，谁出生于云州？", True,
                     ans9, "set", sorted(set(ev_for(r="获颁", t="华光奖")) | set(ev_for(r="出生于", t="云州"))),
                     ["get_information(relation='获颁', tail_entity='华光奖', key='出生于', value='云州')"]))
    ans10 = sorted(set(heads_with(r="任职于", t="星河科技")) & set(heads_with(r="研究领域", t="人工智能")))
    qs.append(make_q("kg_10", "kg", "kg", "intersection", "在星河科技任职的人中，谁的研究领域是人工智能？", True,
                     ans10, "set", sorted(set(ev_for(r="任职于", t="星河科技")) | set(ev_for(r="研究领域", t="人工智能"))),
                     ["get_information(relation='任职于', tail_entity='星河科技', key='研究领域', value='人工智能')"]))
    # 2-hop chains
    chains = [
        ("kg_11", "陈一鸣的导师就读于哪所大学？", "陈一鸣", "导师", "就读于", "导师"),
        ("kg_12", "林若溪的导师在哪里任职？", "林若溪", "导师", "任职于", "导师"),
        ("kg_13", "唐雪的导师就读于哪所大学？", "唐雪", "导师", "就读于", "导师"),
        ("kg_14", "沈知远的导师出生于哪个城市？", "沈知远", "导师", "出生于", "导师"),
        ("kg_15", "沈知远任职的公司总部位于哪里？", "沈知远", "任职于", "总部位于", "任职于"),
        ("kg_16", "林若溪任职的公司总部位于哪里？", "林若溪", "任职于", "总部位于", "任职于"),
    ]
    for qid, question, start, r1, r2, _ in chains:
        mids = vals(h=start, r=r1)
        ans = sorted({t2 for m in mids for t2 in vals(h=m, r=r2)})
        ev = set(ev_for(h=start, r=r1))
        for m in mids:
            ev |= set(ev_for(h=m, r=r2))
        qs.append(make_q(qid, "kg", "kg", "two_hop", question, True, ans, "set", sorted(ev),
                         [f"get_information(relation='{r1}', head_entity='{start}')",
                          f"get_information(relation='{r2}', head_entity='output_of_query1')"]))
    # count
    ans17 = heads_with(r="任职于", t="北辰大学")
    qs.append(make_q("kg_17", "kg", "kg", "count", "任职于北辰大学的人有多少位？", True,
                     [str(len(ans17))], "number", ev_for(r="任职于", t="北辰大学"),
                     ["get_information(relation='任职于', tail_entity='北辰大学')",
                      "count(set='output_of_query1')"]))
    ans18 = heads_with(r="获颁", t="星火奖")
    qs.append(make_q("kg_18", "kg", "kg", "count", "获得星火奖的人有多少位？", True,
                     [str(len(ans18))], "number", ev_for(r="获颁", t="星火奖"),
                     ["get_information(relation='获颁', tail_entity='星火奖')",
                      "count(set='output_of_query1')"]))
    # unanswerable
    qs.append(make_q("kg_19", "kg", "kg", "unanswerable", "沈知远的妻子是谁？", False,
                     ["无法回答"], "unanswerable", [], []))
    qs.append(make_q("kg_20", "kg", "kg", "unanswerable", "谁出生于松原并获得过华光奖？", False,
                     ["无法回答"], "unanswerable", [], []))
    qs.append(make_q("kg_21", "kg", "kg", "unanswerable", "顾北辰的导师是谁？", False,
                     ["无法回答"], "unanswerable", [], []))
    return qs


# --------------------------------------------------------------------- TKG questions
def build_tkg_questions() -> List[Dict[str, Any]]:
    F = TKG_FACTS
    def active(pos: str, year: int) -> List[int]:
        return [i for i, (h, r, t, s, e) in enumerate(F) if t == pos and s <= year <= e]
    def facts_t(pos: str) -> List[int]:
        return [i for i, (h, r, t, s, e) in enumerate(F) if t == pos]
    def facts_h(h: str) -> List[int]:
        return [i for i, (x, r, t, s, e) in enumerate(F) if x == h]
    def find(h: str, t: str) -> int:
        for i, (x, r, tt, s, e) in enumerate(F):
            if x == h and tt == t:
                return i
        raise KeyError((h, t))
    def ev(idxs): return [tkg_ev(i) for i in idxs]

    qs: List[Dict[str, Any]] = []
    # year -> who holds position P
    for qid, year, pos in [
        ("tkg_01", 2017, "首席执行官"),
        ("tkg_02", 2022, "技术总监"),
        ("tkg_03", 2016, "财务总监"),
        ("tkg_04", 2019, "首席科学家"),
    ]:
        idxs = active(pos, year)
        ans = sorted({F[i][0] for i in idxs})
        qs.append(make_q(qid, "tkg", "tkg", "time_point", f"{year} 年谁担任{pos}？", True, ans, "set", ev(idxs),
                         [f"get_information(relation='担任', tail_entity='{pos}', key='time', value='{year}')"]))
    # start / end lookup
    for qid, h, pos, key in [
        ("tkg_05", "林若溪", "技术总监", "start_time"),
        ("tkg_06", "顾北辰", "首席科学家", "end_time"),
        ("tkg_07", "许清和", "首席执行官", "start_time"),
        ("tkg_08", "唐雪", "财务总监", "end_time"),
    ]:
        i = find(h, pos)
        val = F[i][3] if key == "start_time" else F[i][4]
        question = (f"{h}从哪一年开始担任{pos}？" if key == "start_time"
                    else f"{h}担任{pos}到哪一年结束？")
        qs.append(make_q(qid, "tkg", "tkg", "start_end", question, True, [str(val)], "number", ev([i]),
                         [f"get_information(relation='担任', head_entity='{h}', tail_entity='{pos}', key='{key}')"]))
    # min / max
    idxs = facts_t("技术总监")
    qs.append(make_q("tkg_09", "tkg", "tkg", "min_time",
                     "所有担任过技术总监的人中，最早的开始年份是哪一年？", True,
                     [str(min(F[i][3] for i in idxs))], "number", ev(idxs),
                     ["get_information(relation='担任', tail_entity='技术总监', key='start_time')",
                      "min(set='output_of_query1')"]))
    idxs = facts_t("首席执行官")
    qs.append(make_q("tkg_10", "tkg", "tkg", "max_time",
                     "所有担任过首席执行官的人中，最晚的结束年份是哪一年？", True,
                     [str(max(F[i][4] for i in idxs))], "number", ev(idxs),
                     ["get_information(relation='担任', tail_entity='首席执行官', key='end_time')",
                      "max(set='output_of_query1')"]))
    # count active at year
    for qid, year, pos in [
        ("tkg_11", 2020, "首席执行官"),
        ("tkg_12", 2022, "首席科学家"),
        ("tkg_15", 2018, "技术总监"),
    ]:
        idxs = active(pos, year)
        qs.append(make_q(qid, "tkg", "tkg", "count_time", f"{year} 年有多少人担任{pos}？", True,
                         [str(len(idxs))], "number", ev(idxs),
                         [f"get_information(relation='担任', tail_entity='{pos}', key='time', value='{year}')",
                          "count(set='output_of_query1')"]))
    # person at year -> position
    for qid, h, year in [("tkg_13", "林若溪", 2021), ("tkg_14", "沈知远", 2017)]:
        idxs = facts_h(h)
        ans = sorted({F[i][2] for i in idxs if F[i][3] <= year <= F[i][4]})
        qs.append(make_q(qid, "tkg", "tkg", "position_at_time", f"{year} 年{h}担任什么职位？", True,
                         ans, "set", ev(idxs),
                         [f"get_information(relation='担任', head_entity='{h}', key='time', value='{year}')"]))
    # unanswerable
    qs.append(make_q("tkg_16", "tkg", "tkg", "unanswerable", "2026 年谁担任财务总监？", False,
                     ["无法回答"], "unanswerable", [], []))
    qs.append(make_q("tkg_17", "tkg", "tkg", "unanswerable", "2013 年谁担任首席执行官？", False,
                     ["无法回答"], "unanswerable", [], []))
    return qs


# --------------------------------------------------------------------------- writers
def write_tsv(path: Path, header: List[str], rows: List[List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(r) + "\n")


def generate_all(project_root: str | Path) -> Dict[str, Any]:
    root = Path(project_root)
    # tables
    for name, t in TABLES.items():
        write_tsv(root / "data" / "sources" / "tables" / f"{name}.tsv", t["cols"], t["rows"])
    # kg
    (root / "data" / "sources").mkdir(parents=True, exist_ok=True)
    with open(root / "data" / "sources" / "kg.txt", "w", encoding="utf-8", newline="\n") as f:
        for h, r, t in KG_TRIPLES:
            f.write(f"{h}\t{r}\t{t}\n")
    with open(root / "data" / "sources" / "tkg.txt", "w", encoding="utf-8", newline="\n") as f:
        for h, r, t, s, e in TKG_FACTS:
            f.write(f"{h}\t{r}\t{t}\t{s}\t{e}\n")
    questions = build_table_questions() + build_kg_questions() + build_tkg_questions()
    # order: table, kg, tkg (already)
    bdir = root / "data" / "benchmark"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "questions.json").write_text(
        json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta = {
        "n_questions": len(questions),
        "by_source": {s: sum(1 for q in questions if q["source"] == s) for s in ["table", "kg", "tkg"]},
        "by_category": {},
        "unanswerable": sum(1 for q in questions if not q["answerable"]),
        "n_evidence_units": len(BOOKS_ROWS) + len(EMP_ROWS) + len(MOVIE_ROWS) + len(KG_TRIPLES) + len(TKG_FACTS),
    }
    for q in questions:
        meta["by_category"][q["category"]] = meta["by_category"].get(q["category"], 0) + 1
    (bdir / "benchmark_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parents[1] if len(sys.argv) < 2 else Path(sys.argv[1])
    m = generate_all(root)
    print(json.dumps(m, ensure_ascii=False, indent=2))
