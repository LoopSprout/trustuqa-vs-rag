"""TrustUQA pipeline with a local LLM as the query generator.

Flow (mirrors the paper's two-level query method):
    question + schema + few-shot examples
        -> LLM writes an "LLM query" (get_information / set / count / ...)
        -> target type + parameter values are aligned to Condition Graph nodes
        -> the *real* TrustUQA executor (vendor/trustuqa_core/cg.py) runs it
        -> final answer (no LLM answer generation on the main path)

Unsupported functions trigger a small LLM fallback (mirroring the paper's
"LLM function" fallback) and are counted separately.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .metrics import is_refusal, split_prediction
from .trustuqa_adapter import (
    ExecutionError,
    TrustUQAAdapter,
    UnsupportedFunction,
    get_entities,
    get_relations,
)

# --------------------------------------------------------------------------- prompts
TABLE_SYSTEM = """现在你要学习为自然语言问题写“条件图查询”。
条件图查询函数（只允许使用下列函数，每个 Query 只写一个函数调用，不能写 and/or 或解释）：
- get_information(relation, tail_entity, head_entity, key, value)
  * 按列名/关系检索：relation 是列名；字符串取值放在单引号里；五个参数可省略。
  * 数值比较只能写在 tail_entity 或 value 上：例如“出版年大于 2005”写 tail_entity>'2005'，不要写成 key>'2005'。
  * 两个条件同时满足：get_information(relation='类别列', tail_entity='类别值', key='数值列', value>'阈值')。
  * 取某列所有值：get_information(relation='列名')。
- set_intersection(set1, set2)、set_union(set1, set2)、set_difference(set1, set2)、set_negation(set)
- count(set)、max(set)、min(set)、mean(set)、sum(set)
约定：后续查询用 'output_of_queryN' 引用第 N 步结果（必须带单引号）；字符串一律用单引号括起来。
注意：题目给出的是“表的列名”和“一条示例记录”，表里还有其他行和其他取值；不要因为示例记录里没有某个取值就拒绝回答，应按列名和问题条件写出查询。
Target type 必须从本题给定的列名中选择（不要照抄示例里的“商品”），答案是数字时写 number；如果确实无法回答，只输出：无法回答。
输出必须严格采用以下格式：
## Target type: {列名或 number}
## Query:
Step1: 简述这一步做什么
Query1: "get_information(...)"
Step2: ...
Query2: "..." """


def _table_example(question: str, answer: str) -> Tuple[str, str]:
    schema = (
        "表的列名：商品、类别、价格、年份\n"
        "一条示例记录：商品=手表；类别=电子；价格=299；年份=2022\n"
        f"问题：{question}"
    )
    return schema, answer


TABLE_EXAMPLES = [
    _table_example(
        "类别是电子的商品有哪些？",
        '## Target type: {商品}\n## Query:\nStep1: 找出类别是电子的商品所在的行\nQuery1: "get_information(relation=\'类别\', tail_entity=\'电子\')"',
    ),
    _table_example(
        "年份大于 2000 的商品有哪些？",
        '## Target type: {商品}\n## Query:\nStep1: 找出年份大于 2000 的行\nQuery1: "get_information(relation=\'年份\', tail_entity>\'2000\')"',
    ),
    _table_example(
        "类别是电子且价格高于 100 的商品有哪些？",
        '## Target type: {商品}\n## Query:\nStep1: 找出类别是电子且价格高于 100 的行\nQuery1: "get_information(relation=\'类别\', tail_entity=\'电子\', key=\'价格\', value>\'100\')"',
    ),
    _table_example(
        "类别是电子的商品有多少个？",
        '## Target type: {number}\n## Query:\nStep1: 找出类别是电子的商品所在的行\nQuery1: "get_information(relation=\'类别\', tail_entity=\'电子\')"\nStep2: 统计上一步结果的数量\nQuery2: "count(set=\'output_of_query1\')"',
    ),
    _table_example(
        "所有商品中最高的价格是多少？",
        '## Target type: {number}\n## Query:\nStep1: 取出所有商品的价格\nQuery1: "get_information(relation=\'价格\')"\nStep2: 求最大值\nQuery2: "max(set=\'output_of_query1\')"',
    ),
    _table_example(
        "不是电子的商品有多少个？",
        '## Target type: {number}\n## Query:\nStep1: 找出类别是电子的商品所在的行\nQuery1: "get_information(relation=\'类别\', tail_entity=\'电子\')"\nStep2: 取补集\nQuery2: "set_negation(set=\'output_of_query1\')"\nStep3: 统计数量\nQuery3: "count(set=\'output_of_query2\')"',
    ),
    _table_example(
        "所有商品中最低的价格是多少？",
        '## Target type: {number}\n## Query:\nStep1: 取出所有商品的价格\nQuery1: "get_information(relation=\'价格\')"\nStep2: 求最小值\nQuery2: "min(set=\'output_of_query1\')"',
    ),
    _table_example(
        "所有商品的平均价格是多少？",
        '## Target type: {number}\n## Query:\nStep1: 取出所有商品的价格\nQuery1: "get_information(relation=\'价格\')"\nStep2: 求平均值\nQuery2: "mean(set=\'output_of_query1\')"',
    ),
]

KG_SYSTEM = """现在你要学习为自然语言问题写“条件图查询”。已知知识图谱的关系列表：{relations}。
条件图查询函数：
- get_information(relation, tail_entity, head_entity, key, value)：按关系和头/尾实体检索；五个参数均可省略。
- 多步查询可用 'output_of_query1'、'output_of_query2' 引用上一步结果。
- 统计函数：count(set)、max(set)、min(set)、mean(set)。
- 关系+尾实体+key+value 可以表达“在满足 relation=tail_entity 的人中，key=value 的人”。
输出格式（不要输出解释；如果无法回答，只输出：无法回答）：
Step1: 简述这一步做什么
Query1: "get_information(...)"
Step2: ...
Query2: "...\""""

KG_EXAMPLES = [
    (
        "Question: 张三出生于哪里？",
        'Step1: 查找张三的出生地\nQuery1: "get_information(relation=\'出生于\', head_entity=\'张三\')"',
    ),
    (
        "Question: 谁的导师是李四？",
        'Step1: 查找导师是李四的人\nQuery1: "get_information(relation=\'导师\', tail_entity=\'李四\')"',
    ),
    (
        "Question: 张三的导师出生于哪个城市？",
        'Step1: 查找张三的导师\nQuery1: "get_information(relation=\'导师\', head_entity=\'张三\')"\nStep2: 查找这些导师的出生地\nQuery2: "get_information(relation=\'出生于\', head_entity=\'output_of_query1\')"',
    ),
    (
        "Question: 获得甲奖的人中，谁出生于乙城？",
        'Step1: 找出同时满足两个条件的人\nQuery1: "get_information(relation=\'获颁\', tail_entity=\'甲奖\', key=\'出生于\', value=\'乙城\')"',
    ),
    (
        "Question: 获得甲奖的人有多少位？",
        'Step1: 找出获得甲奖的人\nQuery1: "get_information(relation=\'获颁\', tail_entity=\'甲奖\')"\nStep2: 统计人数\nQuery2: "count(set=\'output_of_query1\')"',
    ),
    (
        "Question: 张三在哪所大学就读？",
        'Step1: 查找张三就读的大学\nQuery1: "get_information(relation=\'就读于\', head_entity=\'张三\')"',
    ),
    (
        "Question: 谁获得了甲奖？",
        'Step1: 查找获得甲奖的人\nQuery1: "get_information(relation=\'获颁\', tail_entity=\'甲奖\')"',
    ),
    (
        "Question: 张三任职的公司总部位于哪里？",
        'Step1: 查找张三任职的公司\nQuery1: "get_information(relation=\'任职于\', head_entity=\'张三\')"\nStep2: 查找这些公司的总部所在地\nQuery2: "get_information(relation=\'总部位于\', head_entity=\'output_of_query1\')"',
    ),
]

TKG_SYSTEM = """现在你要学习为自然语言问题写“条件图查询”。已知时序知识图谱的关系列表：['担任']，另有三个内置时间关系：time、start_time、end_time。
事实形式为：某人在某年至某年担任某职位。条件图查询函数：
- get_information(relation, tail_entity, head_entity, key, value)
  1) 问“某年谁担任某职位”：key='time', value='年份', relation='担任', tail_entity='职位'
  2) 问“某人哪年开始/结束担任某职位”：key='start_time' 或 key='end_time', relation='担任', head_entity='某人', tail_entity='职位'
  3) 问“某年某人担任什么职位”：relation='担任', head_entity='某人', key='time', value='年份'
  4) 问“所有担任过某职位的人中最早的开始年份/最晚的结束年份”：key='start_time' 或 'end_time', relation='担任', tail_entity='职位'，再用 min/max
- 统计函数：count(set)、min(set)、max(set)、mean(set)。
- 后续查询可用 'output_of_queryN' 引用第 N 步结果。
输出格式（不要输出解释；如果无法回答，只输出：无法回答）：
Step1: 简述这一步做什么
Query1: "get_information(...)"
Step2: ...
Query2: "..." """

TKG_EXAMPLES = [
    (
        "Question: 2019 年谁担任经理？",
        'Step1: 查找 2019 年担任经理的人\nQuery1: "get_information(relation=\'担任\', tail_entity=\'经理\', key=\'time\', value=\'2019\')"',
    ),
    (
        "Question: 张三从哪一年开始担任经理？",
        'Step1: 查找张三担任经理的开始时间\nQuery1: "get_information(relation=\'担任\', head_entity=\'张三\', tail_entity=\'经理\', key=\'start_time\')"',
    ),
    (
        "Question: 张三担任经理到哪一年结束？",
        'Step1: 查找张三担任经理的结束时间\nQuery1: "get_information(relation=\'担任\', head_entity=\'张三\', tail_entity=\'经理\', key=\'end_time\')"',
    ),
    (
        "Question: 所有担任过经理的人中，最早的开始年份是哪一年？",
        'Step1: 找出所有担任过经理的任期的开始时间\nQuery1: "get_information(relation=\'担任\', tail_entity=\'经理\', key=\'start_time\')"\nStep2: 求最小年份\nQuery2: "min(set=\'output_of_query1\')"',
    ),
    (
        "Question: 2020 年有多少人担任经理？",
        'Step1: 查找 2020 年担任经理的人\nQuery1: "get_information(relation=\'担任\', tail_entity=\'经理\', key=\'time\', value=\'2020\')"\nStep2: 统计人数\nQuery2: "count(set=\'output_of_query1\')"',
    ),
    (
        "Question: 2020 年张三担任什么职位？",
        'Step1: 查找张三在 2020 年担任的职位\nQuery1: "get_information(relation=\'担任\', head_entity=\'张三\', key=\'time\', value=\'2020\')"',
    ),
    (
        "Question: 所有担任过经理的人中，最晚的结束年份是哪一年？",
        'Step1: 找出所有担任过经理的任期的结束时间\nQuery1: "get_information(relation=\'担任\', tail_entity=\'经理\', key=\'end_time\')"\nStep2: 求最大年份\nQuery2: "max(set=\'output_of_query1\')"',
    ),
    (
        "Question: 2019 年有多少人担任经理？",
        'Step1: 查找 2019 年担任经理的人\nQuery1: "get_information(relation=\'担任\', tail_entity=\'经理\', key=\'time\', value=\'2019\')"\nStep2: 统计人数\nQuery2: "count(set=\'output_of_query1\')"',
    ),
]

FALLBACK_SYSTEM = (
    "你是一个严谨的问答助手。请根据问题和已知的中间结果直接给出最终答案；"
    "如果无法确定，只回答“无法回答”。只输出最终答案，不要解释。多个答案用顿号分隔；数字只写数字。"
)


# --------------------------------------------------------------------------- parsing
def _normalize_quotes(text: str) -> str:
    return (
        text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
        .replace("（", "(").replace("）", ")").replace("：", ":").replace("，", ",")
    )


def parse_trustuqa_response(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    norm = _normalize_quotes(raw)
    # target type
    target_type: Optional[str] = None
    m = re.search(r"Target\s*type\s*:\s*\{?\s*([^}\n]+?)\s*\}?\s*(?:\n|$)", norm, flags=re.I)
    if m:
        tt = m.group(1).strip().strip("{} ")
        if tt and not re.fullmatch(r"(number|数字|数量|数值|count)", tt, flags=re.I):
            target_type = tt
    # queries
    queries: List[str] = []
    qmatches = re.findall(r"Query\s*\d+\s*:\s*\"([^\"]+)\"", norm)
    if not qmatches:
        qmatches = re.findall(r"Query\s*\d+\s*:\s*'([^']+)'", norm)
    if not qmatches:
        # tolerate missing quotes: take the rest of the line after QueryN:
        for line in norm.splitlines():
            lm = re.search(r"Query\s*\d+\s*:\s*(.+)$", line)
            if lm:
                cand = lm.group(1).strip().strip("\"'")
                if "(" in cand and ")" in cand:
                    qmatches.append(cand)
    for q in qmatches:
        q = q.strip()
        q = re.sub(r"^[\"']|[\"']$", "", q)
        if not q or "..." in q or "…" in q:
            continue
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*\(.*\)$", q):
            continue
        queries.append(q)
    # steps (text after StepN:)
    steps = [ln.strip() for ln in norm.splitlines() if re.match(r"\s*Step\s*\d+\s*:", ln)]
    no_query_signal = bool(re.search(r"(无法回答|无法确定|不能回答)", norm)) and not queries
    return {"target_type": target_type, "queries": queries, "steps": steps, "no_query_signal": no_query_signal}


# --------------------------------------------------------------------------- agent
class TrustUQAAgent:
    def __init__(self, adapter: TrustUQAAdapter, client, max_attempts: int = 2, demo_count: int | None = None):
        self.adapter = adapter
        self.client = client
        self.max_attempts = max_attempts
        # demo_count=None -> use all examples (paper uses 8 initial demos)
        self.demo_count = demo_count

    def _examples(self, examples):
        if self.demo_count is None:
            return list(examples)
        return list(examples[: max(1, int(self.demo_count))])

    # -------------------------------------------------------------- schema text
    def table_schema_text(self, table_name: str, question: str = "") -> str:
        path = self.table_paths[table_name]
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        header = lines[0].split("\t")
        first = lines[1].split("\t") if len(lines) > 1 else [""] * len(header)
        record = "；".join(f"{h}={v}" for h, v in zip(header, first))
        return (
            f"表的列名：{'、'.join(header)}\n"
            f"一条示例记录（仅示意格式，表中还有其他行和其他取值）：{record}\n"
            f"问题：{question}"
        )

    def prepare(self, table_dir: Path, kg_relations: List[str], tkg_relations: List[str]) -> None:
        self.table_paths = {p.stem: p for p in Path(table_dir).glob("*.tsv")}
        self.kg_relations = list(kg_relations)
        self.tkg_relations = list(tkg_relations)

    # -------------------------------------------------------------- prompts
    def build_messages(self, q: Dict[str, Any]) -> List[Dict[str, str]]:
        src = q["source"]
        if src == "table":
            schema = self.table_schema_text(q["source_id"], q["question"])
            msgs = [{"role": "system", "content": TABLE_SYSTEM}]
            for u, a in self._examples(TABLE_EXAMPLES):
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
            msgs.append({"role": "user", "content": schema})
            return msgs
        if src == "kg":
            sys = KG_SYSTEM.format(relations=self.kg_relations)
            msgs = [{"role": "system", "content": sys}]
            for u, a in self._examples(KG_EXAMPLES):
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
            msgs.append({"role": "user", "content": f"Question: {q['question']}"})
            return msgs
        if src == "tkg":
            msgs = [{"role": "system", "content": TKG_SYSTEM}]
            for u, a in self._examples(TKG_EXAMPLES):
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
            msgs.append({"role": "user", "content": f"Question: {q['question']}"})
            return msgs
        raise ValueError(src)

    # -------------------------------------------------------------- fallback
    def _fallback(
        self, q: Dict[str, Any], parsed: Dict[str, Any], cg_obj, prefix: List[str]
    ) -> Dict[str, Any]:
        prefix_outputs = ""
        if prefix:
            try:
                r = self.adapter.execute(cg_obj, prefix, target_type=None, question=q["question"])
                prefix_outputs = f"已执行的前序查询结果：{r['answer']}\n"
            except Exception as e:
                prefix_outputs = f"前序查询执行失败：{e}\n"
        user = (
            f"问题：{q['question']}\n"
            f"模型写的步骤：\n" + "\n".join(parsed.get("steps") or []) + "\n"
            f"{prefix_outputs}"
            f"模型写的查询：{parsed.get('queries')}\n"
            "请给出最终答案。"
        )
        messages = [
            {"role": "system", "content": FALLBACK_SYSTEM},
            {"role": "user", "content": user},
        ]
        r = self.client.chat(messages, max_tokens=64, purpose="trustuqa_fallback",
                             meta={"qid": q["id"]})
        return {"answer": r["text"].strip(), "status": "fallback", "llm_calls": 1}

    # -------------------------------------------------------------- run one question
    def answer(
        self,
        q: Dict[str, Any],
        cg_objects: Dict[str, Any],
        return_trace: bool = False,
    ):
        src = q["source"]
        cg_key = f"table:{q['source_id']}" if src == "table" else src
        cg_obj = cg_objects[cg_key]
        messages = self.build_messages(q)
        calls = 0
        prompt_tokens = completion_tokens = 0
        latency = 0.0
        trace: List[Dict[str, Any]] = []
        attempts = 0
        last_error = ""
        final_status = "error"

        while attempts < self.max_attempts:
            attempts += 1
            if attempts > 1 and last_error:
                messages_with_feedback = messages + [
                    {"role": "user", "content": (
                        f"上一次生成的查询无法执行或格式不正确（原因：{last_error}）。"
                        "请严格按照示例格式重新输出 Target type 与 Query；如果确实无法回答，请只输出：无法回答。"
                    )}
                ]
            else:
                messages_with_feedback = messages
            r = self.client.chat(
                messages_with_feedback, max_tokens=300, purpose="trustuqa_query_gen",
                meta={"qid": q["id"], "attempt": attempts},
            )
            calls += 1
            prompt_tokens += r["prompt_tokens"]
            completion_tokens += r["completion_tokens"]
            latency += r["latency"]
            raw = r["text"]
            parsed = parse_trustuqa_response(raw)
            trace.append({"attempt": attempts, "raw": raw, "parsed": parsed})

            if not parsed["queries"]:
                if parsed["no_query_signal"]:
                    final_status = "refusal"
                    answer = ["无法回答"]
                    last_error = ""
                    break
                last_error = "没有找到 QueryN 行"
                continue

            # unsupported function check
            unsupported_idx = None
            for i, query in enumerate(parsed["queries"]):
                m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", query)
                if not m or m.group(1) not in cg_obj.mapping_function:
                    unsupported_idx = i
                    break
            if unsupported_idx is not None:
                fb = self._fallback(q, parsed, cg_obj, parsed["queries"][:unsupported_idx])
                calls += fb.get("llm_calls", 0)
                final_status = "fallback"
                answer = split_prediction(fb["answer"]) or ["无法回答"]
                break

            tt = q.get("target_type") if src == "table" else None
            if src == "table":
                # use the target type predicted by the model for table QA
                tt = parsed.get("target_type")
            try:
                res = self.adapter.execute(
                    cg_obj, parsed["queries"], target_type=tt, question=q["question"]
                )
                ans = res["answer"]
                if not ans:
                    # paper retries when the execution result is None/empty
                    last_error = "查询执行结果为空（请检查关系名、条件组合或 target type 是否写对）"
                    final_status = "empty"
                    answer = ["无法回答"]
                    if attempts < self.max_attempts:
                        continue
                elif src == "table" and all(str(x).startswith("[line_") for x in ans) and tt is None:
                    # table lookup returned raw row keys: target type or aggregation step is missing
                    last_error = "查询返回了行号而不是最终答案（缺少 Target type 或统计步骤）"
                    final_status = "error"
                    answer = ["无法回答"]
                    if attempts < self.max_attempts:
                        continue
                else:
                    final_status = "ok"
                    answer = ans
                    last_error = ""
                break
            except UnsupportedFunction as e:
                fb = self._fallback(q, parsed, cg_obj, [])
                calls += 1
                final_status = "fallback"
                answer = split_prediction(fb["answer"]) or ["无法回答"]
                last_error = ""
                break
            except ExecutionError as e:
                last_error = f"执行失败：{e}"
                final_status = "error"
                answer = ["无法回答"]
                continue

        if final_status == "error":
            answer = ["无法回答"]
        out = {
            "answer": answer,
            "status": final_status,
            "llm_calls": calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency": latency,
            "attempts": attempts,
            "queries": trace[-1]["parsed"]["queries"] if trace else [],
            "target_type": trace[-1]["parsed"].get("target_type") if trace else None,
        }
        if return_trace:
            out["trace"] = trace
        return out
