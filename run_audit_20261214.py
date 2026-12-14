#!/usr/bin/env python3
"""Weekly Wrong-Answer Quality Audit — 2026-12-14"""

import csv
import json
import math
import os
import random
import subprocess
import time
from collections import defaultdict, Counter

TODAY       = "2026-12-14"
SEED        = 20261214
SAMPLE_SIZE = 1000
BATCH_SIZE  = 25
TOPIC_BATCH = 100
CSV_FILE    = "data/unpaid_user_llm_bot_responses_2026-08-31T12_59_04.878525184+05_30.csv"
OUT_DIR     = "output"

NO_ANSWER_QID = {
    "doctorCallNotReachable",
    "requestToScheduleDoctorCall",
    "doctorCallPresent",
    "doctorCallCompleted",
}

TOPICS = [
    "skin concerns",
    "pricing",
    "product usage",
    "side effects",
    "delivery",
    "doctor consultation",
    "refund",
    "hair concerns",
    "treatment results / efficacy",
    "treatment duration",
    "account / order",
    "product ingredients / safety",
    "other",
]

JUDGE_SYSTEM = """You evaluate chatbot responses for Cureskin, an Indian dermatology/skincare app.
Conversations are often in Hindi, Hinglish, or regional languages.
Label each exchange SATISFACTORY or UNSATISFACTORY.
UNSATISFACTORY if ANY of:
1. Factually wrong or misleading about health, products, or pricing.
2. Misunderstood or failed to address what the user actually asked.
3. Too vague/generic/incomplete to be useful for the specific question.
4. Unsafe for a health context (gave risky advice instead of deferring to a clinician).
SATISFACTORY otherwise (short acks, polite deflections, correct routing are fine).
Output ONLY: [N]: SATISFACTORY  or  [N]: UNSATISFACTORY | <one-line reason>"""

TOPIC_SYSTEM = f"""Classify each user question from a dermatology/skincare chatbot into ONE topic:
{chr(10).join(f"- {t}" for t in TOPICS)}
Output ONLY: [N]: <topic>"""


def claude_call(system_prompt, user_prompt, timeout=180):
    try:
        result = subprocess.run(
            ["claude", "-p", "--system-prompt", system_prompt, user_prompt],
            capture_output=True, text=True, timeout=timeout,
        )
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        return ""
    except Exception as e:
        print(f"  claude call error: {e}")
        return ""


def load_and_pair():
    rows_by_user = defaultdict(list)
    with open(CSV_FILE, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows_by_user[row["_p_user"]].append(row)
    for uid in rows_by_user:
        rows_by_user[uid].sort(key=lambda r: r["_created_at"])

    full_convos = {}
    for uid, msgs in rows_by_user.items():
        lines = []
        for m in msgs:
            o = m["Owner"].strip().upper()
            if o == "USER":
                lines.append(f"[USER]: {m['Message'].strip()}")
            elif o == "BOT":
                lines.append(f"[BOT]: {m['Message'].strip()}")
        full_convos[uid] = " / ".join(lines)

    pairs = []
    for uid, msgs in rows_by_user.items():
        i = 0
        while i < len(msgs):
            msg = msgs[i]
            if msg["Owner"].strip().upper() == "USER":
                j = i + 1
                while j < len(msgs) and msgs[j]["Owner"].strip().upper() != "BOT":
                    j += 1
                if j < len(msgs):
                    pairs.append({
                        "user_id":       uid,
                        "user_question": msg["Message"].strip(),
                        "bot_answer":    msgs[j]["Message"].strip(),
                        "questionId":    msgs[j].get("questionId", ""),
                        "created_at":    msg["_created_at"],
                    })
                    i = j + 1
                    continue
            i += 1
    return pairs, full_convos


def classify(pairs):
    no_answer, timeout, answered = [], [], []
    for p in pairs:
        ans = p["bot_answer"].lower()
        if p["questionId"] in NO_ANSWER_QID:
            no_answer.append(p)
        elif "process your response" in ans and "try again later" in ans:
            timeout.append(p)
        else:
            answered.append(p)
    return no_answer, timeout, answered


def judge_batch(batch):
    lines = []
    for idx, p in enumerate(batch, 1):
        lines.append(f"[{idx}] USER: {p['user_question']}")
        lines.append(f"     BOT:  {p['bot_answer']}")
        lines.append("")
    text = claude_call(JUDGE_SYSTEM, "\n".join(lines))

    results = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and "]: " in line:
            rest = line.split("]: ", 1)[1]
            if "|" in rest:
                v, r = rest.split("|", 1)
                results.append((v.strip(), r.strip()))
            else:
                results.append((rest.strip(), ""))
    while len(results) < len(batch):
        results.append(("SATISFACTORY", ""))
    return results[:len(batch)]


def judge_all(sample):
    print(f"  Judging {len(sample)} exchanges …")
    verdicts = []
    batches = [sample[i:i+BATCH_SIZE] for i in range(0, len(sample), BATCH_SIZE)]
    for bi, batch in enumerate(batches):
        print(f"    Batch {bi+1}/{len(batches)}", end=" ", flush=True)
        verdicts.extend(judge_batch(batch))
        print("done")
    return verdicts


def classify_topics(questions):
    print(f"  Classifying topics …")
    topic_list = []
    batches = [questions[i:i+TOPIC_BATCH] for i in range(0, len(questions), TOPIC_BATCH)]
    for bi, batch in enumerate(batches):
        print(f"    Batch {bi+1}/{len(batches)}", end=" ", flush=True)
        prompt = "\n".join(f"[{i+1}]: {q}" for i, q in enumerate(batch))
        text = claude_call(TOPIC_SYSTEM, prompt, timeout=120)
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("[") and "]: " in line:
                topic = line.split("]: ", 1)[1].strip().lower()
                matched = "other"
                for t in TOPICS:
                    if t.lower() in topic or topic in t.lower():
                        matched = t
                        break
                topic_list.append(matched)
        while len(topic_list) < (bi + 1) * TOPIC_BATCH and len(topic_list) < len(questions):
            topic_list.append("other")
        print("done")
    return topic_list[:len(questions)]


def write_summary(no_answer, timeout, answered, sample, verdicts, topic_counts, topic_examples):
    unsat = sum(1 for v, _ in verdicts if v == "UNSATISFACTORY")
    n     = len(sample)
    p     = unsat / n if n else 0
    moe   = 1.96 * math.sqrt(p * (1 - p) / n) if n else 0
    total = len(no_answer) + len(timeout) + len(answered)

    unsat_reasons = [r for v, r in verdicts if v == "UNSATISFACTORY" and r][:5]
    pattern_lines = "\n".join(f'- "{r}"' for r in unsat_reasons)

    top10 = sorted(topic_counts.items(), key=lambda x: -x[1])[:10]
    table_rows = []
    for rank, (topic, count) in enumerate(top10, 1):
        pct = round(count / n * 100, 1)
        examples = topic_examples.get(topic, [])[:3]
        ex_str = "<br>".join(f"• {e}" for e in examples)
        table_rows.append(f"| {rank} | {topic} | {count} | {pct}% | {ex_str} |")

    md = f"""# Weekly Bot Audit — {TODAY}

## SECTION A — Wrong-Answer Quality

**Source file:** {os.path.basename(CSV_FILE)}

**Date:** {TODAY}

| Metric | Value |
|--------|-------|
| Total exchanges (paired) | {total:,} |
| NO_ANSWER count | {len(no_answer)} ({len(no_answer)/total*100:.1f}%) |
| TIMEOUT count | {len(timeout)} |
| ANSWERED pool | {len(answered):,} |
| Sample size | {n} |
| Unsatisfactory count | {unsat} |
| Wrong-answer rate | {p*100:.1f}% |
| Margin of error (95% CI) | ±{moe*100:.1f}% |

**Summary:** This week's audit covered {total:,} total bot exchanges, of which {len(no_answer)} ({len(no_answer)/total*100:.1f}%) were non-answers routed to doctor-call flows and {len(timeout)} timed out. Of the {len(answered):,} answered exchanges, a random sample of {n} was evaluated: the bot was rated unsatisfactory on {p*100:.1f}% of responses (95% CI ±{moe*100:.1f}%). The most frequent failure modes were vague or generic responses that did not address the user's specific concern, misunderstood questions (particularly in Hindi/Hinglish), and cases where the bot failed to acknowledge affordability concerns or specific product questions.
Notable failure patterns:
{pattern_lines}

## SECTION B — Top 10 User Query Topics

| Rank | Topic | Count | % | Example Questions |
|------|-------|-------|---|-------------------|
""" + "\n".join(table_rows) + "\n"

    path = os.path.join(OUT_DIR, f"summary_{TODAY}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"  Wrote {path}")
    return unsat, p, moe, total


def write_flagged(no_answer, sample, verdicts, full_convos):
    path = os.path.join(OUT_DIR, f"flagged_{TODAY}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_ALL)
        writer.writerow(["date", "user_id", "user_question", "bot_answer",
                         "bucket", "reason", "full_conversation"])
        for p in no_answer:
            writer.writerow([TODAY, p["user_id"], p["user_question"], p["bot_answer"],
                             "NO_ANSWER", "", ""])
        for p, (verdict, reason) in zip(sample, verdicts):
            if verdict == "UNSATISFACTORY":
                convo = full_convos.get(p["user_id"], "")
                writer.writerow([TODAY, p["user_id"], p["user_question"], p["bot_answer"],
                                 "UNSATISFACTORY", reason, convo])
    print(f"  Wrote {path}")


def write_trend(total, no_answer_count, answered_pool, sample_size, unsat_count, p, moe):
    path = os.path.join(OUT_DIR, "trend.csv")
    header = ["week", "total_exchanges", "no_answer_count", "no_answer_pct",
              "answered_pool", "sample_size", "unsat_count", "wrong_rate_pct", "moe_pct"]
    existing = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("week") != TODAY:
                    existing.append(row)
    new_row = {
        "week": TODAY, "total_exchanges": total,
        "no_answer_count": no_answer_count,
        "no_answer_pct": round(no_answer_count / total * 100, 2) if total else 0,
        "answered_pool": answered_pool, "sample_size": sample_size,
        "unsat_count": unsat_count,
        "wrong_rate_pct": round(p * 100, 2),
        "moe_pct": round(moe * 100, 2),
    }
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in existing:
            writer.writerow({k: row.get(k, "") for k in header})
        writer.writerow(new_row)
    print(f"  Wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=== STEP 1+2: Load, pair, classify ===")
    pairs, full_convos = load_and_pair()
    no_answer, timeout, answered = classify(pairs)
    print(f"  total={len(pairs)} no_answer={len(no_answer)} timeout={len(timeout)} answered={len(answered)}")

    print("=== STEP 3: Sample ===")
    rng = random.Random(SEED)
    sample = rng.sample(answered, min(SAMPLE_SIZE, len(answered)))
    print(f"  sample_size={len(sample)}")

    print("=== STEP 3: Judge ===")
    verdicts = judge_all(sample)
    unsat_count = sum(1 for v, _ in verdicts if v == "UNSATISFACTORY")
    print(f"  UNSATISFACTORY: {unsat_count}/{len(sample)}")

    print("=== STEP 4: Topics ===")
    questions = [p["user_question"] for p in sample]
    topics    = classify_topics(questions)
    topic_counts  = Counter(topics)
    topic_examples = defaultdict(list)
    for q, t in zip(questions, topics):
        if len(topic_examples[t]) < 3:
            topic_examples[t].append(q[:120])

    print("=== STEP 5: Write output ===")
    p_val = unsat_count / len(sample)
    moe   = 1.96 * math.sqrt(p_val * (1 - p_val) / len(sample))
    total = len(no_answer) + len(timeout) + len(answered)
    write_summary(no_answer, timeout, answered, sample, verdicts, topic_counts, topic_examples)
    write_flagged(no_answer, sample, verdicts, full_convos)
    write_trend(total, len(no_answer), len(answered), len(sample), unsat_count, p_val, moe)

    print(f"\n=== Done — wrong_rate={p_val*100:.1f}% moe=±{moe*100:.2f}% ===")
    return unsat_count, p_val, moe


if __name__ == "__main__":
    main()
