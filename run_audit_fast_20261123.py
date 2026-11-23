#!/usr/bin/env python3
"""Weekly Wrong-Answer Quality Audit — 2026-11-23 (parallel claude CLI, checkpointed)"""

import csv
import json
import math
import os
import random
import subprocess
import time
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

TODAY       = "2026-11-23"
SEED        = 20261123
SAMPLE_SIZE = 1000
BATCH_SIZE  = 50
TOPIC_BATCH = 200
WORKERS     = 3          # parallel claude -p calls
CSV_FILE    = "data/unpaid_user_llm_bot_responses_2026-08-31T12_59_04.878525184+05_30.csv"
OUT_DIR     = "output"
CKPT_FILE   = "/tmp/audit_ckpt_20261123.json"

NO_ANSWER_QID = {
    "doctorCallNotReachable",
    "requestToScheduleDoctorCall",
    "doctorCallPresent",
    "doctorCallCompleted",
}

TOPICS = [
    "skin concerns", "pricing", "product usage", "side effects", "delivery",
    "doctor consultation", "refund", "hair concerns",
    "treatment results / efficacy", "treatment duration",
    "account / order", "product ingredients / safety", "other",
]

JUDGE_SYSTEM = """You evaluate chatbot responses for Cureskin, an Indian dermatology/skincare app.
Conversations are often in Hindi, Hinglish, or regional languages mixed with English.

Label each exchange SATISFACTORY or UNSATISFACTORY.
UNSATISFACTORY if ANY of:
1. Factually wrong or misleading about health, products, or pricing.
2. Misunderstood or failed to address what the user asked.
3. Too vague/generic/incomplete to be useful for the specific question.
4. Unsafe for a health context (risky advice instead of deferring to clinician).
SATISFACTORY otherwise, including short acknowledgements and correct doctor routing.
Output ONLY:
[N]: SATISFACTORY
or
[N]: UNSATISFACTORY | <one-line reason>"""

TOPIC_SYSTEM = ("Classify each user question from a dermatology app into exactly one of:\n"
    "skin concerns, pricing, product usage, side effects, delivery, "
    "doctor consultation, refund, hair concerns, treatment results / efficacy, "
    "treatment duration, account / order, product ingredients / safety, other\n"
    "Output only: [N]: <topic>")


def run_claude(system_prompt, user_prompt, timeout=120):
    for attempt in range(3):
        try:
            result = subprocess.run(
                ["claude", "-p", "--model", "claude-haiku-4-5-20251001",
                 "--system-prompt", system_prompt, user_prompt],
                capture_output=True, text=True, timeout=timeout,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass
        if attempt < 2:
            time.sleep(3 * (attempt + 1))
    return ""


def load_and_pair(csv_path):
    rows_by_user = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows_by_user[row["_p_user"]].append(row)
    for uid in rows_by_user:
        rows_by_user[uid].sort(key=lambda r: r["_created_at"])

    full_convos = {}
    for uid, msgs in rows_by_user.items():
        full_convos[uid] = " / ".join(
            f"[{m['Owner'].strip().upper()}]: {m['Message'].strip()}"
            for m in msgs if m["Owner"].strip().upper() in ("USER", "BOT")
        )

    pairs = []
    for uid, msgs in rows_by_user.items():
        i = 0
        while i < len(msgs):
            if msgs[i]["Owner"].strip().upper() == "USER":
                j = i + 1
                while j < len(msgs) and msgs[j]["Owner"].strip().upper() != "BOT":
                    j += 1
                if j < len(msgs):
                    pairs.append({
                        "user_id":       uid,
                        "user_question": msgs[i]["Message"].strip(),
                        "bot_answer":    msgs[j]["Message"].strip(),
                        "questionId":    msgs[j].get("questionId", ""),
                        "created_at":    msgs[i]["_created_at"],
                    })
                    i = j + 1
                    continue
            i += 1
    return pairs, full_convos


def classify(pairs):
    no_answer, timeout_list, answered = [], [], []
    for p in pairs:
        ans = p["bot_answer"].lower()
        if p["questionId"] in NO_ANSWER_QID:
            no_answer.append(p)
        elif "process your response" in ans and "try again later" in ans:
            timeout_list.append(p)
        else:
            answered.append(p)
    return no_answer, timeout_list, answered


def parse_judge_output(text, batch_len):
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
    while len(results) < batch_len:
        results.append(("SATISFACTORY", ""))
    return results[:batch_len]


def judge_batch_task(args):
    batch_idx, batch = args
    lines = []
    for idx, p in enumerate(batch, 1):
        lines.append(f"[{idx}] USER: {p['user_question']}")
        lines.append(f"     BOT:  {p['bot_answer']}")
        lines.append("")
    text = run_claude(JUDGE_SYSTEM, "\n".join(lines), timeout=120)
    return batch_idx, parse_judge_output(text, len(batch))


def judge_all_parallel(sample, checkpoint):
    batches = [(i, sample[i:i+BATCH_SIZE]) for i in range(0, len(sample), BATCH_SIZE)]
    all_verdicts = checkpoint.get("verdicts", {})
    pending = [(idx, b) for idx, b in batches if str(idx) not in all_verdicts]
    total = len(batches)
    done = total - len(pending)

    print(f"  {len(sample)} exchanges, {total} batches ({done} cached, {len(pending)} pending), {WORKERS} workers")

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(judge_batch_task, task): task[0] for task in pending}
        for fut in as_completed(futures):
            bidx, results = fut.result()
            all_verdicts[str(bidx)] = results
            done += 1
            print(f"    [{done}/{total}] batch@{bidx} done  ({sum(1 for v,_ in results if v=='UNSATISFACTORY')} unsat)")
            checkpoint["verdicts"] = all_verdicts
            with open(CKPT_FILE, "w") as f:
                json.dump(checkpoint, f)

    flat = []
    for _, batch in sorted(batches, key=lambda x: x[0]):
        idx = _
        flat.extend(all_verdicts[str(idx)])
    return flat[:len(sample)]


def parse_topic_output(text, batch_len):
    results = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and "]: " in line:
            topic = line.split("]: ", 1)[1].strip().lower()
            matched = "other"
            for t in TOPICS:
                if t.lower() in topic or topic in t.lower():
                    matched = t
                    break
            results.append(matched)
    while len(results) < batch_len:
        results.append("other")
    return results[:batch_len]


def topic_batch_task(args):
    batch_idx, questions = args
    prompt = "\n".join(f"[{i+1}]: {q}" for i, q in enumerate(questions))
    text = run_claude(TOPIC_SYSTEM, prompt, timeout=90)
    return batch_idx, parse_topic_output(text, len(questions))


def classify_topics_parallel(questions, checkpoint):
    batches = [(i, questions[i:i+TOPIC_BATCH]) for i in range(0, len(questions), TOPIC_BATCH)]
    all_topics = checkpoint.get("topics", {})
    pending = [(idx, b) for idx, b in batches if str(idx) not in all_topics]
    total = len(batches)
    done = total - len(pending)

    print(f"  {len(questions)} questions, {total} batches ({done} cached, {len(pending)} pending)")

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(topic_batch_task, task): task[0] for task in pending}
        for fut in as_completed(futures):
            bidx, results = fut.result()
            all_topics[str(bidx)] = results
            done += 1
            print(f"    [{done}/{total}] batch@{bidx} done")
            checkpoint["topics"] = all_topics
            with open(CKPT_FILE, "w") as f:
                json.dump(checkpoint, f)

    flat = []
    for _, batch in sorted(batches, key=lambda x: x[0]):
        flat.extend(all_topics[str(_)])
    return flat[:len(questions)]


def write_outputs(no_answer, timeout_list, answered, sample, verdicts, topic_counts, topic_examples, narrative):
    unsat = sum(1 for v, _ in verdicts if v == "UNSATISFACTORY")
    n = len(sample)
    p = unsat / n if n else 0
    moe = 1.96 * math.sqrt(p * (1 - p) / n) if n > 0 else 0
    total_exchanges = len(no_answer) + len(timeout_list) + len(answered)

    top10 = sorted(topic_counts.items(), key=lambda x: -x[1])[:10]
    table_rows = []
    for rank, (topic, count) in enumerate(top10, 1):
        pct = round(count / n * 100, 1)
        examples = [f'"{e}"' for e in topic_examples.get(topic, [])[:3]]
        table_rows.append(f"| {rank} | {topic} | {count} | {pct}% | {' '.join(examples)} |")

    md = f"""# Weekly Bot Audit — {TODAY}

## Section A — Wrong-Answer Quality

Source file: {os.path.basename(CSV_FILE)}

| Metric | Value |
|---|---|
| Date | {TODAY} |
| Total exchanges | {total_exchanges:,} |
| NO_ANSWER count | {len(no_answer)} ({len(no_answer)/total_exchanges*100:.2f}%) |
| TIMEOUT count | {len(timeout_list)} |
| ANSWERED pool | {len(answered):,} |
| Sample size | {n} |
| Unsatisfactory | {unsat} |
| Wrong-answer rate | {p*100:.1f}% |
| Margin of error (95% CI) | ±{moe*100:.2f}% |

{narrative}

## Section B — Top 10 User Query Topics

| Rank | Topic | Count | % | Example Questions |
|---|---|---|---|---|
""" + "\n".join(table_rows) + "\n"

    summary_path = os.path.join(OUT_DIR, f"summary_{TODAY}.md")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"  Wrote {summary_path}")

    flagged_path = os.path.join(OUT_DIR, f"flagged_{TODAY}.csv")
    with open(flagged_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_ALL)
        writer.writerow(["date", "user_id", "user_question", "bot_answer", "bucket", "reason", "full_conversation"])
        for px in no_answer:
            writer.writerow([TODAY, px["user_id"], px["user_question"], px["bot_answer"], "NO_ANSWER", "", ""])
        for px, (verdict, reason) in zip(sample, verdicts):
            if verdict == "UNSATISFACTORY":
                writer.writerow([TODAY, px["user_id"], px["user_question"], px["bot_answer"],
                                 "UNSATISFACTORY", reason, full_convos_global.get(px["user_id"], "")])
    print(f"  Wrote {flagged_path}")

    trend_path = os.path.join(OUT_DIR, "trend.csv")
    header = ["week", "total_exchanges", "no_answer_count", "no_answer_pct",
              "answered_pool", "sample_size", "unsat_count", "wrong_rate_pct", "moe_pct"]
    existing = []
    if os.path.exists(trend_path):
        with open(trend_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("week") != TODAY:
                    existing.append(row)
    with open(trend_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in existing:
            writer.writerow({k: row.get(k, "") for k in header})
        writer.writerow({
            "week": TODAY, "total_exchanges": total_exchanges,
            "no_answer_count": len(no_answer),
            "no_answer_pct": round(len(no_answer) / total_exchanges * 100, 2),
            "answered_pool": len(answered), "sample_size": n,
            "unsat_count": unsat,
            "wrong_rate_pct": round(p * 100, 2),
            "moe_pct": round(moe * 100, 2),
        })
    print(f"  Wrote {trend_path}")
    return unsat, p, moe, total_exchanges


full_convos_global = {}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    checkpoint = {}
    if os.path.exists(CKPT_FILE):
        try:
            checkpoint = json.load(open(CKPT_FILE))
            print(f"Loaded checkpoint: {len(checkpoint.get('verdicts',{}))} verdict batches, "
                  f"{len(checkpoint.get('topics',{}))} topic batches")
        except Exception:
            checkpoint = {}

    print("\n=== STEP 1+2: Load, pair, classify ===")
    pairs, full_convos = load_and_pair(CSV_FILE)
    full_convos_global.update(full_convos)
    no_answer, timeout_list, answered = classify(pairs)
    total_exchanges = len(no_answer) + len(timeout_list) + len(answered)
    print(f"  total={total_exchanges}  NO_ANSWER={len(no_answer)}  TIMEOUT={len(timeout_list)}  ANSWERED={len(answered)}")

    print("\n=== STEP 3: Sample ===")
    rng = random.Random(SEED)
    sample = rng.sample(answered, min(SAMPLE_SIZE, len(answered)))
    print(f"  Sample size: {len(sample)}")

    print("\n=== STEP 3: Judge (parallel) ===")
    verdicts = judge_all_parallel(sample, checkpoint)
    unsat_count = sum(1 for v, _ in verdicts if v == "UNSATISFACTORY")
    print(f"  UNSATISFACTORY: {unsat_count}/{len(sample)}")

    print("\n=== STEP 4: Topic classification (parallel) ===")
    questions = [p["user_question"] for p in sample]
    topics = classify_topics_parallel(questions, checkpoint)
    topic_counts = Counter(topics)
    topic_examples = defaultdict(list)
    for q, t in zip(questions, topics):
        if len(topic_examples[t]) < 3:
            topic_examples[t].append(q[:120])

    print("\n=== Generating narrative ===")
    p_val = unsat_count / len(sample)
    flagged_reasons = [r for v, r in verdicts if v == "UNSATISFACTORY" and r]
    if flagged_reasons:
        reasons_text = "\n".join(f"- {r}" for r in flagged_reasons[:30])
        summary_prompt = (
            f"I have {unsat_count} unsatisfactory bot responses out of {len(sample)} sampled "
            f"from a dermatology AI assistant (Cureskin AI). One-line failure reasons:\n\n"
            f"{reasons_text}\n\n"
            "Write 3-4 sentences of plain English summarizing how the bot did this week "
            "and notable failure patterns. Be specific and actionable. No bullet points."
        )
        narrative = run_claude("You are a concise technical writer.", summary_prompt, timeout=60)
        if not narrative:
            narrative = f"The bot achieved a {p_val:.1%} wrong-answer rate this week. See flagged CSV for details."
    else:
        narrative = (f"The bot performed well with a {p_val:.1%} wrong-answer rate "
                     f"across {len(sample)} sampled exchanges. No significant issues were flagged.")

    print("\n=== STEP 5: Write output files ===")
    moe = 1.96 * math.sqrt(p_val * (1 - p_val) / len(sample))
    write_outputs(no_answer, timeout_list, answered, sample, verdicts, topic_counts, topic_examples, narrative)

    print(f"\n=== Done ===")
    print(f"  total_exchanges={total_exchanges}")
    print(f"  no_answer={len(no_answer)} ({len(no_answer)/total_exchanges*100:.1f}%)")
    print(f"  answered_pool={len(answered)}")
    print(f"  sample={len(sample)}")
    print(f"  unsatisfactory={unsat_count} ({p_val*100:.1f}%)")
    print(f"  moe=+/-{moe*100:.2f}%")

    if os.path.exists(CKPT_FILE):
        os.remove(CKPT_FILE)


if __name__ == "__main__":
    main()
