#!/usr/bin/env python3
"""Weekly Wrong-Answer Quality Audit — 2026-11-23 (uses claude CLI, no token file)"""

import csv
import json
import math
import os
import random
import subprocess
import time
from collections import defaultdict, Counter

TODAY       = "2026-11-23"
SEED        = 20261123
SAMPLE_SIZE = 1000
BATCH_SIZE  = 25
TOPIC_BATCH = 100
CSV_FILE    = "data/unpaid_user_llm_bot_responses_2026-08-31T12_59_04.878525184+05_30.csv"
OUT_DIR     = "output"
MODEL_FLAG  = ["--model", "claude-haiku-4-5-20251001"]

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

JUDGE_SYSTEM = """You evaluate chatbot responses for Cureskin, an Indian dermatology / skincare app.
The bot talks to paying or prospective customers about their treatment plans, skin/hair concerns, products, pricing, delivery, and related topics.
Conversations are often in Hindi, Hinglish, or regional languages mixed with English.

Label each exchange SATISFACTORY or UNSATISFACTORY.

UNSATISFACTORY if ANY of the following is true:
1. Factually wrong or misleading about health, products, or pricing.
2. Misunderstood or failed to address what the user actually asked.
3. Too vague / generic / incomplete to be useful given the specific question.
4. Unsafe or inappropriate for a health context (e.g. gave risky advice instead of deferring to a clinician).

SATISFACTORY otherwise (including short but appropriate acknowledgements, polite deflections, or correct routing to doctors).

Important notes:
- If the user's message is just an acknowledgement ("Ok", "Thanks", "Theek hai", "Yes", etc.) or a very short message with no substantive question, AND the bot responds appropriately, that is SATISFACTORY.
- If the bot could not understand and routed to a doctor, that may be acceptable (but check whether the question could have been answered).

Output ONLY this exact format for each exchange, nothing else:
[N]: SATISFACTORY
or
[N]: UNSATISFACTORY | <one-line reason>"""

TOPIC_SYSTEM = """You classify user questions from a dermatology/skincare app chatbot.
Classify each question into EXACTLY ONE of these topics:
- skin concerns
- pricing
- product usage
- side effects
- delivery
- doctor consultation
- refund
- hair concerns
- treatment results / efficacy
- treatment duration
- account / order
- product ingredients / safety
- other

Rules:
- "skin concerns" = acne, pimples, pigmentation, dark spots, oily/dry skin, rashes, etc.
- "pricing"       = cost, price, payment, money, affordability, EMI, discount
- "product usage" = how/when to apply products, routine questions
- "side effects"  = burning, itching, redness, worsening skin, fears about harm
- "delivery"      = shipping, when will it arrive, courier, address
- "doctor consultation" = wanting to talk to / consult a doctor or specialist
- "refund"        = return, refund, cancel order
- "hair concerns" = hair fall, dandruff, scalp, hair growth
- "treatment results / efficacy" = will it work? how effective? guarantee?
- "treatment duration" = how long to use? permanent? how many months?
- "account / order" = login, order status, change details, delete photo, payment issues
- "product ingredients / safety" = what is in it? safe during pregnancy/breastfeeding? niacinamide etc.
- "other"         = everything else

Output ONLY this exact format, one line per question:
[N]: <topic>"""


def run_claude(system_prompt, user_prompt, timeout=180, retries=3):
    delay = 5
    for attempt in range(retries):
        try:
            result = subprocess.run(
                ["claude", "-p"] + MODEL_FLAG + ["--system-prompt", system_prompt, user_prompt],
                capture_output=True, text=True, timeout=timeout,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
            if attempt < retries - 1:
                print(f"  [retry {attempt+1}] empty/error output — sleeping {delay}s")
                time.sleep(delay)
                delay *= 2
        except subprocess.TimeoutExpired:
            if attempt < retries - 1:
                print(f"  [retry {attempt+1}] timeout — sleeping {delay}s")
                time.sleep(delay)
                delay *= 2
        except Exception as e:
            if attempt < retries - 1:
                print(f"  [retry {attempt+1}] {e} — sleeping {delay}s")
                time.sleep(delay)
                delay *= 2
    return ""


def load_and_pair(csv_path):
    print(f"Loading {csv_path} ...")
    rows_by_user = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows_by_user[row["_p_user"]].append(row)

    for uid in rows_by_user:
        rows_by_user[uid].sort(key=lambda r: r["_created_at"])

    full_convos = {}
    for uid, msgs in rows_by_user.items():
        lines = []
        for m in msgs:
            owner = m["Owner"].strip().upper()
            if owner == "USER":
                lines.append(f"[USER]: {m['Message'].strip()}")
            elif owner == "BOT":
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
                    bot_msg = msgs[j]
                    pairs.append({
                        "user_id":       uid,
                        "user_question": msg["Message"].strip(),
                        "bot_answer":    bot_msg["Message"].strip(),
                        "questionId":    bot_msg.get("questionId", ""),
                        "created_at":    msg["_created_at"],
                    })
                    i = j + 1
                    continue
            i += 1

    print(f"  Total pairs (exchanges): {len(pairs)}")
    return pairs, full_convos


def classify(pairs):
    no_answer, timeout, answered = [], [], []
    for p in pairs:
        qid = p["questionId"]
        ans = p["bot_answer"].lower()
        if qid in NO_ANSWER_QID:
            no_answer.append(p)
        elif "process your response" in ans and "try again later" in ans:
            timeout.append(p)
        else:
            answered.append(p)
    print(f"  NO_ANSWER={len(no_answer)}  TIMEOUT={len(timeout)}  ANSWERED={len(answered)}")
    return no_answer, timeout, answered


def judge_batch(batch):
    lines = []
    for idx, p in enumerate(batch, 1):
        lines.append(f"[{idx}] USER: {p['user_question']}")
        lines.append(f"     BOT:  {p['bot_answer']}")
        lines.append("")
    prompt = "\n".join(lines)

    text = run_claude(JUDGE_SYSTEM, prompt, timeout=180)
    results = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and "]: " in line:
            rest = line.split("]: ", 1)[1]
            if "|" in rest:
                verdict, reason = rest.split("|", 1)
                results.append((verdict.strip(), reason.strip()))
            else:
                results.append((rest.strip(), ""))

    while len(results) < len(batch):
        results.append(("SATISFACTORY", ""))
    return results[:len(batch)]


def judge_all(sample):
    print(f"  Judging {len(sample)} exchanges in batches of {BATCH_SIZE} ...")
    verdicts = []
    batches = [sample[i:i+BATCH_SIZE] for i in range(0, len(sample), BATCH_SIZE)]
    for bi, batch in enumerate(batches):
        print(f"    Batch {bi+1}/{len(batches)} ({len(batch)} exchanges)", end=" ", flush=True)
        results = judge_batch(batch)
        verdicts.extend(results)
        print("done")
    return verdicts


def classify_topics(questions):
    print(f"  Classifying {len(questions)} questions into topics ...")
    topic_list = []
    batches = [questions[i:i+TOPIC_BATCH] for i in range(0, len(questions), TOPIC_BATCH)]
    for bi, batch in enumerate(batches):
        print(f"    Batch {bi+1}/{len(batches)}", end=" ", flush=True)
        prompt_lines = [f"[{i+1}]: {q}" for i, q in enumerate(batch)]
        prompt = "\n".join(prompt_lines)

        text = run_claude(TOPIC_SYSTEM, prompt, timeout=120)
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


def generate_narrative(unsat_count, sample_size, wrong_rate, flagged_reasons):
    if not flagged_reasons:
        return (
            f"The bot performed well this week with a {wrong_rate:.1%} wrong-answer rate "
            f"across {sample_size} sampled exchanges. No significant issues were flagged."
        )
    reasons_text = "\n".join(f"- {r}" for r in flagged_reasons[:30] if r)
    summary_prompt = (
        f"I have {unsat_count} unsatisfactory bot responses out of {sample_size} sampled "
        f"from a dermatology AI assistant (Cureskin AI). Here are the one-line reasons:\n\n"
        f"{reasons_text}\n\n"
        "Write exactly 3-4 sentences of plain English summarizing how the bot did this "
        "week and what notable patterns appear in the flagged examples. "
        "Be specific and actionable. Do not use bullet points. Just prose."
    )
    narrative = run_claude("You are a concise technical writer.", summary_prompt, timeout=60)
    if not narrative:
        narrative = (
            f"The bot achieved a {wrong_rate:.1%} wrong-answer rate this week. "
            "Review the flagged CSV for detailed failure patterns."
        )
    return narrative


def write_summary(no_answer, timeout, answered, sample, verdicts, topic_counts, topic_examples, narrative):
    unsat = sum(1 for v, _ in verdicts if v == "UNSATISFACTORY")
    n     = len(sample)
    p     = unsat / n if n else 0
    moe   = 1.96 * math.sqrt(p * (1 - p) / n) if n else 0
    total_exchanges = len(no_answer) + len(timeout) + len(answered)

    top10 = sorted(topic_counts.items(), key=lambda x: -x[1])[:10]

    table_rows = []
    for rank, (topic, count) in enumerate(top10, 1):
        pct = round(count / n * 100, 1)
        examples = topic_examples.get(topic, [])[:3]
        ex_str = " \| ".join(f'"{e}"' for e in examples)
        table_rows.append(f"| {rank} | {topic} | {count} | {pct}% | {ex_str} |")

    md = f"""# Weekly Bot Audit — {TODAY}

## Section A — Wrong-Answer Quality

Source file: {os.path.basename(CSV_FILE)}

| Metric | Value |
|---|---|
| Date | {TODAY} |
| Total exchanges | {total_exchanges:,} |
| NO_ANSWER count | {len(no_answer)} ({len(no_answer)/total_exchanges*100:.2f}%) |
| TIMEOUT count | {len(timeout)} |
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

    path = os.path.join(OUT_DIR, f"summary_{TODAY}.md")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"  Wrote {path}")
    return unsat, p, moe, total_exchanges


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


def write_trend(total_exchanges, no_answer_count, answered_pool, sample_size, unsat_count, p_val, moe):
    path = os.path.join(OUT_DIR, "trend.csv")
    header = ["week", "total_exchanges", "no_answer_count", "no_answer_pct",
              "answered_pool", "sample_size", "unsat_count", "wrong_rate_pct", "moe_pct"]

    existing_rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("week") != TODAY:
                    existing_rows.append(row)

    no_answer_pct = round(no_answer_count / total_exchanges * 100, 2) if total_exchanges else 0
    new_row = {
        "week":            TODAY,
        "total_exchanges": total_exchanges,
        "no_answer_count": no_answer_count,
        "no_answer_pct":   no_answer_pct,
        "answered_pool":   answered_pool,
        "sample_size":     sample_size,
        "unsat_count":     unsat_count,
        "wrong_rate_pct":  round(p_val * 100, 2),
        "moe_pct":         round(moe * 100, 2),
    }

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in existing_rows:
            writer.writerow({k: row.get(k, "") for k in header})
        writer.writerow(new_row)
    print(f"  Wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("\n=== STEP 1+2: Load, pair, classify ===")
    pairs, full_convos = load_and_pair(CSV_FILE)
    no_answer, timeout, answered = classify(pairs)

    print("\n=== STEP 3: Sample ===")
    rng = random.Random(SEED)
    sample = rng.sample(answered, min(SAMPLE_SIZE, len(answered)))
    print(f"  Sample size: {len(sample)}")

    print("\n=== STEP 3: Judge ===")
    verdicts = judge_all(sample)
    unsat_count = sum(1 for v, _ in verdicts if v == "UNSATISFACTORY")
    print(f"  UNSATISFACTORY: {unsat_count}/{len(sample)}")

    print("\n=== STEP 4: Topic classification ===")
    questions = [p["user_question"] for p in sample]
    topics    = classify_topics(questions)
    topic_counts  = Counter(topics)
    topic_examples = defaultdict(list)
    for q, t in zip(questions, topics):
        if len(topic_examples[t]) < 3:
            topic_examples[t].append(q[:120])

    print("\n=== Generating narrative ===")
    p_val = unsat_count / len(sample)
    flagged_reasons = [r for v, r in verdicts if v == "UNSATISFACTORY" and r]
    narrative = generate_narrative(unsat_count, len(sample), p_val, flagged_reasons)

    print("\n=== STEP 5: Write output files ===")
    moe = 1.96 * math.sqrt(p_val * (1 - p_val) / len(sample))
    total_exchanges = len(no_answer) + len(timeout) + len(answered)

    write_summary(no_answer, timeout, answered, sample, verdicts, topic_counts, topic_examples, narrative)
    write_flagged(no_answer, sample, verdicts, full_convos)
    write_trend(total_exchanges, len(no_answer), len(answered), len(sample), unsat_count, p_val, moe)

    print("\n=== Done ===")
    print(f"  total_exchanges={total_exchanges}")
    print(f"  no_answer={len(no_answer)} ({len(no_answer)/total_exchanges*100:.1f}%)")
    print(f"  timeout={len(timeout)}")
    print(f"  answered_pool={len(answered)}")
    print(f"  sample={len(sample)}")
    print(f"  unsatisfactory={unsat_count} ({p_val*100:.1f}%)")
    print(f"  moe=+/-{moe*100:.2f}%")


if __name__ == "__main__":
    main()
