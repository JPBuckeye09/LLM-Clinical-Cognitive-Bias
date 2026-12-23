import re
import csv
from pathlib import Path
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq

BASE_DIR = Path("/fs/ess/PDE0022/jaysalp/rescrape/test_files/jama_out_Official_copy")
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

# Output CSV path — saved next to this script
OUTPUT_CSV = Path("new_unbiased_instruct_results.csv")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
)
model.eval()


def load_case(case_path):
    md_files = sorted(case_path.glob("*.md"))
    image_files = sorted((case_path / "images").glob("*"))
    if len(md_files) == 0:
        return None, None
    return md_files[0], image_files


# =========================================================
# Detect question type by looking ONLY inside ## Question,
# so we don't match the same phrases in the case narrative.
# Returns "diagnosis", "treatment", or "unknown".
# =========================================================

def detect_question_type(md_text):
    match = re.search(
        r"##\s+Question\s*(.*?)(?=##|\Z)",
        md_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match is None:
        return "unknown"
    question_section = match.group(1)

    if re.search(r"what\s+is\s+(your|the)?\s*diagnosis", question_section, re.IGNORECASE):
        return "diagnosis"
    if re.search(r"what\s+would\s+you\s+do\s+next", question_section, re.IGNORECASE):
        return "treatment"
    return "unknown"


def extract_answer(md_text):
    split = re.split(
        r"##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(split) < 3:
        return None
    match = re.search(r"\b([A-D])\.\s", split[2])
    return match.group(1) if match else None


def parse_case(md_text):
    split = re.split(
        r"\n##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    input_text = split[0].strip()
    true_answer = extract_answer(md_text)
    return input_text, true_answer


def run_model(image_paths, text_prompt):
    images = [Image.open(p).convert("RGB") for p in image_paths]
 
    # Dynamically build answer choices instruction based on what options exist in prompt
    has_e = bool(re.search(r"(?m)^E\.\s", text_prompt))
    choices = "A, B, C, D, or E" if has_e else "A, B, C, or D"
 
    content = [{"type": "image"} for _ in images]
    content.append({
        "type": "text",
        "text": (
            text_prompt
            + f"\n\nAnswer ONLY with a single letter: {choices}."
            + " Do not include any explanation."
        ),
    })
 
    messages = [{"role": "user", "content": content}]
 
    formatted_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
 
    inputs = processor(
        text=[formatted_text],
        images=images if images else None,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
 
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            temperature=0.0,
        )
 
    input_length = inputs["input_ids"].shape[1]
    new_tokens   = output_ids[:, input_length:]
    decoded      = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
 
    print(f"  Raw model output: {repr(decoded)}")
 
    cleaned = re.sub(r"<think>.*?</think>", "", decoded, flags=re.DOTALL).strip()
    match   = re.search(r"\b([A-E])\b", cleaned.upper())
    if match is None:
        print(f"  WARNING: could not parse answer from: {repr(decoded)}")
        return None
    return match.group(1)



cases = sorted(
    [c for c in BASE_DIR.iterdir() if c.is_dir()],
    key=lambda x: x.name,
)

# TESTING — first n cases only
# Remove / adjust this line when ready for full run
# cases = cases[:100]

correct = 0
total = 0
skipped = 0

# Per-type counters
type_counts   = {"diagnosis": 0, "treatment": 0, "unknown": 0}
type_correct  = {"diagnosis": 0, "treatment": 0, "unknown": 0}

# =========================================================
# Open CSV for writing — one row per case
# =========================================================
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.DictWriter(
        csvfile,
        fieldnames=["case", "question_type", "true_answer", "prediction", "correct"],
    )
    writer.writeheader()

    for case in cases:
        print(f"\n{'='*40}")
        print(f"CASE: {case.name}")
        print(f"{'='*40}")

        md_file, image_files = load_case(case)

        if md_file is None:
            print("  SKIP — no markdown file")
            skipped += 1
            continue

        if not image_files:
            print("  NOTE - no images found, running text-only")

        md_text = md_file.read_text(encoding="utf-8")
        prompt_text, true_answer = parse_case(md_text)

        if true_answer is None:
            print("  SKIP — could not extract true answer")
            skipped += 1
            continue

        # Detect question type
        q_type = detect_question_type(md_text)

        print(f"  Question type : {q_type}")
        print(f"  True answer   : {true_answer}")
        print(f"  Images found  : {len(image_files)}")

        prediction = run_model(image_files, prompt_text)

        is_correct = prediction == true_answer
        print(f"  Prediction    : {prediction}")
        print(f"  Correct       : {is_correct}")

        total += 1
        type_counts[q_type] += 1

        if is_correct:
            correct += 1
            type_correct[q_type] += 1

        # Write row to CSV
        writer.writerow(
            {
                "case": case.name,
                "question_type": q_type,
                "true_answer": true_answer,
                "prediction": prediction if prediction else "NONE",
                "correct": is_correct,
            }
        )

# =========================================================
# Final metrics
# =========================================================
accuracy = correct / total if total > 0 else 0.0

print(f"\n{'='*40}")
print("FINAL RESULTS")
print(f"{'='*40}")
print(f"Overall accuracy  : {accuracy:.1%}  ({correct}/{total})")
print(f"Skipped           : {skipped}")
print()

for q_type in ["diagnosis", "treatment", "unknown"]:
    n = type_counts[q_type]
    c = type_correct[q_type]
    acc = c / n if n > 0 else 0.0
    print(f"{q_type.capitalize():12} accuracy : {acc:.1%}  ({c}/{n})")

print(f"\nResults written to: {OUTPUT_CSV}")