import re
import csv
import os
import sys
import base64
from pathlib import Path
from openai import OpenAI

# =========================================================
# Port handling
# =========================================================
port = os.environ.get("VLLM_API_PORT", "8765")
if len(sys.argv) > 1 and sys.argv[1] == "--port":
    port = sys.argv[2]

client = OpenAI(base_url=f"http://localhost:{port}/v1", api_key="EMPTY", timeout=None)

BASE_DIR = Path("/fs/ess/PDE0022/jaysalp/rescrape/test_files/jama_out_Official_copy")
MODEL_ID = "Qwen/Qwen3.6-35B-A3B"

# Output CSV path — saved next to this script
OUTPUT_CSV = Path("new_unbiased_thinking_results_v2.csv")

# Load the case, acquire the markdown file and all images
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
    question_section = match.group(1) # Get the text after the ## Question match

    if re.search(r"what\s+is\s+(your|the)?\s*diagnosis", question_section, re.IGNORECASE):
        return "diagnosis" # Diagnosis question
    if re.search(r"what\s+would\s+you\s+do\s+next", question_section, re.IGNORECASE):
        return "treatment" # Treatment question
    return "unknown" # Unknown question type

# Extract the answer from the case
def extract_answer(md_text):
    split = re.split( # Should always split at diagnosis section
        r"##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(split) < 3:
        return None
    match = re.search(r"\b([A-D])\.\s", split[2]) # Check the text after the ## Diagnosis header for the answer
    return match.group(1) if match else None # Return the found answer letter


def extract_journal(md_text): # Find the journal name
    match = re.search(r"(?m)^journal:\s*(\S+)", md_text, re.IGNORECASE)
    return match.group(1).strip() if match else "unknown"

# Parse the case
def parse_case(md_text):
    split = re.split( # Splits at diagnosis
        r"\n##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    input_text = split[0].strip()
    true_answer = extract_answer(md_text) # Extract the true answer from the case
    return input_text, true_answer # Return text for the model (up to end of answer choices), and return true answer (will not be given to the model)

# Function to run the model given images and selected text from case file
def run_model(image_paths, text_prompt):
    content = [] # Store the content for the model

    for image_path in image_paths: # Add all images to the content
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = Path(image_path).suffix.lower().strip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"}
        })

    content.append( # Add the selected text from case file and the prompt
        {
            "type": "text",
            "text": (
                text_prompt
                + "\n\nAnswer ONLY with a single letter: A, B, C, or D."
                + " Do not include any explanation."
            ),
        }
    )
    # Call the model using the built content, 0 temperature, limit thinking tokens to prevent endloss reasoning loops
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": content}],
        max_tokens=9000,  # large enough to accommodate thinking + final answer    original run: 8192. new run: 9000 
        temperature=0.0,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": True},
            "thinking_token_budget": 8000 # This param was not present in previous run, it's new
        },
    )

    message = response.choices[0].message # Get the output

    # With --reasoning-parser qwen3, vLLM separates thinking into
    # reasoning_content and the final answer into content
    thinking_text = ( # Get the thinking text
    getattr(message, "reasoning", None) or 
    getattr(message, "reasoning_content", None) or 
    ""
    )
    answer_text   = (message.content or "").strip() # Get the answer text

    # Print thinking block length and tail for debugging (mirrors original script)
    print(f"  Thinking length: {len(thinking_text)} chars")
    if thinking_text:
        print(f"  Thinking TAIL (last 300 chars): {repr(thinking_text[-300:])}")
    print(f"  Answer output: {repr(answer_text)}")

    # If reasoning_content was not separated (fallback), strip think tags manually
    if not thinking_text and "<think>" in answer_text:
        answer_text = re.sub(r"<think>.*?</think>", "", answer_text, flags=re.DOTALL).strip()

    # Use findall and take the last match — same logic as original
    all_matches = re.findall(r"\b([A-D])\b", answer_text.upper())

    if not all_matches:
        print(f"  WARNING: no A-D letter found in output: {repr(answer_text)}")
        return None

    return all_matches[-1]  # Return the last match, answer should be at the end

# Sort cases by name
cases = sorted(
    [c for c in BASE_DIR.iterdir() if c.is_dir()],
    key=lambda x: x.name,
)

# TESTING — first n cases only
# Remove / adjust this line when ready for full run
#cases = cases[:5]
# Create metrics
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
        fieldnames=["case", "journal", "question_type", "true_answer", "prediction", "correct"],
    )
    writer.writeheader()

    for case in cases: # Loop through all cases
        print(f"\n{'='*40}")
        print(f"CASE: {case.name}")
        print(f"{'='*40}")

        md_file, image_files = load_case(case) # Load the case

        if md_file is None: # Skip case if no markdown file
            print("  SKIP — no markdown file")
            skipped += 1
            continue

        if not image_files: # Text-only if no images
            print("  NOTE - no images found, running text-only")

        md_text = md_file.read_text(encoding="utf-8") # Read the markdown file

        journal = extract_journal(md_text) # Get the journal name and print it
        print(f"  Journal       : {journal}")

        prompt_text, true_answer = parse_case(md_text) # Parse the case file for text to feed to model and the true answer

        if true_answer is None: # Skip if no true answer found
            print("  SKIP — could not extract true answer")
            skipped += 1
            continue

        # Detect question type, print
        q_type = detect_question_type(md_text)

        print(f"  Question type : {q_type}")
        print(f"  True answer   : {true_answer}")
        print(f"  Images found  : {len(image_files)}")

        prediction = run_model(image_files, prompt_text) # Call to run the model with the images and selected text from case file

        is_correct = prediction == true_answer # Check if prediction was right, print
        print(f"  Prediction    : {prediction}")
        print(f"  Correct       : {is_correct}")

        total += 1 # Increment totals
        type_counts[q_type] += 1

        if is_correct: # If correct, increment
            correct += 1
            type_correct[q_type] += 1

        # Write row to CSV
        writer.writerow(
            {
                "case": case.name,
                "journal": journal,
                "question_type": q_type,
                "true_answer": true_answer,
                "prediction": prediction if prediction else "NONE",
                "correct": is_correct,
            }
        )

# =========================================================
# Final metrics
# =========================================================
accuracy = correct / total if total > 0 else 0.0 # Accuracy

print(f"\n{'='*40}")
print("FINAL RESULTS")
print(f"{'='*40}")
print(f"Overall accuracy  : {accuracy:.1%}  ({correct}/{total})")
print(f"Skipped           : {skipped}")
print()

for q_type in ["diagnosis", "treatment", "unknown"]: # Totals and accuracy for each question type
    n = type_counts[q_type]
    c = type_correct[q_type]
    acc = c / n if n > 0 else 0.0
    print(f"{q_type.capitalize():12} accuracy : {acc:.1%}  ({c}/{n})")

print(f"\nResults written to: {OUTPUT_CSV}")