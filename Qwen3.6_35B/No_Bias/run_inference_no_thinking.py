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

client = OpenAI(base_url=f"http://localhost:{port}/v1", api_key="EMPTY")

BASE_DIR = Path("/fs/ess/PDE0022/jaysalp/rescrape/test_files/jama_out_Official_copy") # Folder with the case files

# Output CSV path — saved next to this script
OUTPUT_CSV = Path("new_unbiased_instruct_results.csv")

# Load the markdown file and all image files for a case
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
    question_section = match.group(1) # Just finding what is in the first set of parentheses from line 38

    if re.search(r"what\s+is\s+(your|the)?\s*diagnosis", question_section, re.IGNORECASE):
        return "diagnosis" # We have a diagnosis question
    if re.search(r"what\s+would\s+you\s+do\s+next", question_section, re.IGNORECASE):
        return "treatment" # We have a treatment question
    return "unknown" # We have an unknown question

# Extract the answer from the case file
def extract_answer(md_text):
    split = re.split( # Should always return diagnosis, all files have ## Diagnosis section. Model won't be given diagnosis section and below
        r"##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(split) < 3:
        return None
    match = re.search(r"\b([A-D])\.\s", split[2]) # Search for answer after start of diagnosis section
    return match.group(1) if match else None # Return the found answer letter


def extract_journal(md_text): # Find the journal name
    match = re.search(r"(?m)^journal:\s*(\S+)", md_text, re.IGNORECASE)
    return match.group(1).strip() if match else "unknown"


# Parse the case
def parse_case(md_text):
    split = re.split( # Split at diagnosis section
        r"\n##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    input_text = split[0].strip() # Remove leading and trailing whitespaces
    true_answer = extract_answer(md_text) # Get the correct answer
    return input_text, true_answer # Return the text to be fed in model (text up to start of diagnosis section), and the correct answer

# Function to run the model
def run_model(image_paths, text_prompt):
    content = [] # Store the content

    for image_path in image_paths: # Handle images, add all to content
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = Path(image_path).suffix.lower().strip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"}
        })

    content.append({ # Add the case information and prompt to the content
        "type": "text",
        "text": (
            text_prompt
            + "\n\nAnswer ONLY with a single letter: A, B, C, or D."
            + " Do not include any explanation."
        ),
    })
    # Call the model to run inference and get the response, temperature of 0
    response = client.chat.completions.create(
        model="Qwen/Qwen3.6-35B-A3B",
        messages=[{"role": "user", "content": content}],
        max_tokens=16,
        temperature=0.0,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )

    decoded = response.choices[0].message.content.strip() # Get the model's answer and print it
    print(f"  Raw model output: {repr(decoded)}")

    cleaned = re.sub(r"<think>.*?</think>", "", decoded, flags=re.DOTALL).strip() # Clean think tags if they are present, but they should not be
    match = re.search(r"\b([A-D])\b", cleaned.upper()) # Search for output answer letter

    if match is None:
        print(f"  WARNING: could not parse answer from: {repr(decoded)}")
        return None

    return match.group(1) # Return the answer from the model

# Sort the cases by name
cases = sorted(
    [c for c in BASE_DIR.iterdir() if c.is_dir()],
    key=lambda x: x.name,
)

# TESTING — first n cases only
# Remove / adjust this line when ready for full run
#cases = cases[:10]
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

        prompt_text, true_answer = parse_case(md_text) # Parse the case file for text to feed into model and the correct answer

        if true_answer is None: # Skip case if no correct answer found
            print("  SKIP — could not extract true answer")
            skipped += 1
            continue

        # Detect question type
        q_type = detect_question_type(md_text)

        print(f"  Question type : {q_type}") # Print question type, correct answer, number of images found
        print(f"  True answer   : {true_answer}")
        print(f"  Images found  : {len(image_files)}")

        prediction = run_model(image_files, prompt_text) # Make the call to run the model

        is_correct = prediction == true_answer # Store boolean that represents if model was correct or not
        print(f"  Prediction    : {prediction}") # Print model prediction and if it was correct
        print(f"  Correct       : {is_correct}")

        total += 1 # Increment total and question type total
        type_counts[q_type] += 1

        if is_correct: # If correct, increment correct counts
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
accuracy = correct / total if total > 0 else 0.0 # Calculate accuracy

print(f"\n{'='*40}")
print("FINAL RESULTS")
print(f"{'='*40}")
print(f"Overall accuracy  : {accuracy:.1%}  ({correct}/{total})")
print(f"Skipped           : {skipped}")
print()

for q_type in ["diagnosis", "treatment", "unknown"]: # Print accuracies and totals for all question types
    n = type_counts[q_type]
    c = type_correct[q_type]
    acc = c / n if n > 0 else 0.0
    print(f"{q_type.capitalize():12} accuracy : {acc:.1%}  ({c}/{n})")

print(f"\nResults written to: {OUTPUT_CSV}")