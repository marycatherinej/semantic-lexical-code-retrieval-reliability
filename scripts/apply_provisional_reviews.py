
from pathlib import Path
import pandas as pd

ROOT = Path("data/review")
source = ROOT / "unjudged_review.csv"
output = ROOT / "unjudged_review_ai_assisted.csv"

# Format: query_id | document_id | grade | justification
# A dash represents an unassessable entry.

assessments = """
q00|java/0140|3|Directly performs AES-configured encryption and calculates an HMAC.
q00|java/0224|1|Performs AES decryption rather than encryption.
q00|java/0275|3|Encrypts string data using AES/CBC/PKCS5Padding.
q00|java/0384|3|Directly encrypts plaintext using AES/CBC/PKCS5Padding.
q02|java/0496|0|Calculates a normal-distribution density, not a binomial distribution.
q02|java/0510|0|Creates time generators but does not implement a binomial distribution.
q03|java/0486|0|Writes file contents instead of reading text.
q03|java/0551|1|Uses BufferedReader to read console input, not a file.
q04|java/0032|0|Exports data to Excel; does not concatenate files.
q04|java/0340|1|Processes lines but does not concatenate files or remove headers.
q04|java/0610|1|Delegates reading URL lines without concatenating files.
q05|java/0045|0|Performs matrix multiplication, not confusion-matrix construction.
q05|java/0046|0|Performs parallel matrix multiplication, not confusion-matrix construction.
q05|java/0715|0|Creates a scatter plot rather than a confusion matrix.
q06|java/0030|-|No source code is present; source verification required.
q06|java/0092|1|Configures an existing SQL connection but does not establish it.
q06|java/0135|3|Obtains a database connection from a DataSource.
q06|java/0563|3|Obtains and caches a SQL connection from a DataSource.
q07|java/0020|1|Formats a Date as text; input is not a date string and format is unknown.
q07|java/0229|1|Formats a Date using an unspecified long-date formatter.
q07|java/0230|1|Formats a Date using an unspecified short-date formatter.
q07|java/0385|1|Formats a Date using an unspecified date pattern.
q07|java/0422|0|Calculates frequency; unrelated to date-string formatting.
q07|java/0518|1|Formats a Date with a supplied pattern but does not parse a date string.
q08|java/0422|0|Calculates frequency; does not convert UTC time to epoch.
q09|java/0422|0|Calculates frequency; does not convert decimal to hexadecimal.
q10|java/0422|0|Calculates frequency; unrelated to HTML-to-PDF conversion.
q10|java/0611|0|Converts JSON to an XML document, not HTML to PDF.
q10|java/0675|1|Removes HTML markup but does not generate a PDF.
q11|java/0153|0|Removes memoized list items; does not convert an integer to boolean.
q11|java/0276|0|Parses a string into an integer, not an integer into boolean.
q11|java/0611|0|Converts JSON into XML, not integer into boolean.
q12|java/0095|0|Converts values to boolean rather than integer to string.
q12|java/0153|0|Removes memoized items; unrelated to integer-to-string conversion.
q12|java/0380|0|Parses strings into integers, which is the opposite conversion.
q12|java/0611|0|Converts JSON into XML, not integer into string.
q13|java/0073|1|Writes structured arrays to CSV but does not parse JSON.
q13|java/0397|1|Writes CSV records but does not convert JSON input.
q13|java/0422|0|Calculates frequency; unrelated to JSON-to-CSV conversion.
q13|java/0503|1|Exports a table as CSV but does not perform JSON conversion.
q13|java/0611|1|Converts JSON into XML rather than CSV.
q14|java/0219|3|Parses a numeric string into an Integer.
q14|java/0265|0|Copies a string to the clipboard without numeric conversion.
q14|java/0276|3|Parses a numeric string into an integer with a default fallback.
q14|java/0359|3|Converts a string into an Integer.
q14|java/0422|0|Calculates frequency, unrelated to numeric string conversion.
q14|java/0611|0|Converts JSON to XML rather than a string to a number.
q15|java/0279|0|Copies an array object; does not generate an image.
q15|java/0323|0|URL-encodes a string rather than converting bytes to an image.
q15|java/0431|0|Handles an array of Long values, not image generation.
q15|java/0432|0|Handles an array of Double values, not image generation.
q17|java/0196|3|Copies a source file or directory to a destination path.
q17|java/0348|0|Reads files from a filesystem but does not copy them.
q17|java/0381|0|Sets a working directory rather than copying a file.
q17|java/0686|0|Displays or writes command history; does not copy a source file.
q18|java/0030|-|No source code is present; source verification required.
q19|java/0682|1|Handles HTTP response status and errors, but does not construct a custom error response.
""".strip()

reviews = {}

for line in assessments.splitlines():
    query_id, doc_id, grade, note = line.split("|", 3)
    key = (query_id.strip(), doc_id.strip())

    if key in reviews:
        raise ValueError(f"Duplicate assessment: {key}")

    reviews[key] = (
        None if grade == "-" else int(grade),
        note.strip()
    )

df = pd.read_csv(
    source,
    dtype={"query_id": str, "doc_id": str}
)

actual_keys = set(zip(df["query_id"], df["doc_id"]))
review_keys = set(reviews)

if actual_keys != review_keys:
    raise ValueError(
        f"Missing: {actual_keys - review_keys}\n"
        f"Unexpected: {review_keys - actual_keys}"
    )

df["review_grade"] = [
    reviews[(qid, did)][0]
    for qid, did in zip(df["query_id"], df["doc_id"])
]

df["review_notes"] = [
    reviews[(qid, did)][1]
    for qid, did in zip(df["query_id"], df["doc_id"])
]

df["annotation_source"] = "AI-assisted provisional"
df["review_status"] = df["review_grade"].apply(
    lambda grade: (
        "source_missing"
        if pd.isna(grade)
        else "requires_human_validation"
    )
)

df.to_csv(output, index=False, encoding="utf-8-sig")

print("Total rows:", len(df))
print("Provisional grades:", df["review_grade"].notna().sum())
print("Require source verification:", df["review_grade"].isna().sum())
print("Output:", output)
print("\nGrade distribution:")
print(df["review_grade"].value_counts(dropna=False).sort_index())
