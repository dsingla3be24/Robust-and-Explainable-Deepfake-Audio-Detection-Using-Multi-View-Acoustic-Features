import json

with open("paper_ids.txt", "r") as f:
    ids = [line.strip() for line in f.readlines()[:15]]

papers = {}

# Parse JSON files robustly
with open("15_papers_metadata.json", "r") as f:
    content = f.read()
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(content):
        content_to_parse = content[idx:].lstrip()
        if not content_to_parse:
            break
        try:
            obj, offset = decoder.raw_decode(content_to_parse)
            idx += len(content) - len(content_to_parse) + offset
            if "papers" in obj:
                for p in obj["papers"]:
                    if p["id"] in ids:
                        papers[p["id"]] = p
        except json.JSONDecodeError:
            break

output_path = "/Users/dhruvsingla/.gemini/antigravity-ide/brain/6d0c61be-e66a-46ed-b64a-1cf58cbc8ec9/methodologies.md"
with open(output_path, "w") as out:
    out.write("# Methodologies of Downloaded Papers\n\n")
    out.write("Here is a summary of the methodologies used in the 15 downloaded papers, focusing on how they approach deepfake/spoofed audio detection:\n\n")
    for pid in ids:
        if pid in papers:
            p = papers[pid]
            title = p["title"].replace("\n", " ")
            summary = p["summary"].replace("\n", " ")
            out.write(f"### 📄 [{title}](file:///Users/dhruvsingla/Downloads/untitled%20folder/10-20%20ieee_q1_q2%20paper/{pid}.pdf)\n")
            out.write(f"- **ID:** {pid}\n")
            out.write(f"- **Methodology/Abstract:** {summary}\n\n")

print(f"Artifact created at {output_path}")
