# Knowledge Source Discovery

Audit date: 2026-07-28  
Repository: `C:\Users\Felicity\Agent_Projects\pneumatic-robot-agent`

## Outcome

A genuine `robot_thesis.pdf` was found inside the current repository at `data/papers/robot_thesis.pdf`. Its real parsed page 57 matches the historical `source=robot_thesis.pdf`, `page=57`, `chunk_id=robot_thesis_p57_c0` reference. A byte-identical duplicate exists in the sibling private project, but that project was inspected read-only and was not used as the recovery source.

The current-repository original was copied, never moved, to `data/raw/robot_thesis.pdf`. Source and destination SHA-256 hashes match. No document was downloaded or generated, no page number was invented, and no source file was modified or deleted.

## Search scope and exclusions

The audit confirmed the working directory and Git status before searching. It searched PDF, DOCX, Markdown, and TXT candidates in:

- the entire current repository, including hidden files;
- common local knowledge directories (`data`, `documents`, `docs`, `papers`, `knowledge`, `knowledge_base`, `assets`, `resources`, `indexes`, `artifacts`, and `tests/fixtures`);
- all Git branches and commit history;
- `C:\Users\Felicity\Downloads`;
- `C:\Users\Felicity\Documents`;
- `C:\Users\Felicity\Desktop`;
- `C:\Users\Felicity\OneDrive`;
- `C:\Users\Felicity\Agent_Projects`, including a read-only filename/hash check of `pneumatic-robot-agent-private`.

`.git`, `.venv`, `__pycache__`, `.pytest_cache`, and `node_modules` were excluded. No general system-directory or network search was performed.

Filename searches used `robot_thesis`, `pneumatic`, `robot`, `气动`, `平移`, `论文`, `thesis`, `ADRC`, `CHADRC`, and `实验平台`. Text/reference searches covered Python, JSON/JSONL, YAML, Markdown, TXT, CSV, TOML, and INI files.

## Exact PDF verification

| Property | Result |
|---|---|
| Current source path | `data/papers/robot_thesis.pdf` |
| File size | 4,764,493 bytes |
| Signature | `%PDF-1.7` |
| SHA-256 | `1f1e343c04a78225fa1d6a0c1e5daad55891c80d24eaed4500e38117da86912c` |
| Parsed pages | 95 |
| Actual page 57 | Extracted successfully |
| Legacy chunk | `robot_thesis_p57_c0` found exactly once |

Content verification across the actual PDF found 51 occurrences of `气动平移机器人`, 1 of `空气压缩机`, 6 of `位移传感器`, 13 of `比例阀`, 23 of `控制器`, 39 of `ADRC`, 22 of `CHADRC`, 17 of `复合分层自抗扰控制`, and 8 of `实验平台` in extracted text. The absence of the exact phrase `气动执行机构` does not reduce confidence because the paper directly discusses pneumatic cylinders/robot actuation and all other requested domain terms are present.

Actual parsed PDF page 57 contains section `4.3.1 实验平台` and states that the platform includes an air compressor, a 3SPS+3CPR pneumatic translational robot, displacement sensors, proportional valves, and a controller. The stored legacy chunk has the same source, page, ID, and page text. This verifies both filename and content at `exact_match` confidence.

## Internal references and indexes

- `data/rag_index/chunks.jsonl` contains 146 chunks: 143 reference `robot_thesis.pdf`, and exactly one is `robot_thesis_p57_c0` with `page=57`.
- `data/rag_index/index_metadata.json` records the same source across parsed pages 1 through 95.
- Existing RAG caches cite several real pages/chunks, but caches are generated answers and are not source documents.
- Eval questions and tests reference the source name and subject matter, but are not knowledge originals.
- `basic_qa_notes.template.md` and `control_formula_notes.template.md` are templates, not completed source notes, and were not copied.
- README files, audit reports, test logs, generated discovery inventories, and experiment CSVs were classified as generated or irrelevant to original-document recovery.

Because the original PDF was found, index artifacts were not copied to `data/recovered` and were not presented as a PDF. `data/recovered` was created but remains empty. `recovered_from_index=false`.

## Git history

All local and remote-tracking branches were checked. Git history contains tracked Markdown documentation and test references to `robot_thesis.pdf`, beginning in commit `f44181fe543a5813ad7b6ccdbd4ff29f04dfbb8b` (`Initial public release`), but no PDF or DOCX blob was ever tracked. The current `.gitignore` confirms that `data/papers/*.pdf` and generated RAG indexes are intentionally private/local.

Therefore:

- no deleted PDF path exists in Git history;
- no safe `git restore --source=<commit> --worktree -- <pdf-path>` command exists for this document;
- no Git restore was attempted.

For a tracked document, the safe binary-preserving pattern would be `git restore --source=<commit> --worktree -- <path>`, but it is not applicable here.

## External-directory results

- Downloads: two unrelated EmbodiedGateBench text result files; no filename match.
- Documents: no candidate documents.
- Desktop: no candidate documents.
- OneDrive: a OneDrive onboarding PDF and a résumé DOCX; both irrelevant by filename and context.
- Agent_Projects: exactly two keyword filename matches—the current PDF and the sibling project's byte-identical PDF.

The sibling file hash equals the current file hash. No sibling file was modified, moved, deleted, or copied.

## Classification summary

| Classification | Count | Meaning |
|---|---:|---|
| `exact_match` | 2 paths / 1 unique file hash | Current PDF and byte-identical sibling copy |
| `high_confidence` | 0 | No additional non-exact source needed this category |
| `possible_match` | 0 | No unresolved filename/content candidate |
| `index_only` | 2 | Existing chunks and metadata, retained as generated artifacts |
| `generated_or_irrelevant` | 3 recorded rows | Templates and prior discovery output; other obvious docs/logs summarized rather than enumerated |

The machine-readable inventory is `outputs/discovery/knowledge_candidates.csv`; verified references are in `outputs/discovery/knowledge_references.txt`.

## Copy action

```text
source:      data/papers/robot_thesis.pdf
destination: data/raw/robot_thesis.pdf
operation:   copy (no overwrite)
hash match:  true
```

`data/raw/` and `data/recovered/` are ignored to prevent accidental submission of private documents or recovered index artifacts.

## Corpus and test verification

The required corpus command was run with the project Python 3.10 environment:

```powershell
.\.venv\Scripts\python.exe scripts/build_corpus.py `
  --input data/raw `
  --output data/processed/chunks.jsonl
```

Actual result:

```text
status: success
documents: 1
pages: 95
chunks: 146
abnormal_files: 0
errors: []
exit code: 0
```

An independent line-by-line JSONL validation then confirmed:

- 146 valid JSON objects and at least one chunk;
- source is exactly `robot_thesis.pdf`;
- real page values cover 1 through 95;
- 146 unique, non-empty chunk IDs;
- every row contains non-empty `chunk_id`, `text`, `source`, and `document_id`, plus the required `page` field;
- the extended fields `section`, `char_start`, `char_end`, and `metadata` are also present;
- validation exit code was 0.

Test results:

```text
python -m pytest -q tests/test_paper_rag.py tests/test_python310_compatibility.py
13 passed in 1.32s

python -m pytest -q
114 passed in 4.50s
```

The corpus build is therefore a real successful run against the recovered original PDF, not a generated example or index-only reconstruction.

## Final status

- `exact_match`: 2 paths representing 1 unique PDF hash.
- `high_confidence`: 0 additional files.
- `possible_match`: 0.
- `robot_thesis.pdf` found: yes.
- restored from Git history: no; the PDF was never tracked.
- copied to `data/raw`: yes, from the current repository source.
- only an index found: no; the original PDF exists.
- copied to `data/recovered`: no; index recovery was unnecessary.
- `build_corpus` passed: yes.
- JSONL validation passed: yes.
- related and full pytest passed: yes.

The next reproducible command is:

```powershell
.\.venv\Scripts\python.exe scripts/build_index.py `
  --chunks data/processed/chunks.jsonl `
  --retriever tfidf
```
