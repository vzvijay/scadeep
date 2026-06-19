import pymupdf4llm
# Extract page-by-page for better chunking
md_pages = pymupdf4llm.to_markdown("/Users/vijayvyawhare/ScaDeep/DeepBugTriage.pdf", page_chunks=True)

# Save each page as separate MD file
import pathlib
for i, page in enumerate(md_pages):
    md_text = page["text"]
    pathlib.Path(f"output_page_{i+1}.md").write_bytes(md_text.encode())