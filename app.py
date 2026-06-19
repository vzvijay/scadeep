from pathlib import Path

import gradio as gr

from rag.config import DEFAULT_TOP_K
from rag.ingest import save_and_ingest_upload
from rag.retrieve import format_results_for_ui, search


def _normalize_uploads(files) -> list[Path]:
    if files is None:
        return []
    if not isinstance(files, list):
        files = [files]
    paths = []
    for file in files:
        path = Path(file.name if hasattr(file, "name") else file)
        paths.append(path)
    return paths


def handle_upload(files):
    upload_paths = _normalize_uploads(files)
    if not upload_paths:
        return "No files selected."

    results = []
    errors = []
    total_chunks = 0

    for upload_path in upload_paths:
        original_name = upload_path.name
        if not original_name.lower().endswith(".pdf"):
            errors.append(f"{original_name}: only PDF files are supported")
            continue
        try:
            result = save_and_ingest_upload(upload_path, original_name)
            if result.get("warning"):
                results.append(
                    f"⚠ {result['source_pdf']} — {result['warning']}"
                )
            else:
                total_chunks += result["chunk_count"]
                results.append(
                    f"✓ {result['source_pdf']} — {result['chunk_count']} chunks"
                )
        except Exception as e:
            errors.append(f"{original_name}: {e}")

    if not results and errors:
        return "Upload failed:\n" + "\n".join(errors)

    lines = []
    if len(results) > 1:
        lines.append(f"Indexed {len(results)} PDFs:")
    elif len(results) == 1:
        lines.append("Indexed 1 PDF:")
    lines.extend(results)

    if len(results) > 1 and total_chunks:
        lines.append(f"\nTotal: {total_chunks} chunks across {len(results)} files")

    if errors:
        lines.append("\nErrors:")
        lines.extend(errors)

    return "\n".join(lines)


def handle_search(query, top_k):
    if not query or not query.strip():
        return "Enter a search query."
    results = search(query.strip(), top_k=int(top_k))
    return format_results_for_ui(results)


with gr.Blocks(title="ScaDeep PDF RAG") as demo:
    gr.Markdown(
        "# ScaDeep PDF RAG\n"
        "Upload one or more PDFs to build your index, then search across all uploaded documents."
    )

    with gr.Row():
        upload = gr.File(
            label="Upload PDF(s)",
            file_types=[".pdf"],
            file_count="multiple",
        )
        upload_status = gr.Textbox(label="Index Status", lines=6, interactive=False)

    upload.change(fn=handle_upload, inputs=upload, outputs=upload_status)

    gr.Markdown("### Search your documents")

    with gr.Row():
        query = gr.Textbox(label="Search Query", placeholder="What is DBRNN-A?")
        top_k = gr.Slider(minimum=1, maximum=20, value=DEFAULT_TOP_K, step=1, label="Top-K")

    search_btn = gr.Button("Search", variant="primary")
    results = gr.Textbox(label="Results", lines=20, interactive=False)

    search_btn.click(fn=handle_search, inputs=[query, top_k], outputs=results)
    query.submit(fn=handle_search, inputs=[query, top_k], outputs=results)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
