import tiktoken

from rag.config import CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS

_encoding = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_encoding.encode(text))


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if _count_tokens(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if _count_tokens(para) <= chunk_size:
                current = para
            else:
                tokens = _encoding.encode(para)
                start = 0
                while start < len(tokens):
                    end = start + chunk_size
                    chunks.append(_encoding.decode(tokens[start:end]))
                    start += chunk_size - overlap
                current = ""
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(
    pages: list[dict],
    doc_id: str,
    source_pdf: str,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> list[dict]:
    results: list[dict] = []
    chunk_index = 0
    for page in pages:
        text = page["text"]
        page_num = page.get("metadata", {}).get("page", page.get("page", 0))
        for piece in _split_text(text, chunk_size, overlap):
            results.append({
                "text": piece,
                "metadata": {
                    "doc_id": doc_id,
                    "source_pdf": source_pdf,
                    "page": page_num,
                    "chunk_index": chunk_index,
                },
            })
            chunk_index += 1
    return results
