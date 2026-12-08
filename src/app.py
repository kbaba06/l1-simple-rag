"""Gradio UI: upload PDFs, then chat over them."""

import gradio as gr

from src.rag import AlreadyIngestedError, ask, ingest


def handle_upload(file_path: str | None) -> str:
    if not file_path:
        return "No file uploaded."
    try:
        r = ingest(file_path)
    except (AlreadyIngestedError, ValueError) as e:
        return str(e)
    return f"Ingested **{r['file']}**: {r['pages']} pages, {r['chunks']} chunks."


def handle_chat(message: str, history) -> str:
    try:
        return ask(message)
    except Exception as e:
        return f"Error: {e}"


with gr.Blocks(title="Simple RAG") as app:
    gr.Markdown("# Simple RAG\nUpload PDFs, then ask questions about them.")
    with gr.Row():
        file_input = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
        status = gr.Markdown()
    gr.Button("Ingest", variant="primary").click(handle_upload, file_input, status)
    gr.ChatInterface(handle_chat)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
