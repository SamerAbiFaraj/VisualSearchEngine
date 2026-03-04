# Visual Search Similarity Engine

This repository contains a simple Python-based visual search engine that uses local AI models to index and search a folder of images.  It relies on the **Ollama** CLI for generating text descriptions and embeddings, and **ChromaDB** for an on‑disk vector index.  

The main script is `VisualSearchEngine.py` which offers a small command‑line menu to:

1.  Index all images in a directory (resizes, describes and embeds them).
2.  Perform a free‑text similarity search over the indexed pictures.
3.  Apply metadata filters (scene/condition) when searching.

## Features

* **Local inference** using the `llava` model for image captioning and `nomic-embed-text` for text embeddings via Ollama.
* **Persistent vector store** backed by SQLite (through ChromaDB).
* Automatic image resizing and base64 encoding prior to sending to the model.
* Metadata extraction (objects, colors, scene type, tags, etc.) for richer filtering.

---

## Requirements & Installation

> This project assumes you have Python 3.10+ installed on Windows (tested on Windows 11).

1.  **Clone** the workspace or copy the files to a local folder.

2.  **Create a virtual environment** (recommended):

    ```powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1   # PowerShell
    ```

3.  **Install Python dependencies**:

    ```powershell
    pip install --upgrade pip
    pip install ollama chromadb pillow
    ```

4.  **Install and configure Ollama**:

    * Download and install the [Ollama CLI](https://ollama.com/) for Windows.
    * Make sure `ollama` is available in your `PATH` and you have pulled the required models:
      ```powershell
      ollama pull llava
      ollama pull nomic-embed-text
      ```
    * No API key is required since Ollama runs locally by default.  If you are using a
      remote Ollama server, export the `OLLAMA_URL`/`OLLAMA_API_KEY` environment variables.

5.  **(Optional) Install ChromaDB** with optional storage dependencies if needed.  The pip
    install above will pull the default SQLite-backed client.

6.  **Prepare an image folder**.  Supported extensions are `.jpg`, `.jpeg`, `.png`,
    `.webp`, `.bmp`.  Place your pictures somewhere accessible.

---

## Usage

Run the main program from the workspace root:

```powershell
python .\VisualSearchEngine.py
```

You will be presented with a menu:

1.  **Index a folder** – provide the path to the directory containing images.  The script
    will walk subfolders, skip already indexed files (unless you force reindex), and
    build the database under `./visual_index_db`.

2.  **Search images** – enter a text query, such as `sunset beach` or `cat playing`.
    The engine will return the top matches with similarity scores, brief descriptions,
    tags and the file paths.

3.  **Filtered search** – after entering a query you can optionally restrict results by
    `scene` (e.g. `indoor`, `outdoor`, `document`) or `condition` (e.g. `damaged`, `good`).
    Filters are ANDed together.

Results are printed to the console; feel free to adapt the code to display thumbnails
or integrate into a web interface.

---

## How it Works (Behind the Scenes)

* **Image preprocessing**: `image_to_base64` resizes large images to a maximum dimension
  (default 512px), converts to JPEG and encodes as base64 for efficient transport.

* **Description generation**: `generate_image_description` sends the encoded image to the
  `llava` model via Ollama chat API.  The LLM returns a JSON object with various fields
  (brief description, objects, scene, tags, etc.).

* **Embedding**: `build_searchable_text` flattens the description into a single string,
  then `embed_text` requests a vector embedding from `nomic-embed-text`.

* **Indexing**: Each image is stored in a ChromaDB collection with its embedding,
  document text and metadata (path, tags, etc.).  A deterministic MD5 hash of the path
  is used as the document ID to avoid duplicates.

* **Querying**: A user query is embedded the same way and a nearest‑neighbor search
  is performed against the collection.  Filtering is implemented via ChromaDB's
  `where` clause.

---

## Extending / Modifying

* Change models or adjust Ollama options (e.g. temperature).
* Add more metadata fields by editing the prompt in
  `generate_image_description` and updating `build_searchable_text`.
* Replace ChromaDB with another vector store by implementing the same
  `index_image_folder`/`search_images` APIs.
* Hook the script into a web service, GUI, or REST API for broader access.

---

## Troubleshooting

* **Ollama errors**: make sure the models are installed and the service is running.
* **No results returned**: try reindexing with the `force_reindex` flag (option 1).
* **Performance**: the first index may take time depending on the number of images and
  your CPU/GPU speeds.

Logs are printed to the console; inspect exceptions raised during indexing for clues.

---

## License & Attribution

This code is provided as-is for educational purposes.  You can modify and redistribute
it under [your chosen license].  Model outputs are subject to the respective providers'
usage policies.


---

Feel free to file issues or contribute improvements! **Happy visual searching!**
