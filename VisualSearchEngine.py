import ollama
import chromadb 
import base64
import json
import hashlib
from pathlib import Path
from PIL import Image
import io

# --- SETUP ---

chroma_client = chromadb.PersistentClient(path="./visual_index_db")
IMAGE_EXTENSIONS = {".jpg",".jpeg",".png",".webp",".bmp"}

def image_to_base64(path:str, max_size:int = 512)-> str:
    """Resize and encode image. Smaller size for indexing --faster."""
    with Image.open(path) as img:
        if max(img.size)>max_size:
            ratio = max_size/max(img.size)
            img = img.resize(
                (int(img.width*ratio),int(img.height*ratio)),Image.LANCZOS
            )
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG",quality=75)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8") 
    
# --- INDEXING ---

def generate_image_description(image_b64:str)-> dict:
    """Ask LLaVa to describe the image in multiple ways for rich indexing"""
    response = ollama.chat(
        model="llava",
        messages=[{
            "role":"user",
            "content": """Describe this image for search indexing. Return ONLY JSON:
            {
                "brief": "one sentence description",
                "objects":["list of main objects/subjects visible"],
                "scene": "indoor/outdoor/document/diagram/other",
                "condition":"good/damaged/worn/new/unclear -- if applicable",
                "colors": ["dominant colors"],
                "text_visible": "any text visible in image, or null",
                "tags": ["8-12 searchable keyword tags"]
            }
            """,
            "images":[image_b64]
        }],
        options={"temperature": 0.1} 
    )       
    
    raw = response["message"]["content"].strip()
    if "```" in raw:
        raw = raw.split("```")[1].lstrip("json").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return{"brief": raw, "tags": []}


def build_searchable_text(description: dict)-> str:
    """Flatten the description dict into a single string for embedding"""
    parts = [
        description.get("brief",""),
        " ".join(description.get("objects",[])),  # BUG FIX: was "object", should be "objects"
        description.get("scene",""),
        description.get("condition",""),
        " ".join(description.get("colors",[])),
        description.get("text_visible","") or "",
        " ".join(description.get("tags",[]))
    ]
    return "|".join(p for p in parts if p)


def embed_text(text:str) -> list[float]:
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    return response["embedding"]


def index_image_folder(folder:str, collection_name:str="images", force_reindex: bool=False)->None:
    
    collection = chroma_client.get_or_create_collection(collection_name)
    
    paths = [p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]

    print(f"Found {len(paths)} images")  # BUG FIX: was f"Found (len{paths}) images"
    indexed = 0
    skipped = 0
    
    for i, path in enumerate(paths,1):
        doc_id= hashlib.md5(str(path).encode()).hexdigest()
        
        # skip if already indexed
        if not force_reindex:
            existing = collection.get(ids=[doc_id])
            if existing["ids"]:
                skipped +=1
                continue
        print(f"[{i}/{len(paths)}] Indexing: {path.name}")
        
        try:
            img_b64 = image_to_base64(str(path))
            description = generate_image_description(img_b64)
            searchable = build_searchable_text(description)
            embedding = embed_text(searchable)
            
            collection.upsert(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[searchable],
                metadatas=[{
                    "path":str(path),
                    "filename": path.name,
                    "brief":description.get("brief",""),
                    "scene": description.get("scene",""),
                    "condition": description.get("condition",""),
                    "tags": ", ".join(description.get("tags",[])),
                    "text_visible": description.get("text_visible","") or ""
                }]
            )
            indexed +=1
        except Exception as e:
            print(f" Error: {e}")
    
    print(f"\nDone. Indexed: {indexed}, Skipped (already done):{skipped}")


# --- SEARCHING ---

def search_images(query:str, collection_name:str = "images", n_results:int=5)-> list[dict]:
    
    collection = chroma_client.get_or_create_collection(collection_name)
    
    # Embed the query
    query_embedding = embed_text(query)
    
    results = collection.query(
        query_embeddings=[query_embedding], n_results=n_results
    ) 
    
    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "path": results["metadatas"][0][i]["path"],
            "filename": results["metadatas"][0][i]["filename"],
            "brief": results["metadatas"][0][i]["brief"],
            "tags": results["metadatas"][0][i]["tags"],
            "scene": results["metadatas"][0][i]["scene"],
            "condition": results["metadatas"][0][i]["condition"],
            "similarity_score": 1 - results["distances"][0][i],  # Closer to 1 = better match
        })
        
    return hits


def build_where_clause(filters: dict) -> dict:
    """
    BUG FIX: ChromaDB requires:
      - Each field condition to use an explicit operator e.g. {"field": {"$eq": "value"}}
      - Multiple conditions to be wrapped in a "$and" list
    Passing a plain dict with multiple keys like {"scene": "outdoor", "condition": "damaged"}
    raises: ValueError: Expected where to have exactly one operator
    """
    if not filters:
        return {}

    conditions = [{key: {"$eq": value}} for key, value in filters.items()]

    if len(conditions) == 1:
        return conditions[0]
    else:
        return {"$and": conditions}


def filter_search(query: str, filters: dict = None, collection_name:str="images")-> list[dict]:
    """Search with optional metadata filters"""
    collection = chroma_client.get_or_create_collection(collection_name)
    query_embedding = embed_text(query)
    
    kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": 10
    }
    if filters:
        kwargs["where"] = build_where_clause(filters)
    
    results = collection.query(**kwargs)
    
    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "path": results["metadatas"][0][i]["path"],
            "filename": results["metadatas"][0][i]["filename"],
            "brief": results["metadatas"][0][i]["brief"],
            "score": round(1 - results["distances"][0][i], 3)
        })
    
    return hits


# --- MAIN ---

def main():
    print("Visual Search Engine")
    print("1. Index a folder of images")
    print("2. Search images")
    print("3. Filtered search (by scene or condition)")
    
    choice = input("\nChoice: ").strip()
    
    if choice == "1":
        folder = input("Folder to index: ").strip()
        reindex = input("Force re-index existing? (y/n): ").lower() == "y"
        index_image_folder(folder, force_reindex=reindex)
    
    elif choice == "2":
        while True:
            query = input("\nSearch query (or 'quit'): ").strip()
            if query.lower() == "quit":
                break
            
            results = search_images(query)
            print(f"\nTop {len(results)} results:")
            for r in results:
                print(f"\n  [{r['similarity_score']:.2f}] {r['filename']}")
                print(f"  {r['brief']}")
                print(f"  Tags: {r['tags']}")
                print(f"  Path: {r['path']}")
    
    elif choice == "3":
        query = input("Query: ").strip()
        scene = input("Scene filter (indoor/outdoor/document/leave blank): ").strip()
        condition = input("Condition filter (damaged/good/leave blank): ").strip()
        
        filters = {}
        if scene:
            filters["scene"] = scene
        if condition:
            filters["condition"] = condition
        
        results = filter_search(query, filters if filters else None)
        for r in results:
            print(f"\n[{r['score']:.2f}] {r['filename']}")
            print(f"  {r['brief']}")

if __name__ == "__main__":
    main()