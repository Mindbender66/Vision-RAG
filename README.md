# 🔍 Vision RAG — Visual Retrieval-Augmented Generation

> A multimodal AI system that retrieves semantically relevant images from a database using a **natural language query**, then generates descriptive captions using a vision-language model — powered by **CLIP**, **FAISS**, and **BLIP**.

---

## 🧠 What is Vision RAG?

**RAG (Retrieval-Augmented Generation)** grounds a model's output in retrieved evidence rather than pure parametric memory. **Vision RAG** extends this idea to the visual domain:

```
User types:  "a child playing on a rope net"
                          │
                          ▼
              CLIP encodes query → 512-dim vector
                          │
                          ▼
              FAISS searches image index → Top-k images
                          │
                          ▼
              BLIP generates captions for retrieved images
                          │
                          ▼
         Re-rank by CLIP(query) ↔ CLIP(caption) similarity
                          │
                          ▼
         Output: Ranked images + natural language captions
```

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                 OFFLINE INDEXING PHASE                   │
│  Runs once — saves embeddings to .pt file                │
├──────────────────────────────────────────────────────────┤
│  Images + captions.txt                                   │
│       │                                                  │
│       ▼                                                  │
│  Group 5 captions per image                              │
│       │                                                  │
│       ▼                                                  │
│  CLIP (clip-ViT-B-32)                                    │
│    ├── Encode image       → 512-d normalised vector      │
│    └── Encode 5 captions → avg → normalise → 512-d vec  │
│       │                                                  │
│       ▼                                                  │
│  Save image_embeddings + text_embeddings → .pt file      │
│       │                                                  │
│       ▼                                                  │
│  Build FAISS IndexFlatIP (cosine similarity)             │
└──────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────┐
│                  ONLINE QUERY PHASE                      │
│  Runs on every user query                                │
├──────────────────────────────────────────────────────────┤
│  Text Query                                              │
│       │                                                  │
│       ▼                                                  │
│  CLIP Text Encoder → 512-d query vector                  │
│       │                                                  │
│       ▼                                                  │
│  FAISS index.search() → Top-k images + scores           │
│       │                                                  │
│       ▼                                                  │
│  BLIP: Generate caption for each retrieved image         │
│       │                                                  │
│       ▼                                                  │
│  Re-rank: CLIP(query) ↔ CLIP(BLIP_caption)              │
│       │                                                  │
│       ▼                                                  │
│  Final output: (image, score, caption) ranked list       │
└──────────────────────────────────────────────────────────┘
```

---

## 🤖 Models Used

| Model | Source | Role |
|-------|--------|------|
| `clip-ViT-B-32` | OpenAI via SentenceTransformers | Encodes images AND text into a shared 512-d space |
| `blip-image-captioning-base` | Salesforce via HuggingFace | Generates natural language captions for retrieved images |
| `faiss.IndexFlatIP` | Meta AI (FAISS) | Exact cosine similarity search over image embeddings |

### Why CLIP?
CLIP is trained on 400M (image, text) pairs using **contrastive learning** — matching pairs are pulled together in vector space, mismatches are pushed apart. This gives it a **shared embedding space** where text and image vectors are directly comparable via cosine similarity — the backbone of any text-to-image retrieval system.

### Why BLIP?
BLIP generates human-readable captions from images. These captions are then re-encoded with CLIP for **caption-based re-ranking**, which is often more semantically precise than raw image-to-text similarity.

### Why FAISS?
As the image database grows, brute-force cosine similarity becomes too slow. FAISS builds an index structure for **sub-linear search time**. With `IndexFlatIP` (exact inner-product search), normalised embeddings give exact cosine similarity results.

---

## 📦 Dataset

- **Format:** Image folder + `captions.txt` CSV (columns: `image`, `caption`)
- **Style:** MS-COCO / Flickr30k — each image paired with **5 human-written captions**
- **Why multiple captions?** All 5 caption embeddings are averaged into a single representative vector, making retrieval more robust across query variations

```
Dataset/
├── Images/
│   ├── 000000001.jpg
│   ├── 000000002.jpg
│   └── ...
└── captions.txt          ← CSV: image, caption
```

**Caption file example:**
```csv
image,caption
000000001.jpg,A child playing on a rope net at a playground
000000001.jpg,A young boy climbing on a rope structure
000000002.jpg,Two people sitting by a lake
```

---

## 📈 Project Evolution (3 Versions)

| Version | Key Features | What Was Added |
|---------|-------------|----------------|
| **v1 — Initial** | CLIP + BLIP basic | Direct cosine similarity, one caption per image |
| **v2 — Working** | Grouped captions + mean embeddings | Groups 5 captions per image → average → richer representation |
| **v3 — Optimised** | FAISS + normalisation + BLIP re-ranking | L2 normalisation, FAISS index, caption-based re-ranking |

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/vision-rag.git
cd vision-rag
```

### 2. Install Dependencies
```bash
pip install sentence-transformers transformers accelerate torch torchvision \
            pillow tqdm faiss-cpu pandas matplotlib
```

### 3. Prepare Your Dataset
```
MyDrive/
├── Images/           ← your image files (.jpg / .png)
└── captions.txt      ← CSV with 'image' and 'caption' columns
```

### 4. Run on Google Colab (Recommended — GPU)
Upload `vision_rag_deploy.py` to Colab, mount Google Drive, update the paths at the top:
```python
image_folder   = '/content/drive/MyDrive/Images'
caption_file   = '/content/drive/MyDrive/captions.txt'
embedding_file = '/content/drive/MyDrive/clip_embeddings_optimized.pt'
```
Then run all cells with a **GPU runtime** (T4 or better).

---

## 🔍 Example Usage

```python
# Single query
results = vision_rag("a child playing in the park", top_k=3)

# Output:
# Rank 1: 000001234.jpg → a young boy climbing on a rope net  (Score: 0.8741)
# Rank 2: 000005678.jpg → children playing on playground equipment  (Score: 0.8312)
# Rank 3: 000009012.jpg → a kid on a slide in a sunny park  (Score: 0.8109)
```

---

## 📊 Evaluation — Retrieval Accuracy

```python
accuracy_results = compute_retrieval_accuracy(
    image_embeddings, text_embeddings, top_k_values=[1, 3]
)
# Example output:
# Retrieval Accuracy (Top-1): 52.30%
# Retrieval Accuracy (Top-3): 74.80%
```

| Metric | What It Measures |
|--------|-----------------|
| **Recall@1** | Correct image is the #1 result — strictest measure |
| **Recall@3** | Correct image appears in top 3 — closer to real-world use |

---

## 🗂️ Repository Structure

```
vision-rag/
│
├── vision_rag_deploy.py     # Main pipeline script (all 3 versions)
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## 🧰 Tech Stack

| Library | Purpose |
|---------|---------|
| `sentence-transformers` | CLIP model wrapper for image + text encoding |
| `transformers` | BLIP captioning model (HuggingFace) |
| `faiss-cpu` | Fast vector similarity search |
| `torch / torchvision` | Deep learning framework & GPU support |
| `Pillow (PIL)` | Image loading and format conversion |
| `pandas` | Caption CSV loading and groupby operations |
| `tqdm` | Progress bars during embedding loops |
| `matplotlib` | Inline image display in Colab |
| `Google Colab` | Cloud GPU training environment |

---

## 💡 Key Design Decisions

**L2 Normalisation + Inner Product Search**
All embeddings are L2-normalised so inner product = cosine similarity. This allows FAISS `IndexFlatIP` to perform exact cosine search efficiently.

**Why average + re-normalise caption embeddings?**
The mean of normalised vectors is not itself normalised. Dividing by the norm after averaging (`emb / emb.norm()`) places the result back on the unit hypersphere — required for all FAISS comparisons to be valid.

**BLIP Re-ranking**
CLIP's initial retrieval compares image features to text. After BLIP generates captions, comparing `CLIP(caption)` to `CLIP(query)` is a text-to-text comparison — more semantically aligned to the user's intent, often improving final ranking quality.

**model.eval() before inference**
Disables Dropout and switches BatchNorm to use running statistics — critical for deterministic, production-quality outputs.

---

## 🔧 Future Improvements

- [ ] Upgrade to `clip-ViT-L-14` for higher Recall@K scores
- [ ] Switch to `faiss.IndexIVFFlat` or `IndexHNSW` for million-scale databases
- [ ] Add multi-modal queries (image-as-query, not just text)
- [ ] Fine-tune CLIP on domain-specific data (medical, satellite, etc.)
- [ ] Build a Gradio / Streamlit web demo
- [ ] Pre-generate and cache BLIP captions offline to eliminate re-ranking latency
- [ ] Pass captions to an LLM (GPT-4, Claude) for grounded answer generation
- [ ] Add batch inference for BLIP (process multiple images per forward pass)

---

## 📄 References

- [CLIP — Learning Transferable Visual Models (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)
- [BLIP — Bootstrapping Language-Image Pre-training (Li et al., 2022)](https://arxiv.org/abs/2201.12086)
- [FAISS — A Library for Efficient Similarity Search (Johnson et al., Meta AI)](https://github.com/facebookresearch/faiss)
- [SentenceTransformers — CLIP Models](https://www.sbert.net/examples/applications/image-search/README.html)
- [MS-COCO Dataset](https://cocodataset.org/)

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. It demonstrates the Vision RAG pipeline and is not intended as a production-grade image search service.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
