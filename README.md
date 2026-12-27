
# Self-Correcting Graph-Augmented Retrieval-Augmented Generation (GraphRAG)

### A Knowledge Graph-based RAG system with Hybrid Retrieval, Dynamic Hallucination Detection and Faithfulness Verification

<p align="center">
  <b>Improving the reliability, traceability and factual accuracy of AI-generated responses through Knowledge Graphs and evidence verification.</b>
</p>

---

## 📌 Project Overview

Traditional Retrieval-Augmented Generation (RAG) systems primarily rely on similarity-based document retrieval to generate answers. However, they may fail to identify relationships distributed across multiple documents, resulting in incomplete answers or unsupported information.

This project introduces a **Self-Correcting Graph-Augmented Retrieval-Augmented Generation (GraphRAG)** system that combines hybrid document retrieval, Knowledge Graph traversal and runtime claim verification.

The system retrieves relevant textual evidence, explores entity relationships through a Knowledge Graph, generates an answer using a Large Language Model (LLM), and verifies individual claims before presenting the final response.

If unsupported claims are detected, the system attempts to correct the generated answer using evidence from the retrieved context.

## 🎯 Objectives

- Improve factual reliability of AI-generated answers.
- Extract and represent relationships between entities using Knowledge Graphs.
- Combine keyword-based retrieval techniques with graph-based retrieval.
- Enable multi-hop reasoning across multiple documents.
- Detect unsupported claims through claim-level verification.
- Implement an automatic self-correction mechanism.
- Provide traceability through retrieved sources and graph evidence.

## 🏗️ System Architecture

The proposed system follows the pipeline below:

1. **Document Ingestion:** Upload PDF and TXT documents.
2. **Text Extraction:** Extract document content using PyPDF.
3. **Text Processing:** Divide extracted content into manageable chunks.
4. **Triplet Extraction:** Extract Subject-Relation-Object (SPO) triplets using an LLM.
5. **Knowledge Graph Construction:** Build an entity relationship graph and store extracted triplets in JSON cache.
6. **Hybrid Retrieval:** Retrieve relevant textual evidence using TF-IDF and BM25.
7. **Graph Traversal:** Apply bounded Breadth-First Search (BFS) to identify connected entities and multi-hop relationships.
8. **Context Fusion:** Combine vector-style text retrieval and graph evidence.
9. **Answer Generation:** Generate an evidence-grounded answer using a Groq-hosted Qwen model.
10. **Claim Verification:** Break down the generated answer into individual claims and verify them against retrieved evidence.
11. **Self-Correction:** Regenerate the answer when unsupported claims are identified.
12. **Final Response:** Return the verified answer with evidence, faithfulness score and graph information.

## 🔄 Workflow

```text
        PDF / TXT Documents
                 |
                 v
          Document Ingestion
                 |
                 v
           Text Extraction
                 |
                 v
          Text Chunking
                 |
                 v
          LLM Triplet Extraction
                 |
                 v
       Knowledge Graph Construction
                 |
                 v
        +----------------------+
        |                      |
        v                      v
   TF-IDF + BM25          Graph Traversal
        |                      |
        v                      v
   Text Evidence          Graph Evidence
        |                      |
        +----------+-----------+
                   |
                   v
              Context Fusion
                   |
                   v
             LLM Generation
                   |
                   v
            Claim Verification
                   |
                   v
          Faithfulness Evaluation
                   |
             +-----+-----+
             |           |
          Supported   Unsupported
             |           |
             v           v
        Final Answer  Self-Correction
                         |
                         v
                  Re-verification
                         |
                         v
                    Final Answer
```

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM API | Groq API |
| Language Model | Qwen |
| Document Processing | PyPDF |
| Text Retrieval | TF-IDF |
| Ranking Algorithm | BM25 |
| Similarity Measurement | Cosine Similarity |
| Knowledge Graph | In-memory Graph |
| Graph Traversal | Breadth-First Search (BFS) |
| Data Storage | JSON |
| Frontend | Streamlit |
| Graph Visualization | Graphviz |
| Numerical Processing | NumPy |

## ✨ Key Features

### 1. Document Ingestion
Supports uploading multiple PDF and TXT documents and extracting their textual content for downstream processing.

### 2. Knowledge Graph Construction
Extracts Subject-Relation-Object triplets from documents and constructs a Knowledge Graph representing entities and their relationships.

Example:

```text
AlphaTech Holdings
       |
       | ACQUIRED
       v
Nexis Logistics
       |
       | PARTNERED_WITH
       v
Vanguard Shipping
       |
       | SUBJECT_TO
       v
Trade Restrictions
```

### 3. Hybrid Retrieval
Combines TF-IDF cosine similarity and BM25 ranking to retrieve relevant textual evidence.

### 4. Multi-Hop Graph Traversal
Uses bounded BFS traversal to identify indirect relationships between entities across different documents.

### 5. Evidence-Grounded Answer Generation
Uses retrieved textual and graph evidence to generate answers while reducing unsupported assumptions.

### 6. Claim-Level Verification
Decomposes generated answers into atomic claims and checks whether each claim is supported by the available evidence.

### 7. Dynamic Self-Correction
If the faithfulness score falls below the configured threshold, the system attempts targeted answer correction and re-verification.

### 8. Evidence Traceability
Provides retrieved text sources, document references and Knowledge Graph evidence to make the answer more transparent.

## 📸 Application Screenshots

### 1. Home Page

The main interface provides document upload functionality and access to the GraphRAG pipeline.

![Home Page](screenshots/01_Home_Page.png)

### 2. Question and Verified Response

Users can submit questions and receive evidence-grounded responses generated using the hybrid retrieval and Knowledge Graph pipeline.

![Question and Verified Response](screenshots/02_Question_Response.png)

### 3. Claim Verification

Individual claims are evaluated against retrieved evidence to identify supported and unsupported statements.

![Claim Verification](screenshots/03_Claim_Verification.png)

### 4. Retrieved Text Sources

Displays relevant text passages retrieved from uploaded documents to support the generated answer.

![Retrieved Text Sources](screenshots/04_Retrieved_Sources.png)

### 5. Knowledge Graph Evidence

Displays the graph relationships and traversal evidence used to support multi-hop reasoning.

![Knowledge Graph Evidence](screenshots/05_Knowledge_Graph_Evidence.png)

### 6. Knowledge Graph Visualization

Visual representation of entities and their relationships extracted from the uploaded documents.

![Knowledge Graph Visualization](screenshots/06_Knowledge_Graph.png)

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or above
- pip
- Groq API account
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/self_correcting_graphrag.git

cd self_correcting_graphrag
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure Groq API Key

1. Visit https://console.groq.com/
2. Create an account or sign in.
3. Generate an API key from the API Keys section.
4. Create a `.env` file in the project root.

```bash
cp .env.example .env
```

Add your credentials:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model_id
```

Replace the model ID with one currently available in your Groq account and supported by the project.

**Important:** Never upload your actual `.env` file or API key to GitHub.

### Step 5: Run the Application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 🚀 How to Use

1. Launch the Streamlit application.
2. Initialize the pipeline from the sidebar.
3. Upload relevant PDF or TXT enterprise documents.
4. Click the document processing button.
5. Enter a question related to the uploaded documents.
6. Review the generated answer.
7. Examine claim-level verification and the faithfulness score.
8. Explore retrieved textual sources.
9. Inspect Knowledge Graph evidence and graph visualization.
10. Review the final verified response.

## 🧪 Example Use Case

Consider the following fictional enterprise scenario:

- AlphaTech Holdings acquired a 65% controlling stake in Nexis Logistics.
- Nexis Logistics entered into a maritime supply-chain partnership with Vanguard Shipping.
- Vanguard Shipping is subject to trade restrictions.

**Query:**

```text
Does AlphaTech Holdings have an indirect relationship
with an entity subject to trade restrictions?
```

**Reasoning Path:**

```text
AlphaTech Holdings
        |
        v
Nexis Logistics
        |
        v
Vanguard Shipping
        |
        v
Trade Restrictions
```

The system uses the Knowledge Graph to connect relationships distributed across multiple documents and combines the resulting graph evidence with retrieved text to generate an answer.

*Note: The example entities and enterprise documents used for demonstration are fictional.*

## 📊 Faithfulness Verification

The system evaluates the generated response by decomposing it into individual claims and checking each claim against retrieved evidence.

The faithfulness score is calculated as:

\[
F = \frac{\text{Number of Supported Claims}}
{\text{Total Number of Claims}}
\]

The configured acceptance threshold is:

```text
Faithfulness Threshold = 0.85
```

If the score is below the threshold, the system attempts self-correction, subject to its configured retry limit.

Unsupported claims are not automatically treated as factual merely because the model generates them.

## 📁 Project Structure

```text
self_correcting_graphrag/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── llm.py
│   ├── knowledge_graph.py
│   ├── retrieval.py
│   ├── cache.py
│   ├── pipeline.py
│   └── evaluate.py
│
├── data/
│   └── processed/
│       └── triplet_cache.json
│
├── outputs/
│
└── screenshots/
    ├── 01_Home_Page.png
    ├── 02_Question_Response.png
    ├── 03_Claim_Verification.png
    ├── 04_Retrieved_Sources.png
    ├── 05_Knowledge_Graph_Evidence.png
    └── 06_Knowledge_Graph.png
```

## ⚠️ Limitations

- The quality of Knowledge Graph construction depends on the accuracy of LLM-based triplet extraction.
- Processing and verification introduce additional computational and API latency.
- The current implementation uses a bounded graph traversal strategy.
- Scanned documents and complex tables may require additional OCR and extraction capabilities.
- Larger and more diverse datasets are required for broader performance evaluation.
- The current in-memory graph implementation is not designed as a distributed graph database.

## 🔮 Future Scope

- Integrate OCR for scanned documents and image-based PDFs.
- Implement Temporal Knowledge Graphs to represent time-dependent relationships.
- Integrate Natural Language Inference (NLI) models for advanced claim verification.
- Expand evaluation using larger real-world datasets.
- Introduce scalable graph databases such as Neo4j.
- Improve multi-user support, access control and distributed storage.
- Explore more advanced hybrid retrieval and reranking techniques.


## 📚 Research Direction

This project explores the combination of Retrieval-Augmented Generation, Knowledge Graphs, hybrid information retrieval and runtime verification to improve the reliability of LLM-generated responses.

## 📄 License

This project is developed for academic and research purposes.

---

<p align="center">
  <b>Self-Correcting GraphRAG</b><br>
  Making AI-generated answers more evidence-grounded, traceable and reliable.
</p>
