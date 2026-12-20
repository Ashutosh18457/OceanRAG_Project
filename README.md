<div align="center">

# 🌊 OceanRAG (GT-RAG)

**Geo-Temporal Retrieval-Augmented Generation for Oceanographic Data Analysis**

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-2563EB?style=flat-square)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-Embeddings-F59E0B?style=flat-square)
![xarray](https://img.shields.io/badge/xarray-NetCDF4-0F766E?style=flat-square)

</div>

---

## Overview

**OceanRAG (GT-RAG)** is a modular Python system for semantic search, retrieval, and visualization over oceanographic NetCDF datasets. It combines **Sentence Transformers** embeddings, **ChromaDB** vector persistence, and an interactive **Streamlit** interface to enable natural-language exploration of temperature, salinity, and depth trends.

---

## Key Features

- **NetCDF Oceanographic Data Pipeline:** Loads and preprocesses geospatial-temporal ocean datasets (`xarray`, `netCDF4`, `pandas`, `numpy`), with automatic sample data generation (`sample_ocean_data.nc`).
- **Semantic Embedding & Vector Indexing:** Encodes oceanographic records and chunks using `sentence-transformers` and stores them persistently in `ChromaDB`.
- **Natural-Language Query Processing & Retrieval:** Parses user queries and retrieves relevant geo-temporal context through a dedicated retrieval engine.
- **Interactive Web Interface:** Built with **Streamlit** (`app.py`) featuring system initialization controls, query history, summary cards, and interactive visualizations (`matplotlib`, `plotly`).
- **Automated Scientific Plots:** Generates temperature time series, salinity-depth profiles, heatmaps, and vertical ocean profiles.

---

## Repository Structure

```text
OceanRAG_Project/
├── app.py                  # Streamlit web interface
├── main.py                 # GT-RAG orchestration pipeline (GTRAGSystem)
├── data_loader.py          # NetCDF data loading & sample dataset creation
├── preprocessing.py        # Data cleaning & chunking utilities
├── embedding.py            # Sentence-Transformer embedding generator
├── query_processor.py      # Natural-language query parsing & embedding
├── retrieval_engine.py     # Semantic retrieval over indexed records
├── requirements.txt        # Python dependencies
├── heatmap.png             # Generated oceanographic heatmap visualization
├── profile.png             # Generated vertical profile visualization
├── salt_depth.png          # Generated salinity vs. depth plot
├── temp_time.png           # Generated temperature over time plot
└── README.md
```

---

## Sample Visualizations

| Temperature Over Time | Salinity vs. Depth |
| :---: | :---: |
| ![Temperature Over Time](temp_time.png) | ![Salinity vs Depth](salt_depth.png) |

| Oceanographic Heatmap | Vertical Profile |
| :---: | :---: |
| ![Heatmap](heatmap.png) | ![Profile](profile.png) |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Ashutosh18457/OceanRAG_Project.git
cd OceanRAG_Project
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

---

## Tech Stack

- **Data & Scientific Computing:** `numpy`, `pandas`, `scipy`, `xarray`, `netCDF4`
- **Embeddings & Vector Store:** `sentence-transformers`, `chromadb`
- **Visualization & UI:** `streamlit`, `matplotlib`, `plotly`
- **Dataset Access:** `kaggle`

> **Note:** Make sure supporting helper modules imported by `main.py` (`vector_db.py`, `trend_analysis.py`, `visualization.py`) are available in your local environment before executing the full end-to-end pipeline.
