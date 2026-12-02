# RAG From Scratch

A modular Retrieval-Augmented Generation (RAG) system built from scratch to explore the fundamentals of document processing, semantic retrieval, embeddings, vector indexing, language model integration, and advanced RAG architectures.

## Project Objectives

- Understand and implement each component of a RAG pipeline.
- Build reusable, independently testable Python modules.
- Explore text-based and multimodal document retrieval.
- Evaluate retrieval quality and grounded answer generation.
- Develop a hybrid local-cloud architecture.

## Current Implementation

### Document Ingestion

- PDF text extraction using PyMuPDF.
- Text normalization and preprocessing.
- Page-level metadata and text statistics.
- Raster image detection and metadata extraction.
- Image bounding boxes and PDF object references.
- Configurable text-only and image-aware ingestion.
- Exploratory data analysis using Pandas and Matplotlib.
- Lossless round-trip JSON persistence for supported records.

### Testing

- 30 passing automated unit and integration tests.
- 100% statement coverage across the current ingestion implementation.
- Regression testing for floating-point serialization precision.
- Deterministic PDF fixtures generated during testing.

## Architecture

PDF Document → Modular Ingestion → Text and Image Metadata → Processed Records → JSON Persistence

Text extraction, image metadata extraction, preprocessing, and persistence are implemented as independent modules coordinated by a common ingestion function.

## Dataset

Human Nutrition: 2020 Edition

https://pressbooks.oer.hawaii.edu/humannutrition2/

The dataset is stored locally and is not included in the repository.

## Technology Stack

- Python 3.12
- PyMuPDF
- Pandas
- Matplotlib
- Jupyter
- Pytest
- Pytest-cov

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run Tests

```bash
python -m pytest tests/ -v
```

## Generate Coverage Report

```bash
python -m pytest tests/ --cov=src --cov-report=term-missing
```

## Development Roadmap

- [x] Document ingestion
- [x] Text preprocessing
- [x] Raster image metadata extraction
- [x] Exploratory data analysis
- [x] Data persistence
- [x] Modular ingestion architecture
- [x] Unit and integration testing
- [ ] Sentence segmentation
- [ ] Chunking strategies
- [ ] Text embeddings
- [ ] Vector indexing
- [ ] Semantic retrieval
- [ ] Hosted LLM integration
- [ ] RAG evaluation
- [ ] Hybrid search and reranking
- [ ] OCR and layout-aware parsing
- [ ] Multimodal RAG
- [ ] Graph RAG
- [ ] Agentic RAG
- [ ] Application deployment

## Current Limitations

The ingestion pipeline currently extracts text and raster image metadata. OCR, image understanding, vector-drawn diagram extraction, structured table reconstruction, and advanced document parsing are planned extensions.

## Project Status

Document ingestion and preprocessing subsystem implemented and tested. The next development stage is sentence segmentation and chunking.