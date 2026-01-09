# Anime Character Image Retrieval System

An interactive image retrieval system with relevance feedback for anime character faces, built with Streamlit, CLIP, and FAISS.

## Overview

This system allows users to search for similar anime character images using either image queries or text descriptions. It incorporates relevance feedback using the Rocchio algorithm to iteratively refine search results based on user interaction.

### Demo Video

Watch the demo video: [https://youtu.be/GTCf06ZWVwk](https://youtu.be/GTCf06ZWVwk)

## Features

### Core Functionality
- **Image Query**: Upload an image to find visually similar anime character faces
- **Text Query**: Search using natural language descriptions (e.g., "cute anime girl with blue hair")
- **Relevance Feedback**: Mark images as relevant/irrelevant to improve search results iteratively
- **Re-ranking**: Optional re-ranking algorithm that combines multiple similarity measures for better accuracy
- **Interactive GUI**: User-friendly Streamlit interface with dark mode support

### Advanced Features
- **Automatic Feature Caching**: Pre-computed features are cached for faster subsequent searches
- **Metadata Display**: View detailed character information by clicking on images
- **Configurable Results**: Adjust the number of retrieved images (5-50)
- **Distance Metrics**: View similarity distances for each result

## Architecture

### Technology Stack

- **Frontend**: Streamlit (web-based GUI)
- **Feature Extraction**: CLIP (Contrastive Language-Image Pre-training) model
  - Model: `openai/clip-vit-base-patch32` (512-dimensional embeddings)
- **Similarity Search**: FAISS (Facebook AI Similarity Search)
  - Index Type: Flat L2 (exact nearest neighbor search)
- **Relevance Feedback**: Rocchio Algorithm
- **Dataset**: `adi2606/Anime_Characters` from Hugging Face

### System Components

1. **Dataset Loader** (`dataset_loader.py`)
   - Loads anime character dataset from Hugging Face or local cache
   - Handles image preprocessing and metadata parsing

2. **Feature Extractor** (`feature_extractor.py`)
   - Extracts image and text features using CLIP model
   - Supports batch processing for efficiency
   - Normalizes features for cosine similarity

3. **Retrieval Engine** (`retrieval_engine.py`)
   - Builds and manages FAISS index
   - Performs similarity search
   - Implements optional re-ranking with multiple similarity measures

4. **Relevance Feedback** (`relevance_feedback.py`)
   - Implements Rocchio algorithm for query refinement
   - Combines original query with relevant and non-relevant document vectors

5. **Main Application** (`app.py`)
   - Streamlit interface
   - Manages user interactions and state
   - Coordinates all components

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Hugging Face account (for dataset access)

### Step-by-Step Installation

1. **Clone or download the project**

2. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

3. **Login to Hugging Face** (required for dataset access):
```bash
huggingface-cli login
```
Enter your Hugging Face token when prompted.

4. **Prepare the dataset** (optional):
   - The dataset will be automatically downloaded on first run
   - Alternatively, place the dataset in `./data/Anime_Characters/` directory

## Usage

### Running the Application

1. **Start the Streamlit app**:
```bash
streamlit run app.py
```

2. **First Run**:
   - The app will download the dataset from Hugging Face (if not cached locally)
   - Extract features from all images (this may take 10-30 minutes depending on dataset size)
   - Build the FAISS index
   - Features and index are cached in `./cache/` directory

3. **Subsequent Runs**:
   - Loads pre-computed features and index (much faster)
   - Ready to use immediately

### Using the Interface

#### Text Query
1. Select "Text Query" from the sidebar
2. Enter a text description (e.g., "cute anime girl with blue hair")
3. Click "Search"
4. Review the results

#### Image Query
1. Select "Image Query" from the sidebar
2. Upload an image file (PNG, JPG, JPEG)
3. Click "Search"
4. Review similar images

#### Relevance Feedback (with Re-ranking enabled)
1. Enable "Enable Re-ranking" checkbox in the sidebar
2. After getting search results, mark images as "Relevant" using the checkboxes
3. Unselected images are automatically considered non-relevant
4. Click "Refine Search" to improve results using the Rocchio algorithm
5. Repeat steps 2-4 until satisfied with results

#### Viewing Metadata
- Click "View character" button below any image
- Character information appears in the sidebar
- Includes character name, series, and other metadata if available

## Technical Details

### Rocchio Algorithm

The system uses the Rocchio algorithm for relevance feedback:

```
Q_new = α × Q_original + β × (1/|R|) × Σ(R) - γ × (1/|NR|) × Σ(NR)
```

**Parameters**:
- `α (alpha) = 1.0`: Weight for original query
- `β (beta) = 0.75`: Weight for relevant documents
- `γ (gamma) = 0.25`: Weight for non-relevant documents

**How it works**:
1. Starts with the original query vector
2. Moves toward the centroid of relevant documents
3. Moves away from the centroid of non-relevant documents
4. Normalizes the refined query vector

### Re-ranking Algorithm

When re-ranking is enabled:
1. Retrieves 3×K candidates from the index
2. Re-scores candidates using:
   - Cosine similarity (70% weight)
   - Inverse distance score (30% weight)
3. Returns top K re-ranked results

### Feature Extraction

- **Model**: CLIP ViT-Base/32
- **Feature Dimension**: 512
- **Normalization**: L2 normalization for cosine similarity
- **Batch Processing**: 32 images per batch

### Similarity Search

- **Index Type**: FAISS IndexFlatL2 (exact search)
- **Distance Metric**: L2 (Euclidean) distance on normalized vectors
- **Search Complexity**: O(n) where n is the number of images

## Project Structure

```
IR_assigment2/
├── app.py                      # Main Streamlit application
├── dataset_loader.py           # Dataset loading and preprocessing
├── feature_extractor.py        # CLIP-based feature extraction
├── retrieval_engine.py        # FAISS-based similarity search
├── relevance_feedback.py      # Rocchio algorithm implementation
├── utils.py                   # Utility functions
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── cache/                     # Cached features and index
│   ├── features.npy          # Pre-computed image features
│   ├── index.index           # FAISS index file
│   └── index.meta            # Index metadata
└── data/                      # Dataset directory
    └── Anime_Characters/     # Anime character dataset
        ├── anime_characters_dataset.json
        └── dataset/          # Image files
```

## Configuration

### Adjustable Parameters

**In the UI**:
- Number of results: 5-50 (default: 20)
- Re-ranking: Enable/disable (default: enabled)

**In the code**:
- `MAX_IMAGES` in `app.py`: Maximum number of images to process (default: 10000)
- Rocchio parameters in `app.py`: `alpha=1.0`, `beta=0.75`, `gamma=0.25`
- Batch size in `feature_extractor.py`: 32 images per batch
- Re-ranking weights in `retrieval_engine.py`: 0.7 (cosine) + 0.3 (distance)

## Performance

- **Feature Extraction**: ~0.1-0.5 seconds per image (depends on hardware)
- **Index Building**: ~1-5 seconds for 10,000 images
- **Search Time**: <100ms for queries (with cached index)
- **Re-ranking**: Adds ~50-100ms overhead

## Future Improvements

Potential enhancements:
- Support for larger CLIP models (ViT-Large)
- HNSW index for faster approximate search (currently disabled due to macOS compatibility)
- Additional relevance feedback algorithms
- Query expansion techniques
- Performance metrics visualization

## License

This project is for educational purposes (CS419 Assignment 2 of HCMUS).

## Acknowledgments

- Dataset: `adi2606/Anime_Characters` from Hugging Face
- CLIP model: OpenAI
- FAISS: Facebook AI Research
