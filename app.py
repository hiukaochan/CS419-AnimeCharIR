"""
Streamlit app for anime face image retrieval with relevance feedback
"""
import os
# Fix OpenMP duplicate library error on macOS
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import streamlit as st
import numpy as np
from PIL import Image
import pickle
import json
from dataset_loader import AnimeDatasetLoader
from feature_extractor import CLIPFeatureExtractor
from retrieval_engine import RetrievalEngine
from relevance_feedback import RocchioRelevanceFeedback
from utils import ensure_dir, resize_image

# Page configuration
st.set_page_config(
    page_title="Anime Character Retrieval",
    page_icon="🎨",
    layout="wide"
)


# Constants
CACHE_DIR = "./cache"
FEATURES_FILE = os.path.join(CACHE_DIR, "features.npy")
INDEX_FILE = os.path.join(CACHE_DIR, "index")
MAX_IMAGES = 5000  # Limit dataset size for faster processing

# Initialize session state
if 'retrieval_engine' not in st.session_state:
    st.session_state.retrieval_engine = None
if 'feature_extractor' not in st.session_state:
    st.session_state.feature_extractor = None
if 'dataset_loader' not in st.session_state:
    st.session_state.dataset_loader = None
if 'current_query' not in st.session_state:
    st.session_state.current_query = None
if 'current_results' not in st.session_state:
    st.session_state.current_results = []
if 'relevant_indices' not in st.session_state:
    st.session_state.relevant_indices = set()
if 'non_relevant_indices' not in st.session_state:
    st.session_state.non_relevant_indices = set()
if 'iteration_count' not in st.session_state:
    st.session_state.iteration_count = 0
if 'selected_image_idx' not in st.session_state:
    st.session_state.selected_image_idx = None
if 'metadata_dict' not in st.session_state:
    st.session_state.metadata_dict = None


@st.cache_resource
def load_feature_extractor():
    """Load CLIP feature extractor"""
    return CLIPFeatureExtractor()


@st.cache_data
def load_metadata():
    """Load metadata from JSON file"""
    json_path = os.path.join("./data/Anime_Characters", "anime_characters_dataset.json")
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            metadata_list = json.load(f)
        # Create a dictionary mapping image paths to metadata
        # Use multiple keys for flexible lookup
        metadata_dict = {}
        for item in metadata_list:
            image_path = item.get('image_path', '')
            # Store with original path
            metadata_dict[image_path] = item
            # Store with normalized path (without dataset/)
            normalized_path = image_path.replace('dataset/', '')
            metadata_dict[normalized_path] = item
            # Store with just filename
            filename = os.path.basename(image_path)
            metadata_dict[filename] = item
            # Store with full local path
            full_path = os.path.join("./data/Anime_Characters", image_path)
            metadata_dict[full_path] = item
        return metadata_dict
    return {}


@st.cache_data
def load_dataset_and_features():
    """Load dataset and extract/load features"""
    ensure_dir(CACHE_DIR)
    
    # Initialize components
    dataset_loader = AnimeDatasetLoader(cache_dir="./data")
    feature_extractor = load_feature_extractor()
    
    # Check if features exist
    if os.path.exists(FEATURES_FILE) and os.path.exists(INDEX_FILE + ".index"):
        # Load dataset silently (no message)
        dataset_loader.load_dataset()
        images, image_paths = dataset_loader.prepare_images(max_images=MAX_IMAGES)
        
        # Load retrieval engine (will get feature_dim from loaded index)
        retrieval_engine = RetrievalEngine(feature_dim=512)
        retrieval_engine.load(INDEX_FILE, images)
        
        return dataset_loader, feature_extractor, retrieval_engine, images, image_paths
    else:
        st.info("Extracting features from dataset (this may take a while)...")
        # Load and prepare dataset
        dataset_loader.load_dataset()
        images, image_paths = dataset_loader.prepare_images(max_images=MAX_IMAGES)
        
        # Extract features
        features = feature_extractor.extract_image_features(images, batch_size=32)
        
        # Save features
        np.save(FEATURES_FILE, features)
        
        # Build retrieval engine
        retrieval_engine = RetrievalEngine(feature_dim=features.shape[1])
        retrieval_engine.build_index(features, images, image_paths)
        retrieval_engine.save(INDEX_FILE)
        
        st.success(f"Features extracted and saved for {len(images)} images!")
        return dataset_loader, feature_extractor, retrieval_engine, images, image_paths


def display_results(results, retrieval_engine, metadata_dict, cols_per_row=5, show_relevance_checkboxes=True):
    """Display search results in a grid with clickable images
    
    Args:
        results: List of (image_idx, distance) tuples
        retrieval_engine: RetrievalEngine instance
        metadata_dict: Dictionary of metadata
        cols_per_row: Number of columns per row
        show_relevance_checkboxes: Whether to show relevance feedback checkboxes
    """
    num_results = len(results)
    num_cols = cols_per_row
    
    for i in range(0, num_results, num_cols):
        cols = st.columns(num_cols)
        for j, col in enumerate(cols):
            idx = i + j
            if idx < num_results:
                result_idx, distance = results[idx]
                image, image_path = retrieval_engine.get_image(result_idx)
                
                if image:
                    with col:
                        # Resize image to constant size (200x200)
                        display_image = resize_image(image.copy(), max_size=200)
                        # Ensure constant size by resizing to exact dimensions
                        display_image = display_image.resize((200, 200), Image.Resampling.LANCZOS)
                        
                        # Create clickable image - button will be hidden by global CSS
                        button_key = f"img_btn_{result_idx}_{st.session_state.iteration_count}"
                        
                        # Display image
                        st.image(display_image, width=200)
                        
                        # Button to view character metadata
                        clicked = st.button("View character", key=button_key, use_container_width=True)
                        
                        # Handle click
                        if clicked:
                            st.session_state.selected_image_idx = result_idx
                            st.rerun()
                        
                        # Only show relevance checkbox if re-ranking is enabled
                        if show_relevance_checkboxes:
                            # Get current state
                            currently_relevant = result_idx in st.session_state.relevant_indices
                            
                            # Checkbox for relevance feedback
                            # Use unique keys that include result index and position to ensure stability
                            rel_key = f"rel_{result_idx}_{idx}_{st.session_state.iteration_count}"
                            
                            is_relevant = st.checkbox(
                                "Relevant",
                                key=rel_key,
                                value=currently_relevant
                            )
                            
                            # Update relevance sets based on checkbox state
                            # If checked, add to relevant; if unchecked, add to non-relevant
                            if is_relevant:
                                st.session_state.relevant_indices.add(result_idx)
                                st.session_state.non_relevant_indices.discard(result_idx)
                            else:
                                # Not selected = irrelevant
                                st.session_state.non_relevant_indices.add(result_idx)
                                st.session_state.relevant_indices.discard(result_idx)
                        
                        st.caption(f"Distance: {distance:.4f}")


def display_metadata_sidebar(image_idx, retrieval_engine, metadata_dict):
    """Display metadata in the sidebar"""
    if image_idx is None:
        return
    
    image, image_path = retrieval_engine.get_image(image_idx)
    if not image:
        return
    
    # Try to find metadata
    metadata = None
    if metadata_dict and isinstance(image_path, str):
        # Try different path formats
        path_variants = [
            image_path,  # Full path as stored
            os.path.basename(image_path),  # Just filename
            image_path.replace('./data/Anime_Characters/', ''),  # Relative path
            image_path.replace('./data/Anime_Characters/dataset/', ''),  # Without data prefix
            image_path.replace('dataset/', ''),  # Without dataset prefix
        ]
        
        for variant in path_variants:
            if variant in metadata_dict:
                metadata = metadata_dict[variant]
                break
        
        # If still not found, try partial matching
        if not metadata:
            filename = os.path.basename(image_path)
            for key in metadata_dict.keys():
                if filename in key or os.path.basename(key) == filename:
                    metadata = metadata_dict[key]
                    break
    
    # Display in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("Character Information")
    
    # Close button
    if st.sidebar.button("✕ Close", key="close_metadata", use_container_width=True):
        st.session_state.selected_image_idx = None
        st.rerun()
    
    st.sidebar.markdown("---")
    
    # Display image
    st.sidebar.image(resize_image(image.copy(), max_size=300), width=300)
    
    # Display metadata
    if metadata:
        st.sidebar.markdown(f"### {metadata.get('character_name', 'Unknown')}")
        st.sidebar.markdown(f"**Anime:** {metadata.get('anime_name', 'Unknown')}")
        
        if metadata.get('gender'):
            st.sidebar.markdown(f"**Gender:** {metadata['gender']}")
        if metadata.get('age'):
            st.sidebar.markdown(f"**Age:** {metadata['age']}")
        
        if metadata.get('description'):
            st.sidebar.markdown("**Description:**")
            # Convert markdown-style formatting
            description = metadata['description'].replace('__', '**')
            st.sidebar.markdown(description)
    else:
        st.sidebar.info("Metadata not available for this image.")


def main():
    st.title("Anime Character Retrieval System")
    st.markdown("Upload an image or enter a text query to find similar anime faces. Use relevance feedback to refine your search!")
    
    # Load dataset and features
    with st.spinner("Loading dataset and features..."):
        dataset_loader, feature_extractor, retrieval_engine, images, image_paths = load_dataset_and_features()
    
    st.session_state.dataset_loader = dataset_loader
    st.session_state.feature_extractor = feature_extractor
    st.session_state.retrieval_engine = retrieval_engine
    
    st.sidebar.header("Search Options")
    
    # Number of results to retrieve
    num_results = st.sidebar.slider(
        "Number of Results",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        help="Select how many similar images to retrieve"
    )
    
    # Re-ranking option
    use_rerank = st.sidebar.checkbox(
        "Enable Re-ranking",
        value=True,
        help="Re-rank results using multiple similarity measures for better accuracy"
    )
    
    # Query input
    query_type = st.sidebar.radio(
        "Query Type",
        ["Text Query", "Image Query"],
        index=0  # Default to Text Query
    )
    
    query_submitted = False
    
    if query_type == "Image Query":
        uploaded_file = st.sidebar.file_uploader(
            "Upload an image",
            type=['png', 'jpg', 'jpeg']
        )
        
        if uploaded_file is not None:
            query_image = Image.open(uploaded_file).convert('RGB')
            st.sidebar.image(query_image, caption="Query Image", width=300)
            
            if st.sidebar.button("Search", type="primary"):
                with st.spinner("Extracting features from query image..."):
                    query_features = feature_extractor.extract_image_feature(query_image)
                    st.session_state.current_query = query_features
                    st.session_state.current_query_type = "image"
                    query_submitted = True
    
    else:  # Text Query
        text_query = st.sidebar.text_input(
            "Enter text query",
            placeholder="e.g., 'cute anime girl with blue hair'"
        )
        
        if st.sidebar.button("Search", type="primary") and text_query:
            with st.spinner("Extracting features from text query..."):
                query_features = feature_extractor.extract_text_features(text_query)
                st.session_state.current_query = query_features
                st.session_state.current_query_type = "text"
                st.session_state.current_text_query = text_query
                query_submitted = True
    
    # Perform search
    if query_submitted or st.session_state.current_query is not None:
        if st.session_state.current_query is not None:
            # Reset relevance feedback for new query
            if query_submitted:
                st.session_state.relevant_indices = set()
                st.session_state.non_relevant_indices = set()
                st.session_state.iteration_count = 0
            
            # Perform retrieval
            with st.spinner("Searching..."):
                results = retrieval_engine.search(st.session_state.current_query, k=num_results, rerank=use_rerank)
                st.session_state.current_results = results
                
                # When new search is performed, mark all results as non-relevant initially
                # (they'll be updated when user checks the relevant box)
                if query_submitted:
                    result_indices = {result_idx for result_idx, _ in results}
                    st.session_state.non_relevant_indices = result_indices.copy()
            
            st.header("Search Results")
            st.markdown(f"Found {len(results)} results")

            # Load metadata if not already loaded
            if st.session_state.metadata_dict is None:
                st.session_state.metadata_dict = load_metadata()
            
            # Display results (only show relevance checkboxes if re-ranking is enabled)
            display_results(results, retrieval_engine, st.session_state.metadata_dict, cols_per_row=5, show_relevance_checkboxes=use_rerank)
            
            # Relevance feedback section (only show if re-ranking is enabled)
            if use_rerank:
                st.header("Relevance Feedback")
                st.markdown("""
                **How to use:**
                1. Mark images as relevant (✓) - unselected images are automatically considered irrelevant
                2. Click "Refine Search" to improve results using Rocchio algorithm
                3. Repeat until satisfied with results
                """)
                
                col1, col2, col3 = st.columns([1, 1, 2])
                
                with col1:
                    st.metric("Relevant", len(st.session_state.relevant_indices))
                with col2:
                    st.metric("Not Relevant", len(st.session_state.non_relevant_indices))
                
                if st.button("Refine Search", type="primary"):
                    # Automatically add all non-selected results to non-relevant
                    current_result_indices = {result_idx for result_idx, _ in results}
                    for result_idx in current_result_indices:
                        if result_idx not in st.session_state.relevant_indices:
                            st.session_state.non_relevant_indices.add(result_idx)
                    
                    if len(st.session_state.relevant_indices) > 0 or len(st.session_state.non_relevant_indices) > 0:
                        with st.spinner("Refining search using relevance feedback..."):
                            # Get relevant and non-relevant features
                            relevant_features = []
                            non_relevant_features = []
                            
                            for idx in st.session_state.relevant_indices:
                                _, _ = retrieval_engine.get_image(idx)
                                if idx < len(retrieval_engine.features):
                                    relevant_features.append(retrieval_engine.features[idx])
                            
                            for idx in st.session_state.non_relevant_indices:
                                if idx < len(retrieval_engine.features):
                                    non_relevant_features.append(retrieval_engine.features[idx])
                            
                            # Apply Rocchio algorithm
                            rocchio = RocchioRelevanceFeedback(alpha=1.0, beta=0.75, gamma=0.25)
                            refined_query = rocchio.refine_query(
                                st.session_state.current_query,
                                relevant_features,
                                non_relevant_features
                            )
                            
                            # Update query
                            st.session_state.current_query = refined_query
                            st.session_state.iteration_count += 1
                            
                            # Perform new search
                            results = retrieval_engine.search(refined_query, k=num_results, rerank=use_rerank)
                            st.session_state.current_results = results
                            
                            st.success(f"Search refined! (Iteration {st.session_state.iteration_count})")
                            st.rerun()
                    else:
                        st.warning("Please mark at least one image as relevant before refining.")
            
            if st.button("Reset Query"):
                st.session_state.current_query = None
                st.session_state.current_results = []
                st.session_state.relevant_indices = set()
                st.session_state.non_relevant_indices = set()
                st.session_state.iteration_count = 0
                st.session_state.selected_image_idx = None
                st.rerun()
            
    else:
        st.info("👆 Please upload an image or enter a text query to start searching!")
    
    # Display metadata in sidebar if an image is selected (replaces About section)
    if st.session_state.selected_image_idx is not None:
        display_metadata_sidebar(st.session_state.selected_image_idx, retrieval_engine, st.session_state.metadata_dict)
    else:
        # Show About section only when no metadata is displayed
        st.sidebar.markdown("---")
        st.sidebar.markdown("### About")
        st.sidebar.markdown("""
        This system uses:
        - **CLIP** model for feature extraction
        - **FAISS** for efficient similarity search
        - **Rocchio algorithm** for relevance feedback
        - Dataset: `adi2606/Anime_Characters`
        """)


if __name__ == "__main__":
    main()

