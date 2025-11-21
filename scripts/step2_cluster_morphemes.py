import json
import os
import numpy as np
import librosa
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm
import soundfile as sf

# Configuration
INPUT_JSON = "/data/home/sim6g/hajimi/agent2/morpheme_library/morpheme_database_raw.json"
OUTPUT_JSON = "/data/home/sim6g/hajimi/agent2/morpheme_library/morpheme_database_clustered.json"
PLOT_PATH = "/data/home/sim6g/hajimi/agent2/morpheme_library/clusters_visualization.png"
N_CLUSTERS = 100  # Initial guess for number of phoneme-like clusters
SAMPLE_RATE = 22050
N_MFCC = 20

def load_and_extract_features(morpheme_list):
    features = []
    valid_indices = []
    
    print("Extracting features...")
    for i, morph in enumerate(tqdm(morpheme_list)):
        file_path = morph['file_path']
        try:
            # Load audio
            y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
            
            if len(y) < 512: # Skip extremely short clips
                continue
                
            # Extract MFCCs
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
            
            # Compute statistics (Mean and Std) to get a fixed-size vector
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            
            # Also add spectral centroid mean/std
            cent = librosa.feature.spectral_centroid(y=y, sr=sr)
            cent_mean = np.mean(cent)
            cent_std = np.std(cent)
            
            # Concatenate features
            feature_vector = np.concatenate([mfcc_mean, mfcc_std, [cent_mean, cent_std]])
            
            features.append(feature_vector)
            valid_indices.append(i)
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
            
    return np.array(features), valid_indices

def main():
    # 1. Load Data
    if not os.path.exists(INPUT_JSON):
        print(f"Input file not found: {INPUT_JSON}")
        return

    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        morphemes = json.load(f)
    
    print(f"Loaded {len(morphemes)} morphemes.")
    
    # 2. Extract Features
    X, valid_indices = load_and_extract_features(morphemes)
    print(f"Extracted features shape: {X.shape}")
    
    # 3. Preprocessing
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 4. Clustering
    print(f"Clustering into {N_CLUSTERS} clusters...")
    kmeans = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=42, batch_size=256)
    labels = kmeans.fit_predict(X_scaled)
    
    # 5. Update Database
    clustered_morphemes = []
    for idx, label in zip(valid_indices, labels):
        morph = morphemes[idx]
        morph['cluster_id'] = int(label)
        clustered_morphemes.append(morph)
        
    # Save updated JSON
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(clustered_morphemes, f, indent=2, ensure_ascii=False)
    print(f"Saved clustered database to {OUTPUT_JSON}")
    
    # 6. Visualization (TSNE)
    print("Generating visualization (TSNE)... this might take a moment.")
    # Use a subset if too large for TSNE speed
    if len(X_scaled) > 5000:
        indices = np.random.choice(len(X_scaled), 5000, replace=False)
        X_vis = X_scaled[indices]
        labels_vis = labels[indices]
    else:
        X_vis = X_scaled
        labels_vis = labels
        
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X_vis)
    
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=labels_vis, cmap='tab20', alpha=0.6, s=10)
    plt.colorbar(scatter, label='Cluster ID')
    plt.title(f'Morpheme Clusters (t-SNE projection) - {N_CLUSTERS} Clusters')
    plt.xlabel('t-SNE dimension 1')
    plt.ylabel('t-SNE dimension 2')
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    print(f"Saved visualization to {PLOT_PATH}")

if __name__ == "__main__":
    main()
