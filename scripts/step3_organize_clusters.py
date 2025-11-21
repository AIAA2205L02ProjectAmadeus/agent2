import json
import os
import shutil
from tqdm import tqdm

# Configuration
INPUT_JSON = "/data/home/sim6g/hajimi/agent2/morpheme_library/morpheme_database_clustered.json"
OUTPUT_DIR = "/data/home/sim6g/hajimi/agent2/morpheme_library/categorized"

def main():
    if not os.path.exists(INPUT_JSON):
        print(f"Input file not found: {INPUT_JSON}")
        return

    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        morphemes = json.load(f)
    
    print(f"Loaded {len(morphemes)} morphemes.")
    
    # Clean output directory if it exists
    if os.path.exists(OUTPUT_DIR):
        print(f"Cleaning output directory: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Organizing files into cluster folders...")
    for morph in tqdm(morphemes):
        cluster_id = morph.get('cluster_id')
        if cluster_id is None:
            continue
            
        # Create cluster folder
        cluster_folder = os.path.join(OUTPUT_DIR, f"cluster_{cluster_id:03d}")
        os.makedirs(cluster_folder, exist_ok=True)
        
        # Source and Destination
        src_path = morph['file_path']
        filename = os.path.basename(src_path)
        dst_path = os.path.join(cluster_folder, filename)
        
        try:
            # Copy file (symlink might be better to save space, but copy is safer for portability)
            # Let's use copy for now.
            shutil.copy2(src_path, dst_path)
        except Exception as e:
            print(f"Error copying {src_path}: {e}")

    print(f"Finished organizing {len(morphemes)} files into {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
