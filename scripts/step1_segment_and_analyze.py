import os
import glob
import json
import numpy as np
import librosa
import soundfile as sf
import parselmouth
from parselmouth.praat import call
from tqdm import tqdm
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Configuration
INPUT_DIR = "/data/home/sim6g/hajimi/audio_sep/separated_audio/vocals"
OUTPUT_DIR = "/data/home/sim6g/hajimi/agent2/morpheme_library/raw_morphemes"
DB_FILE = "/data/home/sim6g/hajimi/agent2/morpheme_library/morpheme_database_raw.json"

# Segmentation Parameters
TOP_DB = 30  # Silence threshold
MIN_LEN_MS = 200  # Minimum segment length in ms (Increased to avoid too short fragments)
MAX_LEN_MS = 3000 # Maximum segment length in ms (Increased to keep phrases intact)

# Stability Parameters
STABILITY_WINDOW_MS = 100
PITCH_STABILITY_THRESHOLD_SEMITONES = 0.5

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def analyze_stability_praat(wav_path):
    """
    Analyzes pitch stability using Praat (Parselmouth).
    Returns: (is_stable, stable_start_s, stable_end_s)
    """
    try:
        sound = parselmouth.Sound(wav_path)
        pitch = sound.to_pitch()
        pitch_values = pitch.selected_array['frequency']
        pitch_times = pitch.xs()
        
        # Filter out 0 (unvoiced)
        voiced_indices = pitch_values > 0
        if np.sum(voiced_indices) == 0:
            return False, 0.0, 0.0
            
        voiced_pitch = pitch_values[voiced_indices]
        voiced_times = pitch_times[voiced_indices]
        
        if len(voiced_pitch) < 2:
            return False, 0.0, 0.0

        # Convert to semitones relative to mean
        # Avoid log(0)
        ref_freq = np.mean(voiced_pitch)
        if ref_freq == 0: return False, 0.0, 0.0
        
        semitones = 12 * np.log2(voiced_pitch / ref_freq)
        
        # Sliding window analysis
        dt = voiced_times[1] - voiced_times[0] if len(voiced_times) > 1 else 0.01
        window_size = int(STABILITY_WINDOW_MS / 1000 / dt)
        
        if window_size < 2:
            window_size = 2
            
        best_stability = float('inf')
        stable_region = (0.0, 0.0)
        found_stable = False
        
        # Iterate through windows
        for i in range(len(semitones) - window_size):
            window = semitones[i : i + window_size]
            # Range of pitch in this window
            pitch_range = np.max(window) - np.min(window)
            
            if pitch_range < PITCH_STABILITY_THRESHOLD_SEMITONES:
                found_stable = True
                start_t = voiced_times[i]
                end_t = voiced_times[i + window_size]
                
                # We want the longest stable region, or just the first good one?
                # Let's find the "most stable" (smallest range) or longest.
                # For now, let's just mark it found and extend if possible.
                # Simple approach: Return the first valid stable core found, 
                # or maybe the one with minimum variance.
                
                if pitch_range < best_stability:
                    best_stability = pitch_range
                    stable_region = (start_t, end_t)
        
        return found_stable, stable_region[0], stable_region[1]

    except Exception as e:
        print(f"Error in stability analysis for {wav_path}: {e}")
        return False, 0.0, 0.0

def process_files():
    ensure_dir(OUTPUT_DIR)
    
    input_files = glob.glob(os.path.join(INPUT_DIR, "*.wav"))
    print(f"Found {len(input_files)} input files.")
    
    database = []
    morpheme_id_counter = 0
    
    for file_path in tqdm(input_files, desc="Processing Files"):
        try:
            y, sr = librosa.load(file_path, sr=44100)
            
            # 1. Segmentation (Silence based)
            # Split into non-silent chunks
            intervals = librosa.effects.split(y, top_db=TOP_DB)
            
            for start_idx, end_idx in intervals:
                segment = y[start_idx:end_idx]
                duration_ms = (len(segment) / sr) * 1000
                
                # Filter by length
                if duration_ms < MIN_LEN_MS:
                    continue
                
                # If segment is too long, we might want to split it further or just take it.
                # For "Hajimi" style, short phrases are expected. 
                # If > MAX_LEN_MS, maybe skip or split? Let's keep it for now but warn.
                
                # Save segment
                morpheme_id = f"morph_{morpheme_id_counter:05d}"
                out_filename = f"{morpheme_id}.wav"
                out_path = os.path.join(OUTPUT_DIR, out_filename)
                
                sf.write(out_path, segment, sr)
                
                # 2. Stability Analysis
                is_stable, stable_start, stable_end = analyze_stability_praat(out_path)
                
                # 3. Basic Features
                rms = float(np.sqrt(np.mean(segment**2)))
                spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=segment, sr=sr)))
                
                entry = {
                    "id": morpheme_id,
                    "file_path": out_path,
                    "source_file": os.path.basename(file_path),
                    "duration_s": duration_ms / 1000.0,
                    "rms": rms,
                    "spectral_centroid": spectral_centroid,
                    "is_stable": is_stable,
                    "stable_core_start": stable_start,
                    "stable_core_end": stable_end
                }
                
                database.append(entry)
                morpheme_id_counter += 1
                
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue

    # Save Database
    with open(DB_FILE, 'w', encoding='utf-8') as f:
        json.dump(database, f, indent=2, ensure_ascii=False)
    
    print(f"Processed {len(database)} morphemes.")

if __name__ == "__main__":
    process_files()
