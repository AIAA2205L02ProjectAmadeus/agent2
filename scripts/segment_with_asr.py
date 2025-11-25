"""
ASR-based Segmentation for Agent 2
使用 Wav2Vec2 模型进行语义级音频切割，确保语素的语言学完整性。
"""
import os
import json
import torch
import librosa
import soundfile as sf
import numpy as np
import parselmouth
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# Configuration
INPUT_DIR = "/data/home/sim6g/hajimi/audio_sep/separated_audio/vocals"
OUTPUT_DIR = "/data/home/sim6g/hajimi/agent2/morpheme_library/asr_morphemes"
DB_FILE = "/data/home/sim6g/hajimi/agent2/morpheme_library/morpheme_database_asr.json"

# Model Configuration
MODEL_ID = "facebook/wav2vec2-base-960h" # English/Phonetic base
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

class ASRSegmenter:
    def __init__(self):
        print(f"[Init] Loading ASR model: {MODEL_ID} on {DEVICE}...")
        self.processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to(DEVICE)
        self.sr = 16000 # Wav2Vec2 expects 16k

    def segment(self, audio_path):
        """
        使用 ASR 模型获取字符级时间戳并合并为词/短语
        """
        # Load and resample
        audio, _ = librosa.load(audio_path, sr=self.sr)
        
        # Tokenize
        input_values = self.processor(audio, return_tensors="pt", sampling_rate=self.sr).input_values.to(DEVICE)
        
        # Inference
        with torch.no_grad():
            logits = self.model(input_values).logits
        
        # Decode with timestamps
        predicted_ids = torch.argmax(logits, dim=-1)
        outputs = self.processor.decode(predicted_ids[0], output_word_offsets=True)
        
        segments = []
        
        # Strategy: Group by Words (more stable than characters)
        # If words are too short (< 200ms), merge them
        
        if not outputs.word_offsets:
            return []

        current_start = outputs.word_offsets[0]['start_offset'] * self.model.config.inputs_to_logits_ratio / self.sr
        current_end = outputs.word_offsets[0]['end_offset'] * self.model.config.inputs_to_logits_ratio / self.sr
        current_text = outputs.word_offsets[0]['word']
        
        # Merge logic
        MERGE_THRESHOLD_SEC = 0.3 # Merge words closer than this
        MIN_SEGMENT_SEC = 0.5     # Minimum segment length to keep
        
        for item in outputs.word_offsets[1:]:
            start = item['start_offset'] * self.model.config.inputs_to_logits_ratio / self.sr
            end = item['end_offset'] * self.model.config.inputs_to_logits_ratio / self.sr
            word = item['word']
            
            # If gap is small, merge
            if start - current_end < MERGE_THRESHOLD_SEC:
                current_end = end
                current_text += " " + word
            else:
                # Finalize current segment
                if current_end - current_start >= MIN_SEGMENT_SEC:
                    segments.append({
                        "start": current_start,
                        "end": current_end,
                        "text": current_text
                    })
                
                # Start new
                current_start = start
                current_end = end
                current_text = word
                
        # Add last segment
        if current_end - current_start >= MIN_SEGMENT_SEC:
            segments.append({
                "start": current_start,
                "end": current_end,
                "text": current_text
            })
            
        return segments, audio

def analyze_stability_praat(wav_path):
    """Reuse stability analysis from step1"""
    try:
        sound = parselmouth.Sound(wav_path)
        pitch = sound.to_pitch()
        pitch_values = pitch.selected_array['frequency']
        voiced_indices = pitch_values > 0
        if np.sum(voiced_indices) < 5: return False, 0.0, 0.0
        return True, 0.0, 0.0 # Simplified for ASR script
    except:
        return False, 0.0, 0.0

def main():
    ensure_dir(OUTPUT_DIR)
    segmenter = ASRSegmenter()
    
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.wav')]
    database = []
    
    print(f"[Process] Found {len(files)} source files")
    
    for filename in tqdm(files):
        file_path = os.path.join(INPUT_DIR, filename)
        base_name = os.path.splitext(filename)[0]
        
        try:
            segments, full_audio = segmenter.segment(file_path)
            
            for i, seg in enumerate(segments):
                # Extract audio
                start_sample = int(seg['start'] * 16000)
                end_sample = int(seg['end'] * 16000)
                
                # Add padding (50ms)
                pad = int(0.05 * 16000)
                start_sample = max(0, start_sample - pad)
                end_sample = min(len(full_audio), end_sample + pad)
                
                seg_audio = full_audio[start_sample:end_sample]
                
                # Save
                seg_filename = f"{base_name}_asr_{i:04d}.wav"
                seg_path = os.path.join(OUTPUT_DIR, seg_filename)
                sf.write(seg_path, seg_audio, 16000)
                
                # Metadata
                morpheme_id = f"asr_{base_name}_{i:04d}"
                
                database.append({
                    "id": morpheme_id,
                    "file_path": seg_path,
                    "source_file": filename,
                    "start_time": seg['start'],
                    "end_time": seg['end'],
                    "duration": (end_sample - start_sample) / 16000,
                    "text_content": seg['text'], # The recognized text!
                    "is_stable": True, # Assume ASR segments are valid speech
                    "granularity": "semantic"
                })
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue
            
    # Save DB
    with open(DB_FILE, 'w') as f:
        json.dump(database, f, indent=2)
        
    print(f"[Done] Saved {len(database)} semantic morphemes to {DB_FILE}")

if __name__ == "__main__":
    main()
