"""Enhanced Segmentation with DTW Pattern Discovery (Optional Module)

增强版切割：集成 DTW 模式发现作为可选模块
保留原有静音切割作为回退方案
"""
import os
import sys
import argparse
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import json
from tqdm import tqdm
import warnings

# 添加路径
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from scripts.dtw_pattern_discovery import DTWPatternDiscovery
    DTW_AVAILABLE = True
except ImportError:
    DTW_AVAILABLE = False
    print("Warning: DTW module not available, using fallback segmentation only")

warnings.filterwarnings("ignore")


class EnhancedSegmenter:
    """增强版切割器：集成 DTW 和传统方法"""
    
    def __init__(self, 
                 use_dtw: bool = False,
                 sr: int = 16000):
        """初始化
        
        Args:
            use_dtw: 是否启用 DTW 模式发现
            sr: 采样率
        """
        self.use_dtw = use_dtw and DTW_AVAILABLE
        self.sr = sr
        
        if self.use_dtw:
            self.dtw_discoverer = DTWPatternDiscovery(
                similarity_threshold=0.7,
                min_pattern_length_ms=300,  # Increased from 100
                max_pattern_length_ms=2000, # Increased from 500
                sr=sr
            )
            print("✓ DTW pattern discovery enabled")
        else:
            self.dtw_discoverer = None
            if use_dtw and not DTW_AVAILABLE:
                print("⚠ DTW requested but not available, using fallback")
    
    def segment_silence_based(self,
                             audio: np.ndarray,
                             top_db: int = 30,
                             min_len_ms: int = 100,
                             max_len_ms: int = 2000) -> list:
        """传统静音切割（回退方案）"""
        intervals = librosa.effects.split(audio, top_db=top_db)
        
        segments = []
        min_len = int(min_len_ms * self.sr / 1000)
        max_len = int(max_len_ms * self.sr / 1000)
        
        for start, end in intervals:
            duration = end - start
            
            if duration < min_len:
                continue
            
            if duration > max_len:
                # 警告但保留
                pass
            
            segments.append({
                'start': int(start),
                'end': int(end),
                'method': 'silence_based',
                'duration_ms': float(duration / self.sr * 1000)
            })
        
        return segments
    
    def segment_with_dtw(self,
                        audio: np.ndarray,
                        min_occurrences: int = 3) -> list:
        """使用 DTW 模式发现切割"""
        if not self.use_dtw:
            return []
        
        # 发现重复模式
        patterns = self.dtw_discoverer.find_repeated_patterns(
            audio,
            min_occurrences=min_occurrences
        )
        
        if not patterns:
            return []
        
        # 使用模式切割
        dtw_segments = self.dtw_discoverer.segment_by_dtw_patterns(audio, patterns)
        
        # 转换格式
        segments = []
        for start, end, pattern_id in dtw_segments:
            segments.append({
                'start': int(start),
                'end': int(end),
                'method': 'dtw_pattern',
                'pattern_id': int(pattern_id),
                'duration_ms': float((end - start) / self.sr * 1000)
            })
        
        return segments
    
    def segment_hybrid(self,
                      audio: np.ndarray,
                      top_db: int = 30,
                      min_len_ms: int = 100,
                      max_len_ms: int = 2000) -> list:
        """混合切割：DTW + 静音回退
        
        先尝试 DTW，如果找不到足够的模式，使用静音切割
        """
        segments = []
        
        # 1. 尝试 DTW
        if self.use_dtw:
            dtw_segments = self.segment_with_dtw(audio, min_occurrences=2)
            
            if dtw_segments and len(dtw_segments) >= 5:
                print(f"  ✓ DTW: Found {len(dtw_segments)} pattern-based segments")
                segments.extend(dtw_segments)
        
        # 2. 静音切割（填补空白或作为回退）
        silence_segments = self.segment_silence_based(
            audio, top_db, min_len_ms, max_len_ms
        )
        
        if not segments:
            # DTW 无结果，使用静音切割
            print(f"  → Fallback: Using {len(silence_segments)} silence-based segments")
            return silence_segments
        
        # 合并两种方法的结果
        # 找到 DTW 未覆盖的区域，用静音切割补充
        covered_regions = set()
        for seg in segments:
            for i in range(seg['start'], seg['end']):
                covered_regions.add(i)
        
        for seg in silence_segments:
            # 检查是否与已有片段重叠
            overlap = any(i in covered_regions for i in range(seg['start'], seg['end']))
            
            if not overlap:
                segments.append(seg)
        
        # 按起始位置排序
        segments.sort(key=lambda x: x['start'])
        
        print(f"  ✓ Hybrid: {len(segments)} segments total")
        return segments


def process_file_with_options(
    audio_path: str,
    output_dir: str,
    use_dtw: bool = False,
    granularity: str = 'meso',
    save_audio: bool = True
) -> dict:
    """处理单个文件（可选 DTW）
    
    Args:
        audio_path: 音频路径
        output_dir: 输出目录
        use_dtw: 是否使用 DTW
        granularity: 颗粒度标签
        save_audio: 是否保存音频
        
    Returns:
        元数据
    """
    # 加载音频
    audio, sr = librosa.load(audio_path, sr=16000)
    
    # 初始化切割器
    segmenter = EnhancedSegmenter(use_dtw=use_dtw, sr=sr)
    
    # 执行切割
    segments = segmenter.segment_hybrid(audio)
    
    if not segments:
        print(f"  ⚠ No segments found in {audio_path}")
        return None
    
    # 保存结果
    filename_base = Path(audio_path).stem
    output_subdir = Path(output_dir) / granularity / filename_base
    output_subdir.mkdir(parents=True, exist_ok=True)
    
    metadata = {
        'source_file': audio_path,
        'granularity': granularity,
        'use_dtw': use_dtw,
        'segments': []
    }
    
    for i, seg in enumerate(segments):
        seg_audio = audio[seg['start']:seg['end']]
        
        # 保存音频
        if save_audio:
            output_path = output_subdir / f"{filename_base}_{i:04d}.wav"
            sf.write(output_path, seg_audio, sr)
            file_path = str(output_path)
        else:
            file_path = None
        
        # 元数据
        metadata['segments'].append({
            'id': f"{filename_base}_{i:04d}",
            'start_sample': seg['start'],
            'end_sample': seg['end'],
            'duration_ms': seg['duration_ms'],
            'method': seg['method'],
            'pattern_id': seg.get('pattern_id'),
            'granularity': granularity,
            'file_path': file_path,
        })
    
    return metadata


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Enhanced segmentation with optional DTW')
    parser.add_argument('input_dir', type=str, help='Input directory with audio files')
    parser.add_argument('output_dir', type=str, help='Output directory')
    parser.add_argument('--use-dtw', action='store_true', 
                       help='Enable DTW pattern discovery')
    parser.add_argument('--granularity', type=str, default='meso',
                       choices=['micro', 'meso', 'macro'],
                       help='Segmentation granularity')
    parser.add_argument('--db-output', type=str, default=None,
                       help='Database output path (default: output_dir/database.json)')
    
    args = parser.parse_args()
    
    # 查找音频文件
    audio_files = []
    for ext in ['*.wav', '*.mp3', '*.flac']:
        audio_files.extend(Path(args.input_dir).glob(ext))
    
    print(f"Found {len(audio_files)} audio files")
    print(f"DTW enabled: {args.use_dtw}")
    print(f"Granularity: {args.granularity}")
    print()
    
    # 处理
    all_metadata = []
    
    for audio_file in tqdm(audio_files, desc="Processing"):
        try:
            metadata = process_file_with_options(
                str(audio_file),
                args.output_dir,
                use_dtw=args.use_dtw,
                granularity=args.granularity,
                save_audio=True
            )
            
            if metadata:
                all_metadata.append(metadata)
        except Exception as e:
            print(f"\n✗ Error processing {audio_file}: {e}")
    
    # 保存数据库
    db_path = args.db_output or os.path.join(
        args.output_dir, 
        f'morpheme_database_{args.granularity}{"_dtw" if args.use_dtw else ""}.json'
    )
    
    with open(db_path, 'w', encoding='utf-8') as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)
    
    # 统计
    total_segments = sum(len(m['segments']) for m in all_metadata)
    dtw_segments = sum(
        1 for m in all_metadata 
        for s in m['segments'] 
        if s['method'] == 'dtw_pattern'
    )
    
    print(f"\n{'='*60}")
    print("✓ Processing completed!")
    print(f"{'='*60}")
    print(f"Files processed: {len(all_metadata)}")
    print(f"Total segments: {total_segments}")
    if args.use_dtw:
        print(f"  DTW-based: {dtw_segments}")
        print(f"  Silence-based: {total_segments - dtw_segments}")
    print(f"Database: {db_path}")


if __name__ == '__main__':
    main()
