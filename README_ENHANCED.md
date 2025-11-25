# Agent2 - Enhanced Morpheme Discovery & Segmentation

Agent2 负责从音频中发现和切割语素单元，现已增强支持：
- DTW 模式发现
- 多级颗粒度切割（Micro/Meso/Macro）

## 功能特性

### B3: ASR 语义切割 (Machine Learning)
- **技术**: 使用 `Wav2Vec2-CTC` 模型进行自动语音识别
- **优势**: 基于语言学边界（词/短语）而非简单的静音/能量
- **效果**: 确保 "Hajimi" 等词汇不被切碎，消除“古神低语”感
- **输出**: 带有文本标签的语义级语素 (`granularity: "semantic"`)

### B1: DTW 模式发现
- 滑动窗口 DTW 搜索
- 重复模式自动发现
- 可选模块：`--use-dtw` 启用

### B2: 多级颗粒度
- **Micro (50-100ms)**: Onset 基础切割，适用于快速音符
- **Meso (200-500ms)**: 静音切割（主库），现有方案
- **Macro (1s+)**: 乐句/短句切割，适用于长音
- 数据库支持 `granularity` 字段检索

## 目录结构

```
agent2/
├── scripts/
│   ├── step1_segment_and_analyze.py      # 原始切割脚本
│   ├── segment_with_asr.py               # [NEW] ASR 语义切割
│   ├── segment_with_dtw.py               # DTW 增强切割
│   ├── dtw_pattern_discovery.py          # DTW 模式发现模块
│   └── granularity/
│       └── multi_granularity_segmentation.py  # 多级颗粒度切割
├── dtw_patterns/                          # DTW 模式库
├── morpheme_library/
│   ├── raw_morphemes/                     # 原始切割结果
│   ├── asr_morphemes/                     # [NEW] ASR 切割结果
│   ├── micro/                             # Micro 级语素
│   ├── meso/                              # Meso 级语素（主库）
│   ├── macro/                             # Macro 级语素
│   ├── morpheme_database_raw.json         # 原始数据库
│   └── morpheme_database_multi_granularity.json  # 多级数据库
└── requirements.txt
```

## 使用方法

### 0. ASR 语义切割 (推荐)
```bash
python scripts/segment_with_asr.py
```

### 1. 传统静音切割（原方案）
```bash
python scripts/step1_segment_and_analyze.py
```

### 2. DTW 增强切割
```bash
# 不使用 DTW（回退到静音切割）
python scripts/segment_with_dtw.py /path/to/vocals /path/to/output

# 启用 DTW 模式发现
python scripts/segment_with_dtw.py /path/to/vocals /path/to/output --use-dtw

# 指定颗粒度
python scripts/segment_with_dtw.py /path/to/vocals /path/to/output --use-dtw --granularity meso
```

### 3. 多级颗粒度切割
```bash
python scripts/granularity/multi_granularity_segmentation.py /path/to/vocals /path/to/output
```

生成三个层级的语素库：
- `output/micro/` - 50-100ms 片段
- `output/meso/` - 200-500ms 片段（主库）
- `output/macro/` - 1s+ 片段

### 4. DTW 模式发现（独立使用）
```bash
python scripts/dtw_pattern_discovery.py /path/to/audio.wav
```

## 数据库格式

### 多级颗粒度数据库
```json
{
  "source_file": "/path/to/audio.wav",
  "granularities": {
    "micro": {
      "count": 150,
      "segments": [
        {
          "id": "audio_micro_0000",
          "granularity": "micro",
          "start_sample": 0,
          "end_sample": 1600,
          "duration_ms": 100.0,
          "file_path": "/path/to/output/micro/audio/audio_micro_0000.wav"
        }
      ]
    },
    "meso": {...},
    "macro": {...}
  }
}
```

### DTW 增强数据库
```json
{
  "source_file": "/path/to/audio.wav",
  "use_dtw": true,
  "segments": [
    {
      "id": "audio_0000",
      "method": "dtw_pattern",
      "pattern_id": 0,
      "start_sample": 0,
      "end_sample": 8000,
      "duration_ms": 500.0,
      "granularity": "meso"
    }
  ]
}
```

## API 使用

### 按颗粒度检索
```python
import json

# 加载数据库
with open('morpheme_database_multi_granularity.json') as f:
    db = json.load(f)

# 检索特定颗粒度
def get_segments_by_granularity(db, granularity='meso'):
    results = []
    for entry in db:
        if granularity in entry['granularities']:
            results.extend(entry['granularities'][granularity]['segments'])
    return results

# 示例
meso_segments = get_segments_by_granularity(db, 'meso')
print(f"Found {len(meso_segments)} meso-level segments")
```

## 性能对比

| 方法 | 切割数量 | 平均时长 | 优点 | 缺点 |
|------|---------|---------|------|------|
| 静音切割 | 基准 | 200-500ms | 快速、稳定 | 无法识别模式 |
| DTW 模式 | +30% | 100-500ms | 发现重复模式 | 计算密集 |
| Micro | 3x | 50-100ms | 细粒度 | 片段多 |
| Macro | 0.2x | 1-5s | 乐句完整 | 片段少 |

## 依赖项

```bash
pip install -r requirements.txt
```

新增依赖：
- `fastdtw`: DTW 算法
- `scipy`: 信号处理

## 注意事项

1. **DTW 性能**: DTW 计算较慢，建议先在小数据集测试
2. **颗粒度选择**: 
   - Micro: 适合快速旋律、鼓点
   - Meso: 通用主库，平衡
   - Macro: 适合乐句级合成
3. **混合策略**: 可同时使用多个颗粒度，在合成时根据需求选择
4. **回退机制**: DTW 失败时自动回退到静音切割

## 未来改进

- [ ] GPU 加速 DTW 计算
- [ ] 在线增量学习新模式
- [ ] 音高感知的颗粒度自适应
- [ ] 跨文件模式匹配

## 相关文档

- `AGENT8_ANALYSIS.md` - Agent8 必要性分析
- `IMPLEMENTATION_PLAN.md` - Agent7 实施计划
