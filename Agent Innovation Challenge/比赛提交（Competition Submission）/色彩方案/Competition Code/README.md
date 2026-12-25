# 色彩方案生成Tool

## 简介

色彩方案生成Tool是一个基于Python的Agent工具组件，支持配色方案生成、色彩格式转换、对比度分析和渐变色生成。

## 使用方法

```python
from color_palette import ColorPaletteTool

tool = ColorPaletteTool()

# 生成互补色配色
result = tool.execute(action="generate", base_color="#3366CC", scheme_type="complementary")

# 格式转换
result = tool.execute(action="convert", color_value="#3366CC", from_format="hex", to_format="hsl")

# 对比度分析
result = tool.execute(action="contrast", foreground="#FFFFFF", background="#3366CC")

# 渐变生成
result = tool.execute(action="gradient", base_color="#3366CC", color_value="#FF6600")
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "scheme": [{"hex": "#3366CC", "name": "Base"}, {"hex": "#CC6633", "name": "Complement"}],
    "scheme_type": "complementary"
  },
  "timestamp": "2026-06-01T10:30:00"
}
```