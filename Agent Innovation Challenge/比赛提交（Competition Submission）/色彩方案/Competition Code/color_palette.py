import json
import time
import colorsys
import re
from datetime import datetime
from typing import Dict, Any, Optional, List


class ColorPaletteTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600

    def _hex_to_rgb(self, hex_color: str) -> tuple:
        hex_color = hex_color.lstrip('#')
        if len(hex_color) == 3:
            hex_color = ''.join([c * 2 for c in hex_color])
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return (r, g, b)

    def _rgb_to_hex(self, r: int, g: int, b: int) -> str:
        r = max(0, min(255, int(r)))
        g = max(0, min(255, int(g)))
        b = max(0, min(255, int(b)))
        return f"#{r:02X}{g:02X}{b:02X}"

    def _rgb_to_hsl(self, r: int, g: int, b: int) -> tuple:
        h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
        return (round(h * 360, 1), round(s * 100, 1), round(l * 100, 1))

    def _hsl_to_rgb(self, h: float, s: float, l: float) -> tuple:
        r, g, b = colorsys.hls_to_rgb(h / 360, l / 100, s / 100)
        return (round(r * 255), round(g * 255), round(b * 255))

    def _rgb_to_hsv(self, r: int, g: int, b: int) -> tuple:
        h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        return (round(h * 360, 1), round(s * 100, 1), round(v * 100, 1))

    def _get_luminance(self, r: int, g: int, b: int) -> float:
        def linearize(c):
            c = c / 255
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        return 0.2126 * linearize(r) + 0.7152 * linearize(g) + 0.0722 * linearize(b)

    def _generate_scheme(self, base_color: str, scheme_type: str) -> Dict:
        r, g, b = self._hex_to_rgb(base_color)
        h, s, l = self._rgb_to_hsl(r, g, b)

        schemes = {
            "complementary": [(h, s, l), ((h + 180) % 360, s, l)],
            "analogous": [(h, s, l), ((h + 30) % 360, s, l), ((h - 30) % 360, s, l)],
            "triadic": [(h, s, l), ((h + 120) % 360, s, l), ((h + 240) % 360, s, l)],
            "tetradic": [(h, s, l), ((h + 90) % 360, s, l), ((h + 180) % 360, s, l), ((h + 270) % 360, s, l)],
            "monochromatic": [(h, s, l), (h, s, max(l - 20, 10)), (h, s, min(l + 20, 90)),
                              (h, max(s - 20, 10), l), (h, min(s + 20, 100), l)],
        }

        colors = schemes.get(scheme_type, schemes["complementary"])
        names = {
            "complementary": ["Base", "Complement"],
            "analogous": ["Base", "Analogous+", "Analogous-"],
            "triadic": ["Base", "Triadic1", "Triadic2"],
            "tetradic": ["Base", "Tetradic1", "Tetradic2", "Tetradic3"],
            "monochromatic": ["Base", "Darker", "Lighter", "Less Sat", "More Sat"]
        }

        result_colors = []
        for i, (ch, cs, cl) in enumerate(colors):
            cr, cg, cb = self._hsl_to_rgb(ch, cs, cl)
            hex_val = self._rgb_to_hex(cr, cg, cb)
            name = names.get(scheme_type, ["Color"])[i] if i < len(names.get(scheme_type, [])) else f"Color{i}"
            result_colors.append({
                "hex": hex_val,
                "rgb": f"rgb({cr}, {cg}, {cb})",
                "hsl": f"hsl({round(ch)}, {round(cs)}%, {round(cl)}%)",
                "name": name
            })

        return {"scheme": result_colors, "scheme_type": scheme_type,
                "base_color": base_color, "color_count": len(result_colors),
                "summary": f"生成{scheme_type}配色方案, {len(result_colors)}个颜色"}

    def _convert_format(self, color_value: str, from_format: str, to_format: str) -> Dict:
        if from_format == "hex":
            r, g, b = self._hex_to_rgb(color_value)
        elif from_format == "rgb":
            match = re.match(r'rgb\((\d+),\s*(\d+),\s*(\d+)\)', color_value)
            if not match:
                return {"error": "RGB格式应为 rgb(r, g, b)"}
            r, g, b = int(match.group(1)), int(match.group(2)), int(match.group(3))
        elif from_format == "hsl":
            match = re.match(r'hsl\((\d+),\s*(\d+)%,\s*(\d+)%\)', color_value)
            if not match:
                return {"error": "HSL格式应为 hsl(h, s%, l%)"}
            r, g, b = self._hsl_to_rgb(float(match.group(1)), float(match.group(2)), float(match.group(3)))
        else:
            return {"error": f"不支持的源格式: {from_format}"}

        if to_format == "hex":
            converted = self._rgb_to_hex(r, g, b)
        elif to_format == "rgb":
            converted = f"rgb({r}, {g}, {b})"
        elif to_format == "hsl":
            h, s, l = self._rgb_to_hsl(r, g, b)
            converted = f"hsl({h}, {s}%, {l}%)"
        elif to_format == "hsv":
            h, s, v = self._rgb_to_hsv(r, g, b)
            converted = f"hsv({h}, {s}%, {v}%)"
        else:
            return {"error": f"不支持的目标格式: {to_format}"}

        return {"original": color_value, "from_format": from_format,
                "converted": converted, "to_format": to_format,
                "rgb_values": {"r": r, "g": g, "b": b},
                "summary": f"{color_value} ({from_format}) → {converted} ({to_format})"}

    def _analyze_contrast(self, foreground: str, background: str) -> Dict:
        fr, fg, fb = self._hex_to_rgb(foreground)
        br, bg, bb = self._hex_to_rgb(background)

        fl = self._get_luminance(fr, fg, fb)
        bl = self._get_luminance(br, bg, bb)

        if fl >= bl:
            contrast_ratio = (fl + 0.05) / (bl + 0.05)
        else:
            contrast_ratio = (bl + 0.05) / (fl + 0.05)

        contrast_ratio = round(contrast_ratio, 2)

        aa_normal = contrast_ratio >= 4.5
        aa_large = contrast_ratio >= 3.0
        aaa_normal = contrast_ratio >= 7.0
        aaa_large = contrast_ratio >= 4.5

        if contrast_ratio >= 7:
            level = "AAA"
        elif contrast_ratio >= 4.5:
            level = "AA"
        elif contrast_ratio >= 3:
            level = "AA (大字体)"
        else:
            level = "不达标"

        return {
            "foreground": foreground, "background": background,
            "contrast_ratio": contrast_ratio,
            "wcag_aa_normal": aa_normal, "wcag_aa_large": aa_large,
            "wcag_aaa_normal": aaa_normal, "wcag_aaa_large": aaa_large,
            "compliance_level": level,
            "recommendation": "对比度达标" if contrast_ratio >= 4.5 else "建议提高对比度至4.5:1以上",
            "summary": f"对比度: {contrast_ratio}:1, WCAG等级: {level}"
        }

    def _extract_colors(self, description: str) -> Dict:
        color_keywords = {
            "红色": "#FF0000", "红": "#FF0000", "red": "#FF0000",
            "蓝色": "#0000FF", "蓝": "#0000FF", "blue": "#0000FF",
            "绿色": "#008000", "绿": "#008000", "green": "#008000",
            "黄色": "#FFFF00", "黄": "#FFFF00", "yellow": "#FFFF00",
            "橙色": "#FFA500", "橙": "#FFA500", "orange": "#FFA500",
            "紫色": "#800080", "紫": "#800080", "purple": "#800080",
            "粉色": "#FFC0CB", "粉": "#FFC0CB", "pink": "#FFC0CB",
            "黑色": "#000000", "黑": "#000000", "black": "#000000",
            "白色": "#FFFFFF", "白": "#FFFFFF", "white": "#FFFFFF",
            "灰色": "#808080", "灰": "#808080", "gray": "#808080", "grey": "#808080",
            "棕色": "#A52A2A", "棕": "#A52A2A", "brown": "#A52A2A",
            "金色": "#FFD700", "金": "#FFD700", "gold": "#FFD700",
            "银色": "#C0C0C0", "银": "#C0C0C0", "silver": "#C0C0C0",
        }

        found_colors = []
        for keyword, hex_val in color_keywords.items():
            if keyword in description.lower():
                r, g, b = self._hex_to_rgb(hex_val)
                found_colors.append({
                    "keyword": keyword, "hex": hex_val,
                    "rgb": f"rgb({r}, {g}, {b})",
                    "hsl": f"hsl({self._rgb_to_hsl(r, g, b)[0]}, {self._rgb_to_hsl(r, g, b)[1]}%, {self._rgb_to_hsl(r, g, b)[2]}%)"
                })

        hex_matches = re.findall(r'#[0-9A-Fa-f]{6}', description)
        for hex_val in hex_matches:
            r, g, b = self._hex_to_rgb(hex_val)
            found_colors.append({
                "keyword": hex_val, "hex": hex_val,
                "rgb": f"rgb({r}, {g}, {b})",
                "hsl": f"hsl({self._rgb_to_hsl(r, g, b)[0]}, {self._rgb_to_hsl(r, g, b)[1]}%, {self._rgb_to_hsl(r, g, b)[2]}%)"
            })

        return {"extracted_colors": found_colors, "total": len(found_colors),
                "description": description,
                "summary": f"从描述中提取{len(found_colors)}个颜色"}

    def _generate_gradient(self, color1: str, color2: str, steps: int = 5) -> Dict:
        r1, g1, b1 = self._hex_to_rgb(color1)
        r2, g2, b2 = self._hex_to_rgb(color2)

        gradient = []
        for i in range(steps):
            t = i / (steps - 1) if steps > 1 else 0
            r = round(r1 + (r2 - r1) * t)
            g = round(g1 + (g2 - g1) * t)
            b = round(b1 + (b2 - b1) * t)
            hex_val = self._rgb_to_hex(r, g, b)
            gradient.append({
                "step": i + 1, "hex": hex_val,
                "rgb": f"rgb({r}, {g}, {b})",
                "position": f"{round(t * 100)}%"
            })

        return {"gradient": gradient, "steps": steps,
                "start_color": color1, "end_color": color2,
                "summary": f"生成{steps}步渐变: {color1} → {color2}"}

    def execute(self, action: str, base_color: Optional[str] = None,
                scheme_type: str = "complementary", from_format: str = "hex",
                to_format: str = "rgb", color_value: Optional[str] = None,
                foreground: Optional[str] = None, background: Optional[str] = None) -> Dict[str, Any]:
        if action not in ["generate", "convert", "contrast", "extract", "gradient"]:
            return {"success": False, "error": f"不支持的操作: {action}", "timestamp": datetime.now().isoformat()}

        cache_key = f"{action}_{base_color}_{scheme_type}_{from_format}_{to_format}_{color_value}_{foreground}_{background}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if action == "generate":
                if not base_color:
                    return {"success": False, "error": "generate需要提供base_color", "timestamp": datetime.now().isoformat()}
                data = self._generate_scheme(base_color, scheme_type)
            elif action == "convert":
                if not color_value:
                    return {"success": False, "error": "convert需要提供color_value", "timestamp": datetime.now().isoformat()}
                data = self._convert_format(color_value, from_format, to_format)
            elif action == "contrast":
                if not foreground or not background:
                    return {"success": False, "error": "contrast需要提供foreground和background", "timestamp": datetime.now().isoformat()}
                data = self._analyze_contrast(foreground, background)
            elif action == "extract":
                if not color_value:
                    return {"success": False, "error": "extract需要提供color_value(描述文本)", "timestamp": datetime.now().isoformat()}
                data = self._extract_colors(color_value)
            else:
                if not base_color or not color_value:
                    return {"success": False, "error": "gradient需要提供base_color和color_value(起始和结束色)", "timestamp": datetime.now().isoformat()}
                data = self._generate_gradient(base_color, color_value)

            if "error" in data:
                return {"success": False, "error": data["error"], "timestamp": datetime.now().isoformat()}

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = ColorPaletteTool()

    print("=== 生成互补色配色 ===")
    result = tool.execute(action="generate", base_color="#3366CC", scheme_type="complementary")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 格式转换 ===")
    result = tool.execute(action="convert", color_value="#3366CC", from_format="hex", to_format="hsl")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 对比度分析 ===")
    result = tool.execute(action="contrast", foreground="#FFFFFF", background="#3366CC")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 渐变生成 ===")
    result = tool.execute(action="gradient", base_color="#3366CC", color_value="#FF6600")
    print(json.dumps(result, ensure_ascii=False, indent=2))