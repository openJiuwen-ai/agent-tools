import json
import time
import re
from datetime import datetime
from typing import Dict, Any, Optional


class QRCodeTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600

        self.error_correction_levels = {"L": 7, "M": 15, "Q": 25, "H": 30}
        self.version_sizes = {1: 21, 2: 25, 3: 29, 4: 33, 5: 37,
                              6: 41, 7: 45, 8: 49, 9: 53, 10: 57}

    def _estimate_version(self, content: str, error_correction: str) -> int:
        length = len(content)
        ec_capacity = self.error_correction_levels.get(error_correction, 15)
        if length <= 17:
            return 1
        elif length <= 32:
            return 2
        elif length <= 53:
            return 3
        elif length <= 78:
            return 4
        elif length <= 106:
            return 5
        elif length <= 134:
            return 6
        else:
            return min(10, max(1, length // 20))

    def _generate_qr(self, content: str, options: Optional[Dict] = None) -> Dict:
        if options is None:
            options = {}

        error_correction = options.get("error_correction", "M")
        size = options.get("size", 256)
        color = options.get("color", "#000000")
        background = options.get("background", "#FFFFFF")
        margin = options.get("margin", 4)

        version = self._estimate_version(content, error_correction)
        matrix_size = self.version_sizes.get(version, 21)
        ec_percent = self.error_correction_levels.get(error_correction, 15)

        matrix = self._build_mock_matrix(matrix_size)

        return {
            "qr_content": content,
            "version": version,
            "matrix_size": matrix_size,
            "error_correction": error_correction,
            "ec_capacity_percent": ec_percent,
            "pixel_size": size,
            "color": color,
            "background": background,
            "margin": margin,
            "matrix_preview": self._matrix_to_ascii(matrix),
            "content_length": len(content),
            "content_type": self._detect_content_type(content),
            "summary": f"生成版本{version}二维码, 矩阵{matrix_size}x{matrix_size}, 纠错等级{error_correction}"
        }

    def _build_mock_matrix(self, size: int) -> list:
        import random
        random.seed(size)
        matrix = [[0] * size for _ in range(size)]

        for i in range(7):
            for j in range(7):
                if i == 0 or i == 6 or j == 0 or j == 6 or (i == 2 and 2 <= j <= 4) or (j == 2 and 2 <= i <= 4):
                    matrix[i][j] = 1
                    matrix[size-1-i][j] = 1
                    matrix[i][size-1-j] = 1

        for i in range(8, size - 8):
            for j in range(8, size - 8):
                matrix[i][j] = random.choice([0, 1])

        return matrix

    def _matrix_to_ascii(self, matrix: list) -> str:
        preview_size = min(15, len(matrix))
        lines = []
        for i in range(preview_size):
            line = ""
            for j in range(preview_size):
                line += "██" if matrix[i][j] else "  "
            lines.append(line)
        return "\n".join(lines)

    def _detect_content_type(self, content: str) -> str:
        if re.match(r'^https?://', content):
            return "url"
        elif re.match(r'^mailto:', content):
            return "email"
        elif re.match(r'^tel:', content):
            return "phone"
        elif re.match(r'^WIFI:', content):
            return "wifi"
        elif re.match(r'^BEGIN:VCARD', content):
            return "vcard"
        elif re.match(r'^\d+$', content):
            return "numeric"
        else:
            return "text"

    def _generate_vcard(self, content: str) -> Dict:
        parts = content.split(';')
        name = parts[0] if len(parts) > 0 else ""
        phone = parts[1] if len(parts) > 1 else ""
        email = parts[2] if len(parts) > 2 else ""

        vcard = f"BEGIN:VCARD\nVERSION:3.0\nFN:{name}\nTEL:{phone}\nEMAIL:{email}\nEND:VCARD"

        qr_data = self._generate_qr(vcard)
        qr_data["vcard"] = {"name": name, "phone": phone, "email": email}
        qr_data["summary"] = f"生成{name}的名片二维码"
        return qr_data

    def _generate_wifi(self, content: str) -> Dict:
        parts = content.split(';')
        ssid = parts[0] if len(parts) > 0 else ""
        password = parts[1] if len(parts) > 1 else ""
        security = parts[2] if len(parts) > 2 else "WPA"

        wifi_str = f"WIFI:T:{security};S:{ssid};P:{password};;"

        qr_data = self._generate_qr(wifi_str)
        qr_data["wifi"] = {"ssid": ssid, "password": password, "security": security}
        qr_data["summary"] = f"生成WiFi({ssid})连接二维码"
        return qr_data

    def _batch_generate(self, content: str, options: Optional[Dict] = None) -> Dict:
        items = content.split('|')
        results = []
        for i, item in enumerate(items):
            item = item.strip()
            if item:
                qr = self._generate_qr(item, options)
                qr["batch_index"] = i
                results.append(qr)

        return {"batch_count": len(results), "results": results,
                "summary": f"批量生成{len(results)}个二维码"}

    def _parse_qr(self, content: str) -> Dict:
        content_type = self._detect_content_type(content)
        parsed = {"raw_content": content, "content_type": content_type}

        if content_type == "url":
            parsed["url"] = content
            domain = re.search(r'https?://([^/]+)', content)
            if domain:
                parsed["domain"] = domain.group(1)
        elif content_type == "wifi":
            ssid_match = re.search(r'S:([^;]+)', content)
            pass_match = re.search(r'P:([^;]+)', content)
            sec_match = re.search(r'T:([^;]+)', content)
            parsed["ssid"] = ssid_match.group(1) if ssid_match else ""
            parsed["password"] = pass_match.group(1) if pass_match else ""
            parsed["security"] = sec_match.group(1) if sec_match else ""
        elif content_type == "vcard":
            name_match = re.search(r'FN:([^\n]+)', content)
            tel_match = re.search(r'TEL:([^\n]+)', content)
            email_match = re.search(r'EMAIL:([^\n]+)', content)
            parsed["name"] = name_match.group(1) if name_match else ""
            parsed["phone"] = tel_match.group(1) if tel_match else ""
            parsed["email"] = email_match.group(1) if email_match else ""

        parsed["summary"] = f"解析二维码内容, 类型: {content_type}"
        return parsed

    def execute(self, qr_type: str, content: str,
                options: Optional[Dict] = None) -> Dict[str, Any]:
        if qr_type not in ["generate", "parse", "batch", "vcard", "wifi"]:
            return {"success": False, "error": f"不支持的操作类型: {qr_type}", "timestamp": datetime.now().isoformat()}

        if not content:
            return {"success": False, "error": "内容不能为空", "timestamp": datetime.now().isoformat()}

        cache_key = f"{qr_type}_{hash(content)}_{json.dumps(options)}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if qr_type == "generate":
                data = self._generate_qr(content, options)
            elif qr_type == "parse":
                data = self._parse_qr(content)
            elif qr_type == "batch":
                data = self._batch_generate(content, options)
            elif qr_type == "vcard":
                data = self._generate_vcard(content)
            else:
                data = self._generate_wifi(content)

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = QRCodeTool()

    print("=== 生成URL二维码 ===")
    result = tool.execute(qr_type="generate", content="https://example.com")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 生成vCard二维码 ===")
    result = tool.execute(qr_type="vcard", content="张三;13800138000;zhangsan@example.com")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 生成WiFi二维码 ===")
    result = tool.execute(qr_type="wifi", content="MyWiFi;password123;WPA")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 批量生成 ===")
    result = tool.execute(qr_type="batch", content="https://a.com|https://b.com|https://c.com")
    print(json.dumps(result, ensure_ascii=False, indent=2))