import json
import base64
import re
import io
import csv
import time
from datetime import datetime
from typing import Dict, Any, Optional
from xml.etree import ElementTree as ET
from xml.dom import minidom


class FileConverterTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600

        self.supported_conversions = {
            "data": [("json", "csv"), ("csv", "json"), ("json", "xml"), ("xml", "json"),
                     ("json", "yaml"), ("yaml", "json")],
            "document": [("md", "html"), ("html", "md"), ("md", "txt"), ("txt", "md"),
                         ("html", "txt")],
            "encoding": [("text", "base64"), ("base64", "text"), ("text", "hex"), ("hex", "text")],
            "image": [("png", "jpg"), ("jpg", "png"), ("svg", "png"), ("bmp", "png")],
            "compress": [("zip", "folder"), ("folder", "zip"), ("gzip", "file")]
        }

    def _json_to_csv(self, content: str) -> str:
        data = json.loads(content)
        if not isinstance(data, list):
            data = [data]
        if not data:
            return ""
        output = io.StringIO()
        fieldnames = list(data[0].keys())
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for row in data:
            writer.writerow(row)
        return output.getvalue()

    def _csv_to_json(self, content: str) -> str:
        reader = csv.DictReader(io.StringIO(content))
        rows = list(reader)
        return json.dumps(rows, ensure_ascii=False, indent=2)

    def _json_to_xml(self, content: str) -> str:
        data = json.loads(content)
        root = ET.Element("root")
        self._dict_to_xml(root, data)
        rough = ET.tostring(root, encoding='unicode')
        return minidom.parseString(rough).toprettyxml(indent="  ")

    def _dict_to_xml(self, parent, data):
        if isinstance(data, dict):
            for key, value in data.items():
                elem = ET.SubElement(parent, key)
                self._dict_to_xml(elem, value)
        elif isinstance(data, list):
            for item in data:
                elem = ET.SubElement(parent, "item")
                self._dict_to_xml(elem, item)
        else:
            parent.text = str(data)

    def _xml_to_json(self, content: str) -> str:
        root = ET.fromstring(content)
        result = self._xml_to_dict(root)
        return json.dumps(result, ensure_ascii=False, indent=2)

    def _xml_to_dict(self, elem):
        result = {}
        for child in elem:
            if len(child) > 0:
                result[child.tag] = self._xml_to_dict(child)
            else:
                result[child.tag] = child.text
        return result

    def _md_to_html(self, content: str) -> str:
        lines = content.split('\n')
        html_lines = []
        in_code_block = False
        in_list = False

        for line in lines:
            if line.strip().startswith('```'):
                if in_code_block:
                    html_lines.append('</code></pre>')
                    in_code_block = False
                else:
                    html_lines.append('<pre><code>')
                    in_code_block = True
                continue

            if in_code_block:
                html_lines.append(line)
                continue

            if re.match(r'^#{1,6}\s', line):
                level = len(line.split()[0])
                text = re.sub(r'^#{1,6}\s+', '', line)
                html_lines.append(f'<h{level}>{text}</h{level}>')
            elif re.match(r'^[-*]\s', line):
                if not in_list:
                    html_lines.append('<ul>')
                    in_list = True
                text = re.sub(r'^[-*]\s+', '', line)
                html_lines.append(f'<li>{text}</li>')
            elif line.strip() == '':
                if in_list:
                    html_lines.append('</ul>')
                    in_list = False
                html_lines.append('')
            else:
                if in_list:
                    html_lines.append('</ul>')
                    in_list = False
                line = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', line)
                line = re.sub(r'\*(.+?)\*', r'<em>\1</em>', line)
                line = re.sub(r'`(.+?)`', r'<code>\1</code>', line)
                line = re.sub(r'\[(.+?)\]\((.+?)\)', r'<a href="\2">\1</a>', line)
                html_lines.append(f'<p>{line}</p>')

        if in_list:
            html_lines.append('</ul>')
        if in_code_block:
            html_lines.append('</code></pre>')

        return '\n'.join(html_lines)

    def _html_to_md(self, content: str) -> str:
        content = re.sub(r'<h1[^>]*>(.+?)</h1>', r'# \1', content)
        content = re.sub(r'<h2[^>]*>(.+?)</h2>', r'## \1', content)
        content = re.sub(r'<h3[^>]*>(.+?)</h3>', r'### \1', content)
        content = re.sub(r'<strong>(.+?)</strong>', r'**\1**', content)
        content = re.sub(r'<em>(.+?)</em>', r'*\1*', content)
        content = re.sub(r'<code>(.+?)</code>', r'`\1`', content)
        content = re.sub(r'<a[^>]*href="(.+?)"[^>]*>(.+?)</a>', r'[\2](\1)', content)
        content = re.sub(r'<li>(.+?)</li>', r'- \1', content)
        content = re.sub(r'<[^>]+>', '', content)
        return content.strip()

    def _md_to_txt(self, content: str) -> str:
        content = re.sub(r'^#{1,6}\s+', '', content, flags=re.MULTILINE)
        content = re.sub(r'\*\*(.+?)\*\*', r'\1', content)
        content = re.sub(r'\*(.+?)\*', r'\1', content)
        content = re.sub(r'`(.+?)`', r'\1', content)
        content = re.sub(r'\[(.+?)\]\((.+?)\)', r'\1', content)
        content = re.sub(r'^[-*]\s+', '', content, flags=re.MULTILINE)
        return content.strip()

    def _text_to_base64(self, content: str) -> str:
        return base64.b64encode(content.encode('utf-8')).decode('ascii')

    def _base64_to_text(self, content: str) -> str:
        return base64.b64decode(content.encode('ascii')).decode('utf-8')

    def _text_to_hex(self, content: str) -> str:
        return content.encode('utf-8').hex()

    def _hex_to_text(self, content: str) -> str:
        return bytes.fromhex(content).decode('utf-8')

    def convert(self, convert_type: str, source_format: str, target_format: str,
                content: Optional[str] = None, options: Optional[Dict] = None) -> Dict[str, Any]:
        if convert_type not in self.supported_conversions:
            return {"success": False, "error": f"不支持的转换类型: {convert_type}", "timestamp": datetime.now().isoformat()}

        supported = self.supported_conversions[convert_type]
        if (source_format, target_format) not in supported:
            return {"success": False, "error": f"不支持的格式转换: {source_format} -> {target_format}", "timestamp": datetime.now().isoformat()}

        if content is None:
            return {"success": False, "error": "文件内容不能为空", "timestamp": datetime.now().isoformat()}

        cache_key = f"{convert_type}_{source_format}_{target_format}_{hash(content)}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            converted = ""
            if convert_type == "data":
                if source_format == "json" and target_format == "csv":
                    converted = self._json_to_csv(content)
                elif source_format == "csv" and target_format == "json":
                    converted = self._csv_to_json(content)
                elif source_format == "json" and target_format == "xml":
                    converted = self._json_to_xml(content)
                elif source_format == "xml" and target_format == "json":
                    converted = self._xml_to_json(content)
            elif convert_type == "document":
                if source_format == "md" and target_format == "html":
                    converted = self._md_to_html(content)
                elif source_format == "html" and target_format == "md":
                    converted = self._html_to_md(content)
                elif source_format == "md" and target_format == "txt":
                    converted = self._md_to_txt(content)
            elif convert_type == "encoding":
                if source_format == "text" and target_format == "base64":
                    converted = self._text_to_base64(content)
                elif source_format == "base64" and target_format == "text":
                    converted = self._base64_to_text(content)
                elif source_format == "text" and target_format == "hex":
                    converted = self._text_to_hex(content)
                elif source_format == "hex" and target_format == "text":
                    converted = self._hex_to_text(content)

            result = {"success": True,
                      "data": {"converted_content": converted, "source_format": source_format,
                               "target_format": target_format, "content_length": len(converted)},
                      "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = FileConverterTool()

    print("=== JSON转CSV ===")
    result = tool.convert(convert_type="data", source_format="json", target_format="csv",
                          content='[{"name":"张三","age":28},{"name":"李四","age":35}]')
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== Markdown转HTML ===")
    result = tool.convert(convert_type="document", source_format="md", target_format="html",
                          content="# 标题\n**加粗**内容\n- 列表项1\n- 列表项2")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== Base64编码 ===")
    result = tool.convert(convert_type="encoding", source_format="text", target_format="base64",
                          content="Hello World")
    print(json.dumps(result, ensure_ascii=False, indent=2))