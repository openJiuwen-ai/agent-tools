import json
import re
import time
from datetime import datetime
from typing import Dict, Any, Optional


class TranslationTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600
        self.terminology = {
            "tech": {
                "API": "应用程序接口",
                "gateway": "网关",
                "framework": "框架",
                "deployment": "部署",
                "microservice": "微服务",
                "container": "容器",
                "orchestration": "编排"
            },
            "legal": {
                "contract": "合同",
                "liability": "责任",
                "obligation": "义务",
                "jurisdiction": "管辖权",
                "indemnity": "赔偿"
            },
            "medical": {
                "diagnosis": "诊断",
                "prescription": "处方",
                "symptom": "症状",
                "treatment": "治疗",
                "prognosis": "预后"
            }
        }
        self.lang_detect_patterns = {
            "zh": r'[\u4e00-\u9fff]',
            "ja": r'[\u3040-\u30ff\u4e00-\u9fff]',
            "ko": r'[\uac00-\ud7af]',
            "ru": r'[\u0400-\u04ff]',
            "ar": r'[\u0600-\u06ff]',
            "en": r'[a-zA-Z]',
            "fr": r'[a-zA-Zàâäéèêëïîôöùûüÿç]',
            "de": r'[a-zA-Zäöüß]',
            "es": r'[a-zA-Záéíóúñü]'
        }

    def _detect_language(self, text: str) -> str:
        for lang, pattern in self.lang_detect_patterns.items():
            if re.search(pattern, text):
                if lang == "ja" and re.search(r'[\u4e00-\u9fff]', text) and not re.search(r'[\u3040-\u30ff]', text):
                    return "zh"
                return lang
        return "unknown"

    def _get_cache_key(self, text: str, source_lang: str, target_lang: str, domain: str) -> str:
        return f"{hash(text)}_{source_lang}_{target_lang}_{domain}"

    def _apply_terminology(self, text: str, domain: str, target_lang: str) -> str:
        if domain in self.terminology and target_lang == "zh":
            for term, translation in self.terminology[domain].items():
                text = text.replace(term, translation)
        return text

    def _mock_translate(self, text: str, source_lang: str, target_lang: str, domain: str) -> Dict:
        mock_translations = {
            ("zh", "en"): {
                "今天天气很好": "The weather is very good today",
                "你好世界": "Hello World",
                "我是一个开发者": "I am a developer",
                "这个项目很有趣": "This project is very interesting"
            },
            ("en", "zh"): {
                "Hello World": "你好世界",
                "I am a developer": "我是一个开发者",
                "The weather is nice": "天气很好",
                "API gateway": "API网关"
            },
            ("zh", "ja"): {
                "你好世界": "こんにちは世界",
                "今天天气很好": "今日は天気が良い"
            },
            ("en", "ja"): {
                "Hello World": "こんにちは世界"
            },
            ("zh", "ko"): {
                "你好世界": "안녕하세요 세계"
            },
            ("en", "fr"): {
                "Hello World": "Bonjour le monde"
            },
            ("en", "de"): {
                "Hello World": "Hallo Welt"
            },
            ("en", "es"): {
                "Hello World": "Hola Mundo"
            },
            ("en", "ru"): {
                "Hello World": "Привет мир"
            }
        }
        
        key = (source_lang, target_lang)
        if key in mock_translations and text in mock_translations[key]:
            translated = mock_translations[key][text]
        else:
            translated = f"[{target_lang}] {text}"
        
        translated = self._apply_terminology(translated, domain, target_lang)
        
        return {
            "source_text": text,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "translated_text": translated,
            "domain": domain,
            "confidence": 0.92
        }

    def translate(self, text: str, target_lang: str, 
                  source_lang: str = "auto", domain: str = "general") -> Dict[str, Any]:
        if not text:
            return {"success": False, "error": "翻译文本不能为空", "timestamp": datetime.now().isoformat()}
        
        if not target_lang:
            return {"success": False, "error": "目标语言不能为空", "timestamp": datetime.now().isoformat()}

        if source_lang == "auto":
            source_lang = self._detect_language(text)
            if source_lang == "unknown":
                return {"success": False, "error": "无法自动检测源语言，请手动指定", "timestamp": datetime.now().isoformat()}

        if domain not in ["general", "tech", "legal", "medical"]:
            domain = "general"

        cache_key = self._get_cache_key(text, source_lang, target_lang, domain)
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            data = self._mock_translate(text, source_lang, target_lang, domain)
            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = TranslationTool()
    
    print("=== 中文翻译为英文 ===")
    result = tool.translate(text="今天天气很好", target_lang="en")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    print("\n=== 英文翻译为中文（技术领域）===")
    result = tool.translate(text="API gateway", source_lang="en", target_lang="zh", domain="tech")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    print("\n=== 自动检测语言 ===")
    result = tool.translate(text="你好世界", target_lang="ja")
    print(json.dumps(result, ensure_ascii=False, indent=2))