import json
import re
import time
import math
from datetime import datetime
from typing import Dict, Any, Optional, List
from collections import Counter


class TextSummarizerTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600

        self.stop_words = {
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
            "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
            "自己", "这", "那", "它", "他", "她", "们", "把", "被", "让", "给", "从", "向",
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "have",
            "has", "had", "do", "does", "did", "will", "would", "could", "should", "may",
            "might", "must", "can", "this", "that", "these", "those", "i", "you", "he",
            "she", "it", "we", "they", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "as", "not", "no", "yes"
        }

        self.positive_words = {
            "好", "优秀", "棒", "赞", "喜欢", "爱", "满意", "成功", "高兴", "快乐",
            "开心", "幸福", "美好", "精彩", "出色", "完美", "推荐", "值得", "不错",
            "good", "great", "excellent", "amazing", "wonderful", "perfect", "love",
            "like", "happy", "satisfied", "success", "best", "awesome", "fantastic"
        }

        self.negative_words = {
            "差", "糟糕", "坏", "讨厌", "不喜欢", "失败", "失望", "难过", "伤心",
            "痛苦", "可怕", "问题", "错误", "失败", "投诉", "退货", "垃圾",
            "bad", "terrible", "awful", "hate", "dislike", "fail", "disappointed",
            "sad", "horrible", "worst", "poor", "negative", "wrong", "error"
        }

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'[。！？.!?；;\n]+', text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 3]

    def _split_words(self, text: str) -> List[str]:
        chinese_words = re.findall(r'[\u4e00-\u9fff]+', text)
        english_words = re.findall(r'[a-zA-Z]+', text)
        words = []
        for cw in chinese_words:
            for i in range(len(cw)):
                if i + 2 <= len(cw):
                    words.append(cw[i:i+2])
        words.extend([w.lower() for w in english_words if len(w) > 1])
        return [w for w in words if w not in self.stop_words]

    def _extract_summary(self, text: str, max_length: int) -> Dict:
        sentences = self._split_sentences(text)
        if len(sentences) <= 3:
            return {"summary": text[:max_length], "sentence_count": len(sentences),
                    "method": "short_text", "summary_text": text[:max_length]}

        word_freq = Counter(self._split_words(text))
        total_words = sum(word_freq.values())
        if total_words == 0:
            return {"summary": sentences[0][:max_length], "sentence_count": len(sentences),
                    "method": "first_sentence", "summary_text": sentences[0][:max_length]}

        sentence_scores = []
        for i, sent in enumerate(sentences):
            words = self._split_words(sent)
            score = sum(word_freq.get(w, 0) / total_words for w in words)
            position_weight = 1.0 if i < 2 else (0.8 if i < len(sentences) // 2 else 0.5)
            length_weight = min(len(words) / 10, 1.0)
            final_score = score * position_weight * (0.5 + length_weight)
            sentence_scores.append((i, sent, final_score))

        sentence_scores.sort(key=lambda x: x[2], reverse=True)
        top_count = min(3, len(sentences))
        top_sentences = sorted(sentence_scores[:top_count], key=lambda x: x[0])

        summary = ''.join([s[1] for s in top_sentences])
        if len(summary) > max_length:
            summary = summary[:max_length] + '...'

        return {"summary": summary, "sentence_count": len(sentences),
                "selected_count": top_count, "method": "textrank",
                "summary_text": summary,
                "summary_desc": f"从{len(sentences)}句中提取{top_count}句作为摘要"}

    def _extract_keywords(self, text: str) -> Dict:
        words = self._split_words(text)
        word_freq = Counter(words)
        total = sum(word_freq.values())

        keywords = []
        for word, freq in word_freq.most_common(10):
            tf = freq / total if total > 0 else 0
            keywords.append({"word": word, "frequency": freq, "tf": round(tf, 4)})

        return {"keywords": keywords, "total_unique_words": len(word_freq),
                "summary": f"提取{len(keywords)}个关键词, 共{len(word_freq)}个不同词"}

    def _analyze_sentiment(self, text: str) -> Dict:
        words = self._split_words(text)
        pos_count = sum(1 for w in words if w in self.positive_words)
        neg_count = sum(1 for w in words if w in self.negative_words)
        total_sentiment = pos_count + neg_count

        if total_sentiment == 0:
            sentiment = "neutral"
            score = 0.0
        elif pos_count > neg_count:
            sentiment = "positive"
            score = round(pos_count / total_sentiment, 4)
        elif neg_count > pos_count:
            sentiment = "negative"
            score = round(-neg_count / total_sentiment, 4)
        else:
            sentiment = "mixed"
            score = 0.0

        pos_words = [w for w in words if w in self.positive_words]
        neg_words = [w for w in words if w in self.negative_words]

        return {"sentiment": sentiment, "score": score,
                "positive_count": pos_count, "negative_count": neg_count,
                "positive_words": list(set(pos_words)),
                "negative_words": list(set(neg_words)),
                "summary": f"情感倾向: {sentiment}, 正面词{pos_count}个, 负面词{neg_count}个"}

    def _assess_difficulty(self, text: str) -> Dict:
        sentences = self._split_sentences(text)
        words = self._split_words(text)
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))

        avg_sentence_length = chinese_chars / max(len(sentences), 1)
        unique_ratio = len(set(words)) / max(len(words), 1)

        if avg_sentence_length < 15:
            level = "简单"
            grade = "小学"
        elif avg_sentence_length < 25:
            level = "中等"
            grade = "初中"
        elif avg_sentence_length < 40:
            level = "较难"
            grade = "高中"
        else:
            level = "困难"
            grade = "大学"

        return {"difficulty_level": level, "grade_level": grade,
                "avg_sentence_length": round(avg_sentence_length, 1),
                "total_chars": chinese_chars, "sentence_count": len(sentences),
                "unique_word_ratio": round(unique_ratio, 3),
                "summary": f"阅读难度: {level}({grade}水平), 平均句长{round(avg_sentence_length,1)}字"}

    def _compare_texts(self, text1: str, text2: str) -> Dict:
        words1 = set(self._split_words(text1))
        words2 = set(self._split_words(text2))

        common = words1 & words2
        only1 = words1 - words2
        only2 = words2 - words1

        similarity = len(common) / max(len(words1 | words2), 1)

        return {"similarity": round(similarity, 4),
                "common_words": list(common)[:10],
                "only_in_text1": list(only1)[:5],
                "only_in_text2": list(only2)[:5],
                "text1_word_count": len(words1),
                "text2_word_count": len(words2),
                "summary": f"文本相似度: {round(similarity*100, 1)}%, 共同词{len(common)}个"}

    def execute(self, summarize_type: str, text: str,
                text2: Optional[str] = None, max_length: int = 200) -> Dict[str, Any]:
        if summarize_type not in ["summary", "keywords", "sentiment", "difficulty", "compare"]:
            return {"success": False, "error": f"不支持的摘要类型: {summarize_type}", "timestamp": datetime.now().isoformat()}

        if not text:
            return {"success": False, "error": "文本内容不能为空", "timestamp": datetime.now().isoformat()}

        cache_key = f"{summarize_type}_{hash(text)}_{hash(text2 or '')}_{max_length}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if summarize_type == "summary":
                data = self._extract_summary(text, max_length)
            elif summarize_type == "keywords":
                data = self._extract_keywords(text)
            elif summarize_type == "sentiment":
                data = self._analyze_sentiment(text)
            elif summarize_type == "difficulty":
                data = self._assess_difficulty(text)
            else:
                if not text2:
                    return {"success": False, "error": "compare类型需要提供text2参数", "timestamp": datetime.now().isoformat()}
                data = self._compare_texts(text, text2)

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = TextSummarizerTool()

    test_text = "人工智能技术近年来发展迅速。大语言模型成为研究热点。多家企业发布了新一代模型。模型参数规模从千亿到万亿不等。推理能力和多模态理解有显著提升。行业竞争加剧的同时开源生态也在发展。未来AI将更深入地融入各行各业。"

    print("=== 摘要提取 ===")
    result = tool.execute(summarize_type="summary", text=test_text, max_length=100)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 关键词提取 ===")
    result = tool.execute(summarize_type="keywords", text=test_text)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 情感分析 ===")
    result = tool.execute(summarize_type="sentiment", text="这个产品非常好用，我很满意！")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 阅读难度 ===")
    result = tool.execute(summarize_type="difficulty", text=test_text)
    print(json.dumps(result, ensure_ascii=False, indent=2))