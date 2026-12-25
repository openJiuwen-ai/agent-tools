import json
import time
import re
from datetime import datetime
from typing import Dict, Any, Optional, List


class NewsAggregatorTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 600

        self.mock_news = [
            {"id": 1, "title": "国产芯片取得重大突破，7nm工艺实现量产",
             "source": "新浪科技", "category": "tech", "url": "https://example.com/1",
             "content": "国内芯片制造商宣布7nm工艺芯片成功实现量产，标志着国产芯片制造能力迈上新台阶。该工艺将用于下一代智能手机和AI计算芯片，预计年产能达到100万片。业内专家表示，这一突破将显著降低对进口芯片的依赖。",
             "publish_time": "2026-06-01 08:30", "hot_score": 95},

            {"id": 2, "title": "央行宣布降息0.25个百分点，市场反应积极",
             "source": "腾讯财经", "category": "finance", "url": "https://example.com/2",
             "content": "中国人民银行今日宣布下调基准利率0.25个百分点，这是今年第三次降息。市场分析人士认为，此次降息旨在刺激经济增长，降低企业融资成本。股市和债市均出现积极反应，沪指上涨1.2%。",
             "publish_time": "2026-06-01 09:00", "hot_score": 88},

            {"id": 3, "title": "AI大模型竞赛升温，多家企业发布新模型",
             "source": "36氪", "category": "tech", "url": "https://example.com/3",
             "content": "本周内已有三家国内企业发布了新一代大语言模型，参数规模从千亿到万亿不等。各模型在推理能力、多模态理解和代码生成等方面均有显著提升。行业竞争加剧的同时，开源生态也在快速发展。",
             "publish_time": "2026-06-01 10:15", "hot_score": 92},

            {"id": 4, "title": "世界杯预选赛：中国队主场战平日本队",
             "source": "新浪体育", "category": "sports", "url": "https://example.com/4",
             "content": "在今晚进行的世界杯预选赛中，中国队在主场以1:1战平日本队。上半场日本队率先破门，下半场中国队通过角球机会扳平比分。教练组对球员表现表示满意，认为球队展现了顽强拼搏的精神。",
             "publish_time": "2026-06-01 21:30", "hot_score": 80},

            {"id": 5, "title": "新电影《星际穿越2》首映票房破3亿",
             "source": "腾讯娱乐", "category": "entertainment", "url": "https://example.com/5",
             "content": "科幻大片《星际穿越2》首映日票房突破3亿元，创下今年首映票房纪录。影片在视觉效果和剧情深度方面获得观众好评，豆瓣评分8.7。导演表示续集在原作基础上拓展了宇宙观的设定。",
             "publish_time": "2026-06-01 22:00", "hot_score": 75},

            {"id": 6, "title": "国务院发布新政策支持中小企业数字化转型",
             "source": "新华社", "category": "politics", "url": "https://example.com/6",
             "content": "国务院今日发布《关于支持中小企业数字化转型的指导意见》，提出十条具体措施，包括税收优惠、融资支持、技术培训等。政策目标是到2027年实现中小企业数字化普及率达到60%。",
             "publish_time": "2026-06-01 07:00", "hot_score": 85},

            {"id": 7, "title": "华为发布全新鸿蒙PC操作系统",
             "source": "36氪", "category": "tech", "url": "https://example.com/7",
             "content": "华为正式发布鸿蒙PC操作系统，这是首个面向桌面端的国产操作系统。系统支持多设备协同、分布式架构，已适配超过5000款常用软件。华为表示将开放生态，邀请开发者共建鸿蒙PC应用生态。",
             "publish_time": "2026-06-01 14:00", "hot_score": 90},

            {"id": 8, "title": "A股科技板块大涨，半导体指数领涨",
             "source": "东方财富", "category": "finance", "url": "https://example.com/8",
             "content": "受国产芯片突破消息刺激，A股科技板块今日大涨3.5%，半导体指数涨幅超过5%。多只半导体个股涨停，成交额突破500亿。分析师提醒投资者注意短期波动风险。",
             "publish_time": "2026-06-01 15:30", "hot_score": 82},

            {"id": 9, "title": "全球首个6G试验网络在中国建成",
             "source": "新浪科技", "category": "tech", "url": "https://example.com/9",
             "content": "中国成功建成全球首个6G试验网络，峰值速率达到1Tbps，比5G快100倍。试验网络将用于验证6G关键技术，包括太赫兹通信、智能超表面和通感一体化。预计6G标准将在2028年左右确定。",
             "publish_time": "2026-06-01 16:00", "hot_score": 93},

            {"id": 10, "title": "新能源汽车销量再创新高，渗透率超50%",
             "source": "腾讯财经", "category": "finance", "url": "https://example.com/10",
             "content": "5月新能源汽车销量达到85万辆，同比增长35%，市场渗透率首次超过50%。比亚迪、特斯拉和蔚来位列销量前三。专家预测全年新能源汽车销量有望突破800万辆。",
             "publish_time": "2026-06-01 11:00", "hot_score": 78},
        ]

    def _get_latest(self, limit: int) -> Dict:
        sorted_news = sorted(self.mock_news, key=lambda x: x["hot_score"], reverse=True)
        news_list = [{"id": n["id"], "title": n["title"], "source": n["source"],
                      "category": n["category"], "publish_time": n["publish_time"],
                      "hot_score": n["hot_score"]} for n in sorted_news[:limit]]
        return {"news_list": news_list, "total": len(news_list),
                "summary": f"获取{len(news_list)}条热门新闻"}

    def _get_by_category(self, category: str, limit: int) -> Dict:
        filtered = [n for n in self.mock_news if n["category"] == category]
        news_list = [{"id": n["id"], "title": n["title"], "source": n["source"],
                      "content": n["content"][:100], "publish_time": n["publish_time"],
                      "hot_score": n["hot_score"]} for n in filtered[:limit]]
        return {"news_list": news_list, "total": len(news_list), "category": category,
                "summary": f"获取{len(news_list)}条{category}类新闻"}

    def _search_news(self, keyword: str, limit: int) -> Dict:
        results = []
        for n in self.mock_news:
            if keyword in n["title"] or keyword in n["content"]:
                results.append({"id": n["id"], "title": n["title"], "source": n["source"],
                               "category": n["category"], "content": n["content"][:150],
                               "publish_time": n["publish_time"], "hot_score": n["hot_score"]})
        return {"news_list": results[:limit], "total": len(results[:limit]),
                "keyword": keyword, "summary": f"搜索到{len(results)}条包含'{keyword}'的新闻"}

    def _generate_summary(self, keyword: str) -> Dict:
        results = [n for n in self.mock_news if keyword in n["title"] or keyword in n["content"]]
        if not results:
            return {"error": f"未找到包含'{keyword}'的新闻"}

        summaries = []
        for n in results:
            sentences = re.split(r'[。！？]', n["content"])
            key_sentences = [s.strip() for s in sentences if s.strip()][:3]
            summaries.append({"id": n["id"], "title": n["title"], "source": n["source"],
                             "summary": "。".join(key_sentences) + "。",
                             "publish_time": n["publish_time"]})

        return {"summaries": summaries, "total": len(summaries),
                "keyword": keyword, "summary": f"生成{len(summaries)}条新闻摘要"}

    def _compare_sources(self, keyword: str) -> Dict:
        results = [n for n in self.mock_news if keyword in n["title"] or keyword in n["content"]]
        if len(results) < 2:
            return {"error": f"需要至少2个来源的报道才能对比，当前只有{len(results)}条"}

        comparison = []
        for n in results:
            sentences = re.split(r'[。！？]', n["content"])
            key_points = [s.strip() for s in sentences if s.strip()][:2]
            comparison.append({"source": n["source"], "title": n["title"],
                              "key_points": key_points, "publish_time": n["publish_time"]})

        return {"comparison": comparison, "total_sources": len(comparison),
                "keyword": keyword, "summary": f"对比{len(comparison)}个来源的报道"}

    def execute(self, query_type: str, category: Optional[str] = None,
                keyword: Optional[str] = None, limit: int = 10) -> Dict[str, Any]:
        if query_type not in ["latest", "category", "search", "summary", "compare"]:
            return {"success": False, "error": f"不支持的操作类型: {query_type}", "timestamp": datetime.now().isoformat()}

        cache_key = f"{query_type}_{category}_{keyword}_{limit}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if query_type == "latest":
                data = self._get_latest(limit)
            elif query_type == "category":
                if not category:
                    return {"success": False, "error": "category类型需要提供category参数", "timestamp": datetime.now().isoformat()}
                data = self._get_by_category(category, limit)
            elif query_type == "search":
                if not keyword:
                    return {"success": False, "error": "search类型需要提供keyword参数", "timestamp": datetime.now().isoformat()}
                data = self._search_news(keyword, limit)
            elif query_type == "summary":
                if not keyword:
                    return {"success": False, "error": "summary类型需要提供keyword参数", "timestamp": datetime.now().isoformat()}
                data = self._generate_summary(keyword)
            else:
                if not keyword:
                    return {"success": False, "error": "compare类型需要提供keyword参数", "timestamp": datetime.now().isoformat()}
                data = self._compare_sources(keyword)

            if "error" in data:
                return {"success": False, "error": data["error"], "timestamp": datetime.now().isoformat()}

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = NewsAggregatorTool()

    print("=== 最新热门新闻 ===")
    result = tool.execute(query_type="latest", limit=5)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 科技类新闻 ===")
    result = tool.execute(query_type="category", category="tech")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 搜索'芯片' ===")
    result = tool.execute(query_type="search", keyword="芯片")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 新闻摘要 ===")
    result = tool.execute(query_type="summary", keyword="芯片")
    print(json.dumps(result, ensure_ascii=False, indent=2))