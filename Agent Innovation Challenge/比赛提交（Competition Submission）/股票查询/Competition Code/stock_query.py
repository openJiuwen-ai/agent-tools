import json
import time
import re
from datetime import datetime, timedelta
from typing import Dict, Any, Optional


class StockQueryTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = {
            "realtime": 60,
            "history": 3600,
            "fundamental": 86400
        }

    def _identify_market(self, stock_code: str) -> str:
        if re.match(r'^\d{6}$', stock_code):
            if stock_code.startswith(('60', '00', '30')):
                return "A"
            return "A"
        elif '.HK' in stock_code or re.match(r'^\d{5}$', stock_code):
            return "HK"
        elif re.match(r'^[A-Z]{1,5}$', stock_code):
            return "US"
        return "A"

    def _get_cache_key(self, stock_code: str, query_type: str, **kwargs) -> str:
        return f"{stock_code}_{query_type}_{json.dumps(kwargs, sort_keys=True)}"

    def _get_from_cache(self, cache_key: str, query_type: str) -> Optional[Dict]:
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl.get(query_type, 60):
                return cached_data
        return None

    def _save_to_cache(self, cache_key: str, data: Dict, query_type: str):
        self.cache[cache_key] = (data, time.time())

    def _mock_realtime_data(self, stock_code: str, market: str) -> Dict:
        stock_names = {
            "600519": "贵州茅台", "000001": "平安银行", "300750": "宁德时代",
            "00700": "腾讯控股", "AAPL": "Apple Inc.", "TSLA": "Tesla Inc."
        }
        name = stock_names.get(stock_code, f"股票{stock_code}")
        base_price = 100.0
        if stock_code == "600519":
            base_price = 1680.50
        elif stock_code == "AAPL":
            base_price = 195.30
        return {
            "stock_name": name,
            "stock_code": stock_code,
            "market": market,
            "current_price": base_price,
            "change_amount": round(base_price * 0.0235, 2),
            "change_percent": 2.35,
            "volume": 12345678,
            "turnover_rate": 1.25,
            "high": round(base_price * 1.03, 2),
            "low": round(base_price * 0.97, 2),
            "open": round(base_price * 0.98, 2),
            "previous_close": round(base_price / 1.0235, 2)
        }

    def _mock_history_data(self, stock_code: str, date_range: Dict) -> Dict:
        start_date = datetime.strptime(date_range.get("start_date", "2026-01-01"), "%Y-%m-%d")
        end_date = datetime.strptime(date_range.get("end_date", "2026-06-01"), "%Y-%m-%d")
        records = []
        current_date = start_date
        base_price = 100.0
        while current_date <= end_date:
            if current_date.weekday() < 5:
                import random
                daily_change = random.uniform(-0.03, 0.03)
                base_price *= (1 + daily_change)
                records.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "open": round(base_price * 0.99, 2),
                    "close": round(base_price, 2),
                    "high": round(base_price * 1.02, 2),
                    "low": round(base_price * 0.98, 2),
                    "volume": random.randint(5000000, 20000000)
                })
            current_date += timedelta(days=1)
        return {"stock_code": stock_code, "records": records, "total_days": len(records)}

    def _mock_fundamental_data(self, stock_code: str) -> Dict:
        return {
            "stock_code": stock_code,
            "pe_ratio": 28.5,
            "pb_ratio": 8.2,
            "market_cap": "2.1万亿",
            "dividend_yield": 1.2,
            "roe": 30.5,
            "debt_ratio": 25.3,
            "revenue_growth": 15.8,
            "profit_margin": 52.3,
            "quarter": "2026Q1"
        }

    def query(self, stock_code: str, query_type: str, 
              date_range: Optional[Dict] = None, market: Optional[str] = None) -> Dict[str, Any]:
        if not stock_code:
            return {"success": False, "error": "股票代码不能为空", "timestamp": datetime.now().isoformat()}
        
        if query_type not in ["realtime", "history", "fundamental"]:
            return {"success": False, "error": f"不支持的查询类型: {query_type}", "timestamp": datetime.now().isoformat()}

        if market is None:
            market = self._identify_market(stock_code)

        cache_key = self._get_cache_key(stock_code, query_type, market=market, date_range=date_range)
        cached = self._get_from_cache(cache_key, query_type)
        if cached:
            cached["from_cache"] = True
            return cached

        try:
            if query_type == "realtime":
                data = self._mock_realtime_data(stock_code, market)
            elif query_type == "history":
                if not date_range:
                    date_range = {"start_date": "2026-01-01", "end_date": "2026-06-01"}
                data = self._mock_history_data(stock_code, date_range)
            else:
                data = self._mock_fundamental_data(stock_code)
            
            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self._save_to_cache(cache_key, result, query_type)
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = StockQueryTool()
    
    print("=== 实时行情查询 ===")
    result = tool.query(stock_code="600519", query_type="realtime")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    print("\n=== 历史数据查询 ===")
    result = tool.query(stock_code="600519", query_type="history",
                        date_range={"start_date": "2026-03-01", "end_date": "2026-03-15"})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    print("\n=== 基本面查询 ===")
    result = tool.query(stock_code="600519", query_type="fundamental")
    print(json.dumps(result, ensure_ascii=False, indent=2))