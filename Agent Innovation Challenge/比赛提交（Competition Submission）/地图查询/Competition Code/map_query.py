import json
import math
import time
from datetime import datetime
from typing import Dict, Any, Optional


class MapQueryTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 1800

        self.mock_locations = {
            "天安门": {"lat": 39.9087, "lng": 116.3975, "address": "北京市东城区天安门广场",
                       "category": "landmark", "city": "北京"},
            "北京西站": {"lat": 39.8950, "lng": 116.3226, "address": "北京市丰台区莲花池东路",
                         "category": "station", "city": "北京"},
            "故宫": {"lat": 39.9163, "lng": 116.3972, "address": "北京市东城区景山前街",
                      "category": "landmark", "city": "北京"},
            "三里屯": {"lat": 39.9355, "lng": 116.4551, "address": "北京市朝阳区三里屯路",
                       "category": "commercial", "city": "北京"},
            "中关村": {"lat": 39.9836, "lng": 116.3164, "address": "北京市海淀区中关村大街",
                       "category": "commercial", "city": "北京"},
            "上海外滩": {"lat": 31.2397, "lng": 121.4900, "address": "上海市黄浦区中山东一路",
                         "category": "landmark", "city": "上海"},
            "上海虹桥机场": {"lat": 31.1979, "lng": 121.3360, "address": "上海市长宁区虹桥路",
                             "category": "station", "city": "上海"},
            "广州塔": {"lat": 23.1066, "lng": 113.3245, "address": "广州市海珠区阅江西路",
                       "category": "landmark", "city": "广州"},
        }

        self.mock_poi = {
            "restaurant": [
                {"name": "全聚德烤鸭店", "address": "北京市东城区前门大街30号", "rating": 4.5,
                 "distance": 800, "category": "restaurant"},
                {"name": "海底捞火锅", "address": "北京市朝阳区三里屯路19号", "rating": 4.3,
                 "distance": 1200, "category": "restaurant"},
                {"name": "老北京炸酱面", "address": "北京市东城区王府井大街", "rating": 4.1,
                 "distance": 600, "category": "restaurant"},
            ],
            "hotel": [
                {"name": "北京饭店", "address": "北京市东城区东长安街33号", "rating": 4.8,
                 "distance": 500, "category": "hotel"},
                {"name": "王府井希尔顿", "address": "北京市东城区王府井大街8号", "rating": 4.6,
                 "distance": 700, "category": "hotel"},
            ],
            "gas_station": [
                {"name": "中石化加油站(长安街)", "address": "北京市东城区长安街", "rating": 4.0,
                 "distance": 1500, "category": "gas_station"},
                {"name": "中石油加油站(三环)", "address": "北京市朝阳区东三环", "rating": 3.8,
                 "distance": 2000, "category": "gas_station"},
            ],
            "hospital": [
                {"name": "北京协和医院", "address": "北京市东城区帅府园1号", "rating": 4.9,
                 "distance": 1000, "category": "hospital"},
                {"name": "北京医院", "address": "北京市东城区东单大华路1号", "rating": 4.7,
                 "distance": 900, "category": "hospital"},
            ]
        }

    def _calculate_distance(self, lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        R = 6371
        dlat = math.radians(lat2 - lat1)
        dlng = math.radians(lng2 - lng1)
        a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlng/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        return round(R * c, 2)

    def _search_location(self, location: str) -> Dict:
        if location in self.mock_locations:
            loc = self.mock_locations[location]
            return {"name": location, "lat": loc["lat"], "lng": loc["lng"],
                    "address": loc["address"], "category": loc["category"],
                    "city": loc["city"], "summary": f"找到地点: {location}, 位于{loc['city']}"}
        return {"error": f"未找到地点: {location}"}

    def _plan_route(self, location: str, destination: str) -> Dict:
        if location not in self.mock_locations or destination not in self.mock_locations:
            return {"error": "起点或目的地未找到"}

        start = self.mock_locations[location]
        end = self.mock_locations[destination]
        distance = self._calculate_distance(start["lat"], start["lng"], end["lat"], end["lng"])

        driving_time = round(distance / 40 * 60, 0)
        walking_time = round(distance / 5 * 60, 0)
        transit_time = round(distance / 25 * 60, 0)

        return {
            "start": location, "destination": destination,
            "straight_distance_km": distance,
            "routes": [
                {"mode": "driving", "distance_km": round(distance * 1.3, 2),
                 "estimated_time_min": driving_time, "description": "驾车路线"},
                {"mode": "walking", "distance_km": round(distance * 1.1, 2),
                 "estimated_time_min": walking_time, "description": "步行路线"},
                {"mode": "transit", "distance_km": round(distance * 1.2, 2),
                 "estimated_time_min": transit_time, "description": "公交路线"},
            ],
            "summary": f"从{location}到{destination}, 直线距离{distance}公里"
        }

    def _calculate_dist(self, location: str, destination: str) -> Dict:
        if location not in self.mock_locations or destination not in self.mock_locations:
            return {"error": "起点或目的地未找到"}

        start = self.mock_locations[location]
        end = self.mock_locations[destination]
        straight_dist = self._calculate_distance(start["lat"], start["lng"], end["lat"], end["lng"])

        return {"start": location, "destination": destination,
                "straight_distance_km": straight_dist,
                "driving_distance_km": round(straight_dist * 1.3, 2),
                "start_coords": {"lat": start["lat"], "lng": start["lng"]},
                "end_coords": {"lat": end["lat"], "lng": end["lng"]},
                "summary": f"{location}到{destination}直线距离{straight_dist}公里"}

    def _nearby_search(self, location: str, category: str, radius: int) -> Dict:
        if location not in self.mock_locations:
            return {"error": f"未找到地点: {location}"}

        pois = self.mock_poi.get(category, [])
        filtered = [p for p in pois if p["distance"] <= radius]
        filtered.sort(key=lambda x: x["distance"])

        return {"center": location, "category": category, "radius_m": radius,
                "results": filtered, "total": len(filtered),
                "summary": f"在{location}{radius}米范围内找到{len(filtered)}个{category}"}

    def _geocode(self, location: str) -> Dict:
        if location in self.mock_locations:
            loc = self.mock_locations[location]
            return {"address": loc["address"], "lat": loc["lat"], "lng": loc["lng"],
                    "city": loc["city"], "formatted_address": loc["address"],
                    "summary": f"地址'{location}'的坐标: ({loc['lat']}, {loc['lng']})"}
        return {"error": f"无法解析地址: {location}"}

    def execute(self, query_type: str, location: Optional[str] = None,
                destination: Optional[str] = None, category: Optional[str] = None,
                radius: int = 1000) -> Dict[str, Any]:
        if query_type not in ["search", "route", "distance", "nearby", "geocode"]:
            return {"success": False, "error": f"不支持的查询类型: {query_type}", "timestamp": datetime.now().isoformat()}

        cache_key = f"{query_type}_{location}_{destination}_{category}_{radius}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if query_type == "search":
                if not location:
                    return {"success": False, "error": "search需要提供location参数", "timestamp": datetime.now().isoformat()}
                data = self._search_location(location)
            elif query_type == "route":
                if not location or not destination:
                    return {"success": False, "error": "route需要提供location和destination参数", "timestamp": datetime.now().isoformat()}
                data = self._plan_route(location, destination)
            elif query_type == "distance":
                if not location or not destination:
                    return {"success": False, "error": "distance需要提供location和destination参数", "timestamp": datetime.now().isoformat()}
                data = self._calculate_dist(location, destination)
            elif query_type == "nearby":
                if not location or not category:
                    return {"success": False, "error": "nearby需要提供location和category参数", "timestamp": datetime.now().isoformat()}
                data = self._nearby_search(location, category, radius)
            else:
                if not location:
                    return {"success": False, "error": "geocode需要提供location参数", "timestamp": datetime.now().isoformat()}
                data = self._geocode(location)

            if "error" in data:
                return {"success": False, "error": data["error"], "timestamp": datetime.now().isoformat()}

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = MapQueryTool()

    print("=== 地点搜索 ===")
    result = tool.execute(query_type="search", location="天安门")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 路线规划 ===")
    result = tool.execute(query_type="route", location="北京西站", destination="天安门")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 周边查询 ===")
    result = tool.execute(query_type="nearby", location="天安门", category="restaurant", radius=1000)
    print(json.dumps(result, ensure_ascii=False, indent=2))