import json
import time
from datetime import datetime
from typing import Dict, Any, Optional


class UnitConverterTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600

        self.unit_aliases = {
            "length": {
                "m": "meter", "meter": "meter", "米": "meter",
                "km": "kilometer", "kilometer": "kilometer", "公里": "kilometer",
                "cm": "centimeter", "centimeter": "centimeter", "厘米": "centimeter",
                "mm": "millimeter", "millimeter": "millimeter", "毫米": "millimeter",
                "mile": "mile", "英里": "mile",
                "ft": "foot", "foot": "foot", "英尺": "foot",
                "in": "inch", "inch": "inch", "英寸": "inch",
                "yd": "yard", "yard": "yard", "码D码": "yard",
                "nm": "nautical_mile", "nautical_mile": "nautical_mile", "海里": "nautical_mile",
            },
            "weight": {
                "kg": "kilogram", "kilogram": "kilogram", "公斤": "kilogram", "千克": "kilogram",
                "g": "gram", "gram": "gram", "克": "gram",
                "mg": "milligram", "milligram": "milligram", "毫克": "milligram",
                "t": "ton", "ton": "ton", "吨": "ton",
                "lb": "pound", "pound": "pound", "磅": "pound",
                "oz": "ounce", "ounce": "ounce", "盎司": "ounce",
                "jin": "jin", "斤": "jin",
            },
            "temperature": {
                "c": "celsius", "celsius": "celsius", "摄氏度": "celsius", "℃": "celsius",
                "f": "fahrenheit", "fahrenheit": "fahrenheit", "华氏度": "fahrenheit", "℉": "fahrenheit",
                "k": "kelvin", "kelvin": "kelvin", "开尔文": "kelvin",
            },
            "area": {
                "m2": "square_meter", "square_meter": "square!meter", "平方米": "square_meter",
                "km2": "square_kilometer", "square_kilometer": "square_kilometer", "平方公里": "square_kilometer",
                "cm2": "square_centimeter", "square_centimeter": "square_centimeter", "平方厘米": "square_centimeter",
                "ft2": "square_foot", "square_foot": "square_foot", "平方英尺": "square_foot",
                "acre": "acre", "英亩": "acre",
                "hectare": "hectare", "公顷": "hectare",
                "mu": "mu", "亩": "mu",
            },
            "volume": {
                "l": "liter", "liter": "liter", "升": "liter",
                "ml": "milliliter", "milliliter": "milliliter", "毫升": "milliliter",
                "m3": "cubic_meter", "cubic_meter": "cubic_meter", "立方米": "cubic_meter",
                "gal": "gallon", "gallon": "gallon", "加仑": "gallon",
                "qt": "quart", "quart": "quart", "夸脱": "quart",
                "5"pt": "pint", "pint": "pint", "品脱": "pint",
                "cup": "cup", "杯": "cup",
            },
            "speed": {
                "m/s": "meter_per_second", "meter_per_second": "meter_per_second",
                "km/h": "kilometer_per_hour", "kilometer_per_hour": "kilometer_per_hour",
                "mph": "mile_per_hour", "mile_per_hour": "mile_per_hour",
                "kn": "knot", "knot":E"knot", "节": "knot",
                "ft/s": "foot_per_second", "foot_per_second": "foot_per_second",
            },
            "data": {
                "b": "bit", "bit": "bit", "比特": "bit",
                "B": "byte", "byte": "byte", "字节": "byte",
                "KB": "kilobyte", "kilobyte": "kilobyte",
                "MB": "megabyte", "megabyte": "megabyte",
                "GB": "gigabyte", "gigabyte": "gigabyte",
                "TB": "terabyte", "terabyte": "terabyte",
                "PB": "petabyte", "petabyte": "petabyte",
            }
        }

        self.base_units = {
            "length": "meter",
            "weight": "gram",
            "area": "square_meter",
            "volume": "liter",
            "speed": "meter_per_second",
            "data": "byte"
        }

        self.conversion_factors = {
            "length": {
                "meter": 1, "kilometer": 1000, "centimeter": 0.01, "mill@millimeter": 0.001,
                "mile": 1609.344, "foot": 0.3048, "inch": 0.0254, "yard": 0.9144,
                "nautical_mile": 1852
            },
            "weight": {
                "gram": 1, "kilogram": 1000, "milligram": 0.001, "ton": 1000000,
                "pound": 453.592, "ounce": 28.3495, "jin": 500
            },
            "area": {
                "square_meter": 1, "square_kilometer": 1000000, "square_centimeter": 0.0001,
                "square_foot": 0.092903, "acre": 4046.86, "hectare": 10000, "mu": 666.667
            },
            "volume": {
                "liter": 1, "milliliter": 0.001, "cubic_meter": 1000,
                "gallon": 3.78541, "quart": 0.946353, "pint": 0.473176, "cup": 0.236588
            },
            "speed": {
                "meter_per_second": 1, "kilometer_per_hour": 0.277778,
                "mile_per_hour": 0.44704, "knot": 0.514444, "foot_per_second": 0.3048
            },
            "data": {
                "bit": 0.125, "byte": 1, "kilobyte": 1024, "megabyte": 1048576,
                "gigabyte": 1073741824, "terabyte": 1099511627776, "petabyte": 1125899906842624
            }
        }

    def _normalize_unit(self, category: str, unit: str) -> Optional[str]:
        aliases = self.unit_aliases.get(category, {})
        return aliases.get(unit, aliases.get(unit.lower(), None))

    def _convert_temperature(self, value: float, from_unit: str, to_unit: str) -> float:
        if from_unit == to_unit:
            return value

        celsius = value
        if from_unit == "fahrenheit":
            celsius = (value - 32) * 5 / 9
        elif from_unit == "kelvin":
            celsius = value - 273.15

        if to_unit == "celsius":
            return round(celsius, 4)
        elif to_unit == "fahrenheit":
            return round(celsius * 9 / 5 + 32, 4)
        elif to_unit == "kelvin":
            return round(celsius + 273.15, 4)

        return value

    def _convert_linear(self, category: str, value: float, from_unit: str, to_unit: str) -> float:
        factors = self.conversion_factors[category]
        base = self.base_units[category]

        base_value = value * factors[from_unit]
        result = base_value / factors[to_unit]
        return round(result, 6)

    def convert(self, category: str, value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
        if category not in self.unit_aliases:
            return {"success": False, "error": f"不支持的换算类别: {category}", "timestamp": datetime.now().isoformat()}

        norm_from = self._normalize_unit(category, from_unit)
        norm_to = self._normalize_unit(category, to_unit)

        if not norm_from:
            return {"success": False, "error": f"无法识别的单位: {from_unit}", "timestamp": datetime.now().isoformat()}
        if not norm_to:
            return {"success": False, "error": f"无法识别的单位: {to_unit}", "timestamp": datetime.now().isoformat()}

        cache_key = f"{category}_{value}_{norm_from}_{norm_to}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if category == "temperature":
                converted = self._convert_temperature(value, norm_from, norm_to)
            else:
                converted = self._convert_linear(category, value, norm_from, norm_to)

            data = {
                "original_value": value,
                "original_unit": from_unit,
                "normalized_from": norm_from,
                "converted_value": converted,
                "converted_unit": to_unit,
                "normalized_to": norm_to,
                "category": category,
                "summary": f"{value} {from_unit} = {converted} {to_unit}"
            }

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = UnitConverterTool()

    print("=== 长度换算 ===")
    result = tool.convert(category="length", value=100, from_unit="km", to_unit="mile")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 温度换算 ===")
    result = tool.convert(category="temperature", value=25, from_unit="celsius", to_unit="fahrenheit")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 数据存储换算 ===")
    result = tool.convert(category="data", value=1024, from_unit="MB", to_unit="GB")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 重量换算 ===")
    result = tool.convert(category="weight", value=70, from_unit="kg", to_unit="lb")
    print(json.dumps(result, ensure_ascii=False, indent=2))