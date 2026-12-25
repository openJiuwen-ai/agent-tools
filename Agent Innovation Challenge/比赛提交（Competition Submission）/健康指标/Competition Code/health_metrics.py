import json
import time
from datetime import datetime
from typing import Dict, Any, Optional


class HealthMetricsTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 3600

        self.activity_factors = {
            "sedentary": 1.2, "light": 1.375, "moderate": 1.55,
            "active": 1.725, "very_active": 1.9
        }

        self.activity_labels = {
            "sedentary": "久坐不动", "light": "轻度活动",
            "moderate": "中度活动", "active": "高度活动",
            "very_active": "极高活动"
        }

    def _calculate_bmi(self, height: float, weight: float) -> Dict:
        height_m = height / 100
        bmi = round(weight / (height_m ** 2), 2)

        if bmi < 18.5:
            category = "偏瘦"
            recommendation = "建议适当增加营养摄入，增加体重至正常范围"
            risk = "营养不良风险增加"
        elif bmi < 25:
            category = "正常"
            recommendation = "体重在健康范围内，保持当前生活方式"
            risk = "健康风险较低"
        elif bmi < 30:
            category = "超重"
            recommendation = "建议适当控制饮食，增加运动量"
            risk = "心血管疾病风险增加"
        else:
            category = "肥胖"
            recommendation = "建议咨询医生，制定减重计划"
            risk = "多种慢性疾病风险显著增加"

        ideal_weight_min = round(18.5 * height_m ** 2, 1)
        ideal_weight_max = round(24.9 * height_m ** 2, 1)

        return {
            "bmi": bmi,
            "category": category,
            "risk_level": risk,
            "recommendation": recommendation,
            "ideal_weight_range": f"{ideal_weight_min} - {ideal_weight_max} kg",
            "height": height, "weight": weight,
            "summary": f"BMI={bmi}, 等级: {category}"
        }

    def _calculate_bmr(self, height: float, weight: float, age: int, gender: str) -> Dict:
        if gender == "male":
            bmr = 10 * weight + 6.25 * height - 5 * age + 5
        else:
            bmr = 10 * weight + 6.25 * height - 5 * age - 161

        bmr = round(bmr, 0)

        return {
            "bmr": bmr,
            "formula": "Mifflin-St Jeor",
            "gender": gender,
            "height": height, "weight": weight, "age": age,
            "summary": f"基础代谢率: {bmr} kcal/天 ({gender})"
        }

    def _calculate_bodyfat(self, height: float, weight: float, age: int, gender: str) -> Dict:
        bmi = weight / ((height / 100) ** 2)

        if gender == "male":
            bodyfat = 1.20 * bmi + 0.23 * age - 16.2
        else:
            bodyfat = 1.20 * bmi + 0.23 * age - 5.4

        bodyfat = max(round(bodyfat, 1), 0)

        if gender == "male":
            if bodyfat < 6:
                category = "必需脂肪水平"
            elif bodyfat < 14:
                category = "运动员水平"
            elif bodyfat < 18:
                category = "健身水平"
            elif bodyfat < 25:
                category = "可接受水平"
            else:
                category = "肥胖"
        else:
            if bodyfat < 14:
                category = "必需脂肪水平"
            elif bodyfat < 21:
                category = "运动员水平"
            elif bodyfat < 25:
                category = "健身水平"
            elif bodyfat < 32:
                category = "可接受水平"
            else:
                category = "肥胖"

        return {
            "bodyfat_percent": bodyfat,
            "category": category,
            "gender": gender,
            "age": age,
            "bmi": round(bmi, 2),
            "summary": f"体脂率: {bodyfat}%, 等级: {category}"
        }

    def _calculate_calorie(self, height: float, weight: float, age: int,
                           gender: str, activity_level: str) -> Dict:
        bmr_result = self._calculate_bmr(height, weight, age, gender)
        bmr = bmr_result["bmr"]

        factor = self.activity_factors.get(activity_level, 1.55)
        label = self.activity_labels.get(activity_level, "中度活动")

        tdee = round(bmr * factor, 0)

        if tdee > bmr + 500:
            goal_suggestion = "当前活动量较高，维持体重需注意补充足够营养"
        elif tdee < bmr + 200:
            goal_suggestion = "当前活动量较低，建议增加运动以提升代谢"
        else:
            goal_suggestion = "活动量适中，保持均衡饮食即可"

        lose_weight = round(tdee - 500, 0)
        gain_weight = round(tdee + 500, 0)

        return {
            "bmr": bmr,
            "tdee": tdee,
            "activity_level": activity_level,
            "activity_label": label,
            "activity_factor": factor,
            "maintain_calories": tdee,
            "lose_weight_calories": lose_weight,
            "gain_weight_calories": gain_weight,
            "goal_suggestion": goal_suggestion,
            "summary": f"每日所需热量: {tdee} kcal ({label})"
        }

    def _calculate_exercise_intensity(self, heart_rate: int, age: int) -> Dict:
        max_hr = 220 - age
        hr_percent = round(heart_rate / max_hr * 100, 1)

        if hr_percent < 50:
            intensity = "极低强度"
            zone = "热身区"
            description = "适合热身和恢复，对心肺提升有限"
        elif hr_percent < 60:
            intensity = "低强度"
            zone = "燃脂区"
            description = "适合脂肪燃烧和基础耐力训练"
        elif hr_percent < 70:
            intensity = "中等强度"
            zone = "有氧区"
            description = "适合心肺功能提升和有氧耐力训练"
        elif hr_percent < 85:
            intensity = "高强度"
            zone = "无氧区"
            description = "适合无氧耐力和速度训练"
        else:
            intensity = "极高强度"
            zone = "极限区"
            description = "仅适合短时间冲刺，不宜长时间维持"

        target_hr_min = round(max_hr * 0.6)
        target_hr_max = round(max_hr * 0.8)

        return {
            "heart_rate": heart_rate,
            "max_heart_rate": max_hr,
            "hr_percent": hr_percent,
            "intensity": intensity,
            "zone": zone,
            "description": description,
            "target_hr_range": f"{target_hr_min} - {target_hr_max} bpm",
            "age": age,
            "summary": f"心率{heart_rate}bpm, {intensity}({zone}), 最大心率{max_hr}"
        }

    def calculate(self, metric_type: str, height: Optional[float] = None,
                  weight: Optional[float] = None, age: Optional[int] = None,
                  gender: str = "male", activity_level: str = "moderate",
                  heart_rate: Optional[int] = None) -> Dict[str, Any]:
        if metric_type not in ["bmi", "bmr", "bodyfat", "calorie", "exercise_intensity"]:
            return {"success": False, "error": f"不支持的指标类型: {metric_type}", "timestamp": datetime.now().isoformat()}

        if height is None or weight is None:
            if metric_type != "exercise_intensity":
                return {"success": False, "error": "需要提供height和weight参数", "timestamp": datetime.now().isoformat()}

        if metric_type in ["bmr", "bodyfat", "calorie"] and age is None:
            return {"success": False, "error": "需要提供age参数", "timestamp": datetime.now().isoformat()}

        if metric_type == "exercise_intensity" and heart_rate is None:
            return {"success": False, "error": "需要提供heart_rate参数", "timestamp": datetime.now().isoformat()}

        cache_key = f"{metric_type}_{height}_{weight}_{age}_{gender}_{activity_level}_{heart_rate}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if metric_type == "bmi":
                data = self._calculate_bmi(height, weight)
            elif metric_type == "bmr":
                data = self._calculate_bmr(height, weight, age, gender)
            elif metric_type == "bodyfat":
                data = self._calculate_bodyfat(height, weight, age, gender)
            elif metric_type == "calorie":
                data = self._calculate_calorie(height, weight, age, gender, activity_level)
            else:
                data = self._calculate_exercise_intensity(heart_rate, age or 25)

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = HealthMetricsTool()

    print("=== BMI计算 ===")
    result = tool.calculate(metric_type="bmi", height=175, weight=70)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 基础代谢率 ===")
    result = tool.calculate(metric_type="bmr", height=175, weight=70, age=25, gender="male")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 卡路里需求 ===")
    result = tool.calculate(metric_type="calorie", height=175, weight=70, age=25, gender="male", activity_level="moderate")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 运动强度 ===")
    result = tool.calculate(metric_type="exercise_intensity", heart_rate=150, age=25)
    print(json.dumps(result, ensure_ascii=False, indent=2))