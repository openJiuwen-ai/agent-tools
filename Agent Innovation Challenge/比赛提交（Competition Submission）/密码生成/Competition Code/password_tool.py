import json
import random
import string
import re
import time
import hashlib
from datetime import datetime
from typing import Dict, Any, Optional


class PasswordTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 300

        self.common_passwords = {
            "123456", "password", "12345678", "qwerty", "123456789",
            "12345", "1234", "111111", "1234567", "dragon",
            "abc123", "000000", "letmein", "admin", "welcome",
            "monkey", "login", "passw0rd", "master", "hello",
            "123abc", "654321", "superman", "qwerty123", "password1"
        }

        self.confusing_chars = {'0', 'O', '1', 'l', 'I', '|'}

        self.weak_patterns = [
            (r'^\d+$', "纯数字密码"),
            (r'^[a-z]+$', "纯小写字母密码"),
            (r'^[A-Z]+$', "纯大写字母密码"),
            (r'(.)\1{2,}', "连续重复字符"),
            (r'(0123|1234|2345|3456|4567|5678|6789|abcd|qwer|asdf)', "连续序列"),
            (r'(19\d{2}|20\d{2})', "包含年份"),
        ]

    def _generate_password(self, options: Optional[Dict] = None) -> Dict:
        if options is None:
            options = {}

        length = max(8, min(128, options.get("length", 16)))
        use_uppercase = options.get("uppercase", True)
        use_lowercase = options.get("lowercase", True)
        use_numbers = options.get("numbers", True)
        use_symbols = options.get("symbols", True)
        exclude_confusing = options.get("exclude_confusing", True)

        char_sets = []
        required = []

        if use_lowercase:
            chars = string.ascii_lowercase
            if exclude_confusing:
                chars = chars.replace('l', '').replace('o', '')
            char_sets.append(chars)
            required.append(random.choice(chars))

        if use_uppercase:
            chars = string.ascii_uppercase
            if exclude_confusing:
                chars = chars.replace('O', '').replace('I', '')
            char_sets.append(chars)
            required.append(random.choice(chars))

        if use_numbers:
            chars = string.digits
            if exclude_confusing:
                chars = chars.replace('0', '').replace('1', '')
            char_sets.append(chars)
            required.append(random.choice(chars))

        if use_symbols:
            chars = "!@#$%^&*()-_=+[]{}|;:,.<>?"
            char_sets.append(chars)
            required.append(random.choice(chars))

        if not char_sets:
            return {"error": "至少需要选择一种字符集"}

        all_chars = ''.join(char_sets)
        remaining_length = length - len(required)
        password_chars = required + [random.choice(all_chars) for _ in range(remaining_length)]
        random.shuffle(password_chars)
        password = ''.join(password_chars)

        entropy = len(all_chars) ** length
        entropy_bits = 0
        temp = entropy
        while temp > 1:
            entropy_bits += 1
            temp /= 2

        return {
            "generated_password": password,
            "length": length,
            "character_sets": {
                "uppercase": use_uppercase, "lowercase": use_lowercase,
                "numbers": use_numbers, "symbols": use_symbols
            },
            "entropy_bits": entropy_bits,
            "estimated_crack_time": self._estimate_crack_time(entropy_bits),
            "summary": f"生成{length}位密码, 熵值{entropy_bits}位"
        }

    def _estimate_crack_time(self, entropy_bits: int) -> str:
        guesses_per_second = 10**10
        total_guesses = 2 ** entropy_bits
        seconds = total_guesses / guesses_per_second

        if seconds < 1:
            return "瞬间"
        elif seconds < 60:
            return f"{round(seconds)}秒"
        elif seconds < 3600:
            return f"{round(seconds/60)}分钟"
        elif seconds < 86400:
            return f"{round(seconds/3600)}小时"
        elif seconds < 31536000:
            return f"{round(seconds/86400)}天"
        elif seconds < 31536000 * 100:
            return f"{round(seconds/31536000)}年"
        else:
            return "超过100年"

    def _validate_strength(self, password: str) -> Dict:
        if not password:
            return {"error": "密码不能为空"}

        score = 0
        issues = []
        suggestions = []

        length_score = min(len(password) * 4, 40)
        score += length_score

        has_lower = bool(re.search(r'[a-z]', password))
        has_upper = bool(re.search(r'[A-Z]', password))
        has_number = bool(re.search(r'\d', password))
        has_symbol = bool(re.search(r'[^a-zA-Z\d]', password))

        diversity_count = sum([has_lower, has_upper, has_number, has_symbol])
        diversity_score = diversity_count * 8
        score += diversity_score

        if not has_lower:
            issues.append("缺少小写字母")
            suggestions.append("添加小写字母")
        if not has_upper:
            issues.append("缺少大写字母")
            suggestions.append("添加大写字母")
        if not has_number:
            issues.append("缺少数字")
            suggestions.append("添加数字")
        if not has_symbol:
            issues.append("缺少特殊符号")
            suggestions.append("添加特殊符号")

        for pattern, desc in self.weak_patterns:
            if re.search(pattern, password):
                score -= 10
                issues.append(desc)
                suggestions.append(f"避免{desc}")

        if len(password) < 8:
            score -= 15
            issues.append("密码长度不足8位")
            suggestions.append("增加密码长度至12位以上")
        elif len(password) < 12:
            score -= 5
            issues.append("密码长度偏短")
            suggestions.append("增加密码长度至12位以上")

        if password.lower() in self.common_passwords:
            score = max(score - 30, 0)
            issues.append("常见弱密码")
            suggestions.append("更换为非常见密码")

        unique_chars = len(set(password))
        if unique_chars < len(password) * 0.5:
            score -= 10
            issues.append("重复字符过多")

        score = max(0, min(100, score))

        if score < 30:
            level = "极弱"
        elif score < 50:
            level = "弱"
        elif score < 70:
            level = "中等"
        elif score < 85:
            level = "强"
        else:
            level = "极强"

        return {
            "strength_score": score,
            "strength_level": level,
            "password_length": len(password),
            "character_diversity": diversity_count,
            "has_lowercase": has_lower, "has_uppercase": has_upper,
            "has_number": has_number, "has_symbol": has_symbol,
            "unique_char_ratio": round(unique_chars / max(len(password), 1), 2),
            "issues": issues,
            "summary": f"密码强度: {level}({score}/100), {len(issues)}个问题"
        }

    def _check_leak(self, password: str) -> Dict:
        sha1 = hashlib.sha1(password.encode()).hexdigest().upper()
        prefix = sha1[:5]
        suffix = sha1[5:]

        is_common = password.lower() in self.common_passwords
        is_leaked = is_common or len(password) < 6

        leak_sources = []
        if is_common:
            leak_sources.append("常见密码字典")
        if len(password) < 6:
            leak_sources.append("短密码易被暴力破解")

        risk_level = "高" if is_leaked else "低"

        return {
            "is_leaked": is_leaked,
            "risk_level": risk_level,
            "sha1_prefix": prefix,
            "leak_sources": leak_sources,
            "recommendation": "立即更换密码" if is_leaked else "密码暂未发现泄露",
            "summary": f"泄露风险: {risk_level}"
        }

    def _get_policy(self) -> Dict:
        return {
            "min_length": 12,
            "max_length": 128,
            "require_uppercase": True,
            "require_lowercase": True,
            "require_number": True,
            "require_symbol": True,
            "min_unique_chars": 6,
            "max_repeat_chars": 3,
            "forbidden_patterns": ["连续序列", "重复字符", "常见密码"],
            "password_expiry_days": 90,
            "history_count": 5,
            "summary": "标准企业密码策略: 最少12位, 包含大小写+数字+符号"
        }

    def _suggest_improvement(self, password: str) -> Dict:
        validation = self._validate_strength(password)
        if "error" in validation:
            return validation

        suggestions = validation.get("issues", [])
        improved_example = list(password)

        if len(password) < 12:
            improved_example.extend(['K', '9', '#', 'm', 'P', '2'])
        if not re.search(r'[A-Z]', password):
            improved_example.append(random.choice(string.ascii_uppercase))
        if not re.search(r'[a-z]', password):
            improved_example.append(random.choice(string.ascii_lowercase))
        if not re.search(r'\d', password):
            improved_example.append(random.choice(string.digits))
        if not re.search(r'[^a-zA-Z\d]', password):
            improved_example.append(random.choice("!@#$%^&*"))

        random.shuffle(improved_example)
        improved_password = ''.join(improved_example[:max(16, len(password))])

        improved_validation = self._validate_strength(improved_password)

        return {
            "original_score": validation["strength_score"],
            "original_level": validation["strength_level"],
            "issues": suggestions,
            "improved_example": improved_password,
            "improved_score": improved_validation["strength_score"],
            "improved_level": improved_validation["strength_level"],
            "improvement_delta": improved_validation["strength_score"] - validation["strength_score"],
            "summary": f"密码强度可从{validation['strength_level']}提升至{improved_validation['strength_level']}"
        }

    def execute(self, action: str, password: Optional[str] = None,
                options: Optional[Dict] = None) -> Dict[str, Any]:
        if action not in ["generate", "validate", "check_leak", "policy", "suggest"]:
            return {"success": False, "error": f"不支持的操作: {action}", "timestamp": datetime.now().isoformat()}

        cache_key = f"{action}_{hash(password or '')}_{json.dumps(options)}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if action == "generate":
                data = self._generate_password(options)
            elif action == "validate":
                if not password:
                    return {"success": False, "error": "validate需要提供password", "timestamp": datetime.now().isoformat()}
                data = self._validate_strength(password)
            elif action == "check_leak":
                if not password:
                    return {"success": False, "error": "check_leak需要提供password", "timestamp": datetime.now().isoformat()}
                data = self._check_leak(password)
            elif action == "policy":
                data = self._get_policy()
            else:
                if not password:
                    return {"success": False, "error": "suggest需要提供password", "timestamp": datetime.now().isoformat()}
                data = self._suggest_improvement(password)

            if "error" in data:
                return {"success": False, "error": data["error"], "timestamp": datetime.now().isoformat()}

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = PasswordTool()

    print("=== 生成密码 ===")
    result = tool.execute(action="generate", options={"length": 16})
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 验证密码强度 ===")
    result = tool.execute(action="validate", password="MyP@ssw0rd123")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 泄露检测 ===")
    result = tool.execute(action="check_leak", password="123456")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 改进建议 ===")
    result = tool.execute(action="suggest", password="abc123")
    print(json.dumps(result, ensure_ascii=False, indent=2))