import json
import re
import time
import csv
import io
from datetime import datetime
from typing import Dict, Any, Optional, List


class DatabaseQueryTool:
    def __init__(self):
        self.cache = {}
        self.cache_ttl = 300
        self.mock_tables = {
            "users": {
                "columns": [
                    {"name": "id", "type": "INTEGER", "primary_key": True},
                    {"name": "name", "type": "VARCHAR(50)", "nullable": False},
                    {"name": "email", "type": "VARCHAR(100)", "nullable": True},
                    {"name": "age", "type": "INTEGER", "nullable": True},
                    {"name": "department", "type": "VARCHAR(30)", "nullable": True},
                    {"name": "salary", "type": "DECIMAL(10,2)", "nullable": True}
                ],
                "indexes": [{"name": "idx_email", "columns": ["email"]}],
                "row_count": 1000
            },
            "orders": {
                "columns": [
                    {"name": "id", "type": "INTEGER", "primary_key": True},
                    {"name": "user_id", "type": "INTEGER", "nullable": False},
                    {"name": "product", "type": "VARCHAR(100)", "nullable": False},
                    {"name": "amount", "type": "DECIMAL(10,2)", "nullable": False},
                    {"name": "status", "type": "VARCHAR(20)", "nullable": False},
                    {"name": "created_at", "type": "DATETIME", "nullable": False}
                ],
                "indexes": [{"name": "idx_user_id", "columns": ["user_id"]}],
                "row_count": 5000
            },
            "products": {
                "columns": [
                    {"name": "id", "type": "INTEGER", "primary_key": True},
                    {"name": "name", "type": "VARCHAR(100)", "nullable": False},
                    {"name": "category", "type": "VARCHAR(50)", "nullable": False},
                    {"name": "price", "type": "DECIMAL(10,2)", "nullable": False},
                    {"name": "stock", "type": "INTEGER", "nullable": True}
                ],
                "indexes": [{"name": "idx_category", "columns": ["category"]}],
                "row_count": 500
            }
        }
        self.mock_data = {
            "users": [
                {"id": 1, "name": "张三", "email": "zhangsan@example.com", "age": 28, "department": "技术部", "salary": 15000.00},
                {"id": 2, "name": "李四", "email": "lisi@example.com", "age": 35, "department": "市场部", "salary": 12000.00},
                {"id": 3, "name": "王五", "email": "wangwu@example.com", "age": 42, "department": "技术部", "salary": 20000.00},
                {"id": 4, "name": "赵六", "email": "zhaoliu@example.com", "age": 25, "department": "销售部", "salary": 8000.00},
                {"id": 5, "name": "孙七", "email": "sunqi@example.com", "age": 30, "department": "技术部", "salary": 18000.00},
            ],
            "orders": [
                {"id": 1, "user_id": 1, "product": "笔记本电脑", "amount": 5999.00, "status": "已完成", "created_at": "2026-03-15"},
                {"id": 2, "user_id": 2, "product": "手机", "amount": 3999.00, "status": "已发货", "created_at": "2026-04-20"},
                {"id": 3, "user_id": 3, "product": "显示器", "amount": 1599.00, "status": "待付款", "created_at": "2026-05-10"},
                {"id": 4, "user_id": 1, "product": "键盘", "amount": 299.00, "status": "已完成", "created_at": "2026-03-20"},
                {"id": 5, "user_id": 4, "product": "鼠标", "amount": 99.00, "status": "已取消", "created_at": "2026-04-01"},
            ],
            "products": [
                {"id": 1, "name": "笔记本电脑", "category": "电子产品", "price": 5999.00, "stock": 100},
                {"id": 2, "name": "手机", "category": "电子产品", "price": 3999.00, "stock": 200},
                {"id": 3, "name": "显示器", "category": "电子产品", "price": 1599.00, "stock": 50},
                {"id": 4, "name": "键盘", "category": "配件", "price": 299.00, "stock": 300},
                {"id": 5, "name": "鼠标", "category": "配件", "price": 99.00, "stock": 500},
            ]
        }

    def _check_sql_injection(self, sql: str) -> bool:
        dangerous_patterns = [r';\s*DROP', r';\s*DELETE', r';\s*UPDATE', r';\s*INSERT',
                              r'UNION\s+SELECT', r'--', r'/\*.*\*/']
        for pattern in dangerous_patterns:
            if re.search(pattern, sql, re.IGNORECASE):
                return True
        return False

    def _parse_table_from_sql(self, sql: str) -> Optional[str]:
        match = re.search(r'FROM\s+(\w+)', sql, re.IGNORECASE)
        if match:
            return match.group(1)
        return None

    def _execute_query(self, sql: str) -> Dict:
        if self._check_sql_injection(sql):
            return {"error": "检测到潜在SQL注入风险，查询被拒绝"}

        table_name = self._parse_table_from_sql(sql)
        if not table_name or table_name not in self.mock_data:
            return {"error": f"未找到表: {table_name}"}

        data = self.mock_data[table_name]

        limit_match = re.search(r'LIMIT\s+(\d+)', sql, re.IGNORECASE)
        limit = int(limit_match.group(1)) if limit_match else len(data)

        where_match = re.search(r'WHERE\s+(\w+)\s*=\s*["\']?(\w+)["\']?', sql, re.IGNORECASE)
        if where_match:
            col, val = where_match.group(1), where_match.group(2)
            data = [row for row in data if str(row.get(col, "")) == val]

        columns = [col["name"] for col in self.mock_tables[table_name]["columns"]]
        return {"rows": data[:limit], "row_count": len(data[:limit]), "columns": columns,
                "table": table_name}

    def _execute_stats(self, table_name: str) -> Dict:
        if table_name not in self.mock_data:
            return {"error": f"未找到表: {table_name}"}

        data = self.mock_data[table_name]
        columns = self.mock_tables[table_name]["columns"]

        numeric_cols = [col["name"] for col in columns
                        if col["type"] in ("INTEGER", "DECIMAL(10,2)") and not col.get("primary_key")]

        stats = {}
        for col in numeric_cols:
            values = [row[col] for row in data if col in row and row[col] is not None]
            if values:
                stats[col] = {
                    "count": len(values),
                    "sum": sum(values),
                    "avg": round(sum(values) / len(values), 2),
                    "min": min(values),
                    "max": max(values)
                }

        group_col = None
        for col in columns:
            if col["name"] == "department" or col["name"] == "category":
                group_col = col["name"]
                break

        group_stats = {}
        if group_col:
            groups = {}
            for row in data:
                key = row.get(group_col, "未知")
                if key not in groups:
                    groups[key] = []
                groups[key].append(row)
            for group_key, group_rows in groups.items():
                group_stats[group_key] = {"count": len(group_rows)}

        return {"table": table_name, "total_rows": len(data),
                "numeric_stats": stats, "group_stats": group_stats,
                "summary": f"表{table_name}共{len(data)}行, {len(numeric_cols)}个数值字段"}

    def _execute_schema(self, table_name: str) -> Dict:
        if table_name not in self.mock_tables:
            return {"error": f"未找到表: {table_name}"}

        table_info = self.mock_tables[table_name]
        return {"table_name": table_name, "columns": table_info["columns"],
                "indexes": table_info["indexes"], "row_count": table_info["row_count"],
                "summary": f"表{table_name}有{len(table_info['columns'])}个字段, {len(table_info['indexes'])}个索引"}

    def _execute_export(self, sql: str, export_format: str) -> Dict:
        query_result = self._execute_query(sql)
        if "error" in query_result:
            return query_result

        rows = query_result["rows"]
        columns = query_result["columns"]

        if export_format == "csv":
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in columns})
            csv_content = output.getvalue()
            return {"format": "csv", "data": csv_content, "row_count": len(rows),
                    "summary": f"导出{len(rows)}行数据为CSV格式"}
        else:
            return {"format": "json", "data": json.dumps(rows, ensure_ascii=False),
                    "row_count": len(rows), "summary": f"导出{len(rows)}行数据为JSON格式"}

    def _execute_optimize(self, sql: str) -> Dict:
        suggestions = []

        if not re.search(r'LIMIT', sql, re.IGNORECASE):
            suggestions.append({"severity": "warning", "message": "查询未使用LIMIT，可能返回大量数据"})

        if re.search(r'SELECT\s+\*', sql, re.IGNORECASE):
            suggestions.append({"severity": "info", "message": "使用SELECT *，建议指定具体字段"})

        if not re.search(r'WHERE', sql, re.IGNORECASE):
            suggestions.append({"severity": "warning", "message": "查询未使用WHERE条件，将扫描全表"})

        table_name = self._parse_table_from_sql(sql)
        if table_name and table_name in self.mock_tables:
            indexes = self.mock_tables[table_name]["indexes"]
            if indexes:
                suggestions.append({"severity": "info",
                                    "message": f"表{table_name}有索引: {[idx['name'] for idx in indexes]}"})

        if re.search(r'ORDER\s+BY', sql, re.IGNORECASE) and not re.search(r'INDEX', sql, re.IGNORECASE):
            suggestions.append({"severity": "warning", "message": "ORDER BY字段建议添加索引"})

        return {"suggestions": suggestions, "sql": sql,
                "summary": f"发现{len(suggestions)}条优化建议"}

    def execute(self, query_type: str, sql: Optional[str] = None,
                table_name: Optional[str] = None, export_format: str = "json") -> Dict[str, Any]:
        if query_type not in ["query", "stats", "schema", "export", "optimize"]:
            return {"success": False, "error": f"不支持的操作类型: {query_type}", "timestamp": datetime.now().isoformat()}

        cache_key = f"{query_type}_{sql}_{table_name}_{export_format}"
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                cached_data["from_cache"] = True
                return cached_data

        try:
            if query_type == "query":
                if not sql:
                    return {"success": False, "error": "query类型需要提供sql参数", "timestamp": datetime.now().isoformat()}
                data = self._execute_query(sql)
            elif query_type == "stats":
                if not table_name:
                    return {"success": False, "error": "stats类型需要提供table_name参数", "timestamp": datetime.now().isoformat()}
                data = self._execute_stats(table_name)
            elif query_type == "schema":
                if not table_name:
                    return {"success": False, "error": "schema类型需要提供table_name参数", "timestamp": datetime.now().isoformat()}
                data = self._execute_schema(table_name)
            elif query_type == "export":
                if not sql:
                    return {"success": False, "error": "export类型需要提供sql参数", "timestamp": datetime.now().isoformat()}
                data = self._execute_export(sql, export_format)
            else:
                if not sql:
                    return {"success": False, "error": "optimize类型需要提供sql参数", "timestamp": datetime.now().isoformat()}
                data = self._execute_optimize(sql)

            if "error" in data:
                return {"success": False, "error": data["error"], "timestamp": datetime.now().isoformat()}

            result = {"success": True, "data": data, "timestamp": datetime.now().isoformat()}
            self.cache[cache_key] = (result, time.time())
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = DatabaseQueryTool()

    print("=== 数据查询 ===")
    result = tool.execute(query_type="query", sql="SELECT * FROM users LIMIT 3")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 数据统计 ===")
    result = tool.execute(query_type="stats", table_name="users")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 表结构 ===")
    result = tool.execute(query_type="schema", table_name="orders")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== SQL优化建议 ===")
    result = tool.execute(query_type="optimize", sql="SELECT * FROM users ORDER BY age")
    print(json.dumps(result, ensure_ascii=False, indent=2))