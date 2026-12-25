import json
import re
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List


class EmailSenderTool:
    """邮件发送工具，支持发送、草稿、模板、批量发送和状态查询"""

    def __init__(self):
        # 草稿存储
        self.drafts: Dict[str, Dict] = {}
        # 模板存储
        self.templates: Dict[str, Dict] = {}
        # 发送记录存储
        self.send_records: Dict[str, Dict] = {}
        # 邮箱地址正则校验
        self.email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
        # 初始化内置模板
        self._init_builtin_templates()

    def _init_builtin_templates(self):
        """初始化内置邮件模板"""
        self.templates = {
            "business_invitation": {
                "name": "商务邀请函",
                "subject": "{{project}}项目合作邀请",
                "body": (
                    "尊敬的{{name}}：\n\n"
                    "我们诚挚邀请您参与{{project}}项目的合作洽谈。\n"
                    "会议时间：{{date}}\n"
                    "会议地点：公司总部3号会议室\n\n"
                    "期待您的莅临！\n\n"
                    "此致\n敬礼"
                )
            },
            "meeting_notice": {
                "name": "会议通知",
                "subject": "会议通知：{{topic}}",
                "body": (
                    "各位同事：\n\n"
                    "兹定于{{date}}召开{{topic}}，请准时参加。\n"
                    "会议地点：公司总部1号会议室\n\n"
                    "请提前准备相关材料。\n\n"
                    "行政部"
                )
            },
            "weekly_report": {
                "name": "周报模板",
                "subject": "周报 - {{name}} - {{date}}",
                "body": (
                    "{{name}}的周报（{{date}}）\n\n"
                    "一、本周工作进展：\n{{progress}}\n\n"
                    "二、下周工作计划：\n{{plan}}\n\n"
                    "三、需要协调的问题：\n{{issues}}"
                )
            },
            "approval_notice": {
                "name": "审批结果通知",
                "subject": "审批结果通知：{{item}}",
                "body": (
                    "尊敬的{{name}}：\n\n"
                    "您提交的{{item}}审批申请，审批结果为：{{result}}。\n"
                    "审批意见：{{comment}}\n\n"
                    "如有疑问，请联系审批人。"
                )
            },
            "marketing_promo": {
                "name": "营销推广邮件",
                "subject": "限时优惠：{{product}}",
                "body": (
                    "亲爱的{{name}}：\n\n"
                    "{{product}}限时优惠活动开始啦！\n"
                    "优惠力度：{{discount}}\n"
                    "活动时间：{{start_date}} 至 {{end_date}}\n\n"
                    "立即点击参与，名额有限！"
                )
            }
        }

    def _validate_email(self, email: str) -> bool:
        """校验邮箱地址格式"""
        return bool(self.email_pattern.match(email.strip()))

    def _parse_emails(self, email_str: str) -> List[str]:
        """解析多个邮箱地址（逗号分隔）"""
        if not email_str:
            return []
        emails = [e.strip() for e in email_str.split(",") if e.strip()]
        return emails

    def _validate_all_emails(self, emails: List[str]) -> Optional[str]:
        """校验邮箱列表，返回第一个无效邮箱或None"""
        for email in emails:
            if not self._validate_email(email):
                return email
        return None

    def _render_template(self, template_id: str, template_vars: Dict) -> Dict[str, str]:
        """渲染模板，返回subject和body"""
        if template_id not in self.templates:
            raise ValueError(f"模板不存在: {template_id}")

        template = self.templates[template_id]
        subject = template["subject"]
        body = template["body"]

        # 替换模板变量
        if template_vars:
            for key, value in template_vars.items():
                placeholder = "{{" + key + "}}"
                subject = subject.replace(placeholder, str(value))
                body = body.replace(placeholder, str(value))

        return {"subject": subject, "body": body}

    def _generate_message_id(self) -> str:
        """生成唯一的邮件消息ID"""
        date_str = datetime.now().strftime("%Y%m%d")
        unique_id = uuid.uuid4().hex[:8]
        return f"msg_{date_str}_{unique_id}"

    def _mock_send(self, to: List[str], subject: str, body: str,
                   cc: List[str] = None, bcc: List[str] = None) -> Dict[str, Any]:
        """模拟邮件发送（不实际发送，仅返回模拟结果）"""
        message_id = self._generate_message_id()

        record = {
            "message_id": message_id,
            "status": "sent",
            "to": to,
            "cc": cc or [],
            "bcc": bcc or [],
            "subject": subject,
            "body_length": len(body),
            "send_time": datetime.now().isoformat(),
            "provider": "mock_sender"
        }

        self.send_records[message_id] = record
        return record

    def _handle_send(self, to: str, subject: str, body: str,
                     cc: str = None, bcc: str = None) -> Dict[str, Any]:
        """处理发送邮件请求"""
        if not to:
            return {"success": False, "error": "收件人不能为空",
                    "timestamp": datetime.now().isoformat()}
        if not subject:
            return {"success": False, "error": "邮件主题不能为空",
                    "timestamp": datetime.now().isoformat()}
        if not body:
            return {"success": False, "error": "邮件正文不能为空",
                    "timestamp": datetime.now().isoformat()}

        to_list = self._parse_emails(to)
        invalid = self._validate_all_emails(to_list)
        if invalid:
            return {"success": False, "error": f"无效的收件人邮箱: {invalid}",
                    "timestamp": datetime.now().isoformat()}

        cc_list = self._parse_emails(cc) if cc else []
        bcc_list = self._parse_emails(bcc) if bcc else []

        if cc_list:
            invalid = self._validate_all_emails(cc_list)
            if invalid:
                return {"success": False, "error": f"无效的抄送人邮箱: {invalid}",
                        "timestamp": datetime.now().isoformat()}

        if bcc_list:
            invalid = self._validate_all_emails(bcc_list)
            if invalid:
                return {"success": False, "error": f"无效的密送人邮箱: {invalid}",
                        "timestamp": datetime.now().isoformat()}

        try:
            record = self._mock_send(to_list, subject, body, cc_list, bcc_list)
            return {"success": True, "data": record,
                    "timestamp": datetime.now().isoformat()}
        except Exception as e:
            return {"success": False, "error": str(e),
                    "timestamp": datetime.now().isoformat()}

    def _handle_draft(self, to: str = None, subject: str = None, body: str = None,
                      cc: str = None, bcc: str = None,
                      draft_id: str = None) -> Dict[str, Any]:
        """处理草稿保存或更新请求"""
        if draft_id and draft_id in self.drafts:
            # 更新已有草稿
            draft = self.drafts[draft_id]
            if to:
                draft["to"] = self._parse_emails(to)
            if subject:
                draft["subject"] = subject
            if body:
                draft["body"] = body
            if cc:
                draft["cc"] = self._parse_emails(cc)
            if bcc:
                draft["bcc"] = self._parse_emails(bcc)
            draft["updated_time"] = datetime.now().isoformat()
            return {"success": True, "data": draft,
                    "timestamp": datetime.now().isoformat()}

        # 创建新草稿
        draft_id = f"draft_{uuid.uuid4().hex[:8]}"
        to_list = self._parse_emails(to) if to else []
        cc_list = self._parse_emails(cc) if cc else []
        bcc_list = self._parse_emails(bcc) if bcc else []

        draft = {
            "draft_id": draft_id,
            "to": to_list,
            "cc": cc_list,
            "bcc": bcc_list,
            "subject": subject or "",
            "body": body or "",
            "created_time": datetime.now().isoformat(),
            "updated_time": datetime.now().isoformat()
        }
        self.drafts[draft_id] = draft
        return {"success": True, "data": draft,
                "timestamp": datetime.now().isoformat()}

    def _handle_template(self, to: str, template_id: str,
                         template_vars: Dict = None,
                         cc: str = None, bcc: str = None) -> Dict[str, Any]:
        """处理模板发送请求"""
        if not to:
            return {"success": False, "error": "收件人不能为空",
                    "timestamp": datetime.now().isoformat()}
        if not template_id:
            return {"success": False, "error": "模板ID不能为空",
                    "timestamp": datetime.now().isoformat()}

        to_list = self._parse_emails(to)
        invalid = self._validate_all_emails(to_list)
        if invalid:
            return {"success": False, "error": f"无效的收件人邮箱: {invalid}",
                    "timestamp": datetime.now().isoformat()}

        try:
            rendered = self._render_template(template_id, template_vars or {})
            cc_list = self._parse_emails(cc) if cc else []
            bcc_list = self._parse_emails(bcc) if bcc else []

            record = self._mock_send(
                to_list, rendered["subject"], rendered["body"],
                cc_list, bcc_list
            )
            record["template_id"] = template_id
            return {"success": True, "data": record,
                    "timestamp": datetime.now().isoformat()}
        except ValueError as e:
            return {"success": False, "error": str(e),
                    "timestamp": datetime.now().isoformat()}
        except Exception as e:
            return {"success": False, "error": str(e),
                    "timestamp": datetime.now().isoformat()}

    def _handle_batch(self, batch_list: List[str], template_id: str,
                      template_vars: Dict = None) -> Dict[str, Any]:
        """处理批量发送请求"""
        if not batch_list:
            return {"success": False, "error": "批量发送列表不能为空",
                    "timestamp": datetime.now().isoformat()}
        if not template_id:
            return {"success": False, "error": "模板ID不能为空",
                    "timestamp": datetime.now().isoformat()}

        # 校验所有收件人邮箱
        for email in batch_list:
            if not self._validate_email(email):
                return {"success": False, "error": f"无效的收件人邮箱: {email}",
                        "timestamp": datetime.now().isoformat()}

        try:
            results = []
            for email in batch_list:
                rendered = self._render_template(template_id, template_vars or {})
                record = self._mock_send(
                    [email], rendered["subject"], rendered["body"]
                )
                record["template_id"] = template_id
                results.append(record)

            return {
                "success": True,
                "data": {
                    "total": len(results),
                    "sent": len(results),
                    "failed": 0,
                    "details": results
                },
                "timestamp": datetime.now().isoformat()
            }
        except ValueError as e:
            return {"success": False, "error": str(e),
                    "timestamp": datetime.now().isoformat()}
        except Exception as e:
            return {"success": False, "error": str(e),
                    "timestamp": datetime.now().isoformat()}

    def _handle_status(self, message_id: str) -> Dict[str, Any]:
        """处理发送状态查询请求"""
        if not message_id:
            return {"success": False, "error": "消息ID不能为空",
                    "timestamp": datetime.now().isoformat()}

        if message_id not in self.send_records:
            return {"success": False, "error": f"未找到消息记录: {message_id}",
                    "timestamp": datetime.now().isoformat()}

        record = self.send_records[message_id]
        return {"success": True, "data": record,
                "timestamp": datetime.now().isoformat()}

    def query(self, query_type: str, to: str = None, subject: str = None,
              body: str = None, cc: str = None, bcc: str = None,
              template_id: str = None, draft_id: str = None,
              batch_list: List[str] = None, template_vars: Dict = None,
              message_id: str = None) -> Dict[str, Any]:
        """
        邮件发送工具主入口

        参数:
            query_type: 操作类型 (send/draft/template/batch/status)
            to: 收件人邮箱（逗号分隔多个）
            subject: 邮件主题
            body: 邮件正文
            cc: 抄送人邮箱（逗号分隔多个）
            bcc: 密送人邮箱（逗号分隔多个）
            template_id: 模板ID
            draft_id: 草稿ID
            batch_list: 批量发送收件人列表
            template_vars: 模板变量键值对
            message_id: 邮件消息ID（查询状态用）
        """
        if not query_type:
            return {"success": False, "error": "操作类型不能为空",
                    "timestamp": datetime.now().isoformat()}

        if query_type not in ["send", "draft", "template", "batch", "status"]:
            return {"success": False, "error": f"不支持的操作类型: {query_type}",
                    "timestamp": datetime.now().isoformat()}

        if query_type == "send":
            return self._handle_send(to, subject, body, cc, bcc)
        elif query_type == "draft":
            return self._handle_draft(to, subject, body, cc, bcc, draft_id)
        elif query_type == "template":
            return self._handle_template(to, template_id, template_vars, cc, bcc)
        elif query_type == "batch":
            return self._handle_batch(batch_list, template_id, template_vars)
        elif query_type == "status":
            return self._handle_status(message_id)

    def list_templates(self) -> Dict[str, Any]:
        """列出所有可用模板"""
        template_list = []
        for tid, tmpl in self.templates.items():
            template_list.append({
                "template_id": tid,
                "name": tmpl["name"],
                "subject": tmpl["subject"],
                "variables": re.findall(r'{{(\w+)}}', tmpl["subject"] + tmpl["body"])
            })
        return {"success": True, "data": {"templates": template_list},
                "timestamp": datetime.now().isoformat()}

    def add_template(self, template_id: str, name: str, subject: str, body: str) -> Dict[str, Any]:
        """添加自定义模板"""
        if not template_id or not name or not subject or not body:
            return {"success": False, "error": "模板ID、名称、主题和正文都不能为空",
                    "timestamp": datetime.now().isoformat()}

        if template_id in self.templates:
            return {"success": False, "error": f"模板已存在: {template_id}",
                    "timestamp": datetime.now().isoformat()}

        self.templates[template_id] = {
            "name": name,
            "subject": subject,
            "body": body
        }
        return {"success": True, "data": {"template_id": template_id, "name": name},
                "timestamp": datetime.now().isoformat()}

    def list_drafts(self) -> Dict[str, Any]:
        """列出所有草稿"""
        return {"success": True, "data": {"drafts": list(self.drafts.values())},
                "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    tool = EmailSenderTool()

    print("=== 发送邮件 ===")
    result = tool.query(
        query_type="send",
        to="zhangsan@example.com",
        subject="项目进展汇报",
        body="本周项目进展如下：1. 完成需求分析 2. 开始编码开发 3. 下周进入测试阶段"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 发送邮件（含抄送和密送）===")
    result = tool.query(
        query_type="send",
        to="zhangsan@example.com",
        cc="lisi@example.com,wangwu@example.com",
        bcc="boss@example.com",
        subject="季度评审会议通知",
        body="请各位准时参加季度评审会议，时间：本周五下午2点"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 保存草稿 ===")
    result = tool.query(
        query_type="draft",
        to="client@example.com",
        subject="合作提案（草稿）",
        body="关于智慧城市项目的合作提案，待完善..."
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    draft_id = result.get("data", {}).get("draft_id", "")

    print("\n=== 模板发送 ===")
    result = tool.query(
        query_type="template",
        to="partner@example.com",
        template_id="business_invitation",
        template_vars={"name": "合作伙伴", "date": "2026-01-15", "project": "智慧城市"}
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 批量发送 ===")
    result = tool.query(
        query_type="batch",
        template_id="meeting_notice",
        batch_list=["zhangsan@example.com", "lisi@example.com", "wangwu@example.com"],
        template_vars={"date": "2026-01-20", "topic": "季度评审会"}
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 查询发送状态 ===")
    # 使用前面发送邮件返回的message_id
    msg_id = tool.query(
        query_type="send",
        to="test@example.com",
        subject="测试邮件",
        body="这是一封测试邮件"
    ).get("data", {}).get("message_id", "")
    result = tool.query(query_type="status", message_id=msg_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 列出所有模板 ===")
    result = tool.list_templates()
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 列出所有草稿 ===")
    result = tool.list_drafts()
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 错误处理测试 ===")
    result = tool.query(query_type="send", to="invalid_email", subject="测试", body="测试")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    result = tool.query(query_type="status", message_id="nonexistent_id")
    print(json.dumps(result, ensure_ascii=False, indent=2))