# 邮件发送Tool

## 简介

邮件发送Tool是一个基于Python的Agent工具组件，用于发送邮件、管理草稿、使用模板批量发送及查询发送状态。当前版本使用Mock模式模拟发送，不实际发送邮件。

## 安装依赖

```bash
pip install -r requirements.txt
```

本工具主要使用Python标准库，无需额外安装第三方依赖。

## 使用方法

```python
from email_sender import EmailSenderTool

tool = EmailSenderTool()

# 发送邮件
result = tool.query(
    query_type="send",
    to="zhangsan@example.com",
    subject="项目进展汇报",
    body="本周项目进展如下：..."
)

# 保存草稿
result = tool.query(
    query_type="draft",
    to="lisi@example.com",
    subject="合同审核通知",
    body="请审核以下合同附件..."
)

# 使用模板发送
result = tool.query(
    query_type="template",
    to="wangwu@example.com",
    template_id="business_invitation",
    template_vars={"name": "王五", "date": "2026-01-15", "project": "智慧城市"}
)

# 批量发送
result = tool.query(
    query_type="batch",
    template_id="meeting_notice",
    batch_list=["zhangsan@example.com", "lisi@example.com"],
    template_vars={"date": "2026-01-20", "topic": "季度评审会"}
)

# 查询发送状态
result = tool.query(
    query_type="status",
    message_id="msg_20260101_001"
)
```

## 返回格式

```json
{
  "success": true,
  "data": {
    "message_id": "msg_20260101_001",
    "status": "sent",
    "to": "zhangsan@example.com",
    "subject": "项目进展汇报"
  },
  "timestamp": "2026-01-01T10:30:00"
}
```

## 支持的查询类型

| query_type | 说明 | 必需参数 |
| :--------- | :--- | :------- |
| send       | 发送邮件 | to, subject, body |
| draft      | 保存草稿 | to, subject, body |
| template   | 模板发送 | to, template_id |
| batch      | 批量发送 | batch_list, template_id |
| status     | 查询状态 | message_id |