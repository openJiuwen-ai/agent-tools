# -*- coding: utf-8 -*-
"""scrape_router SSRF 防护单元测试（mock DNS/连接，并含真实本地回环集成测试）

覆盖：
- is_blocked_ip 对受限地址的分类
- validate_url_for_ssrf 的 scheme/host 白名单校验
- resolve_and_validate_host_ips 解析校验并固定 IP
- SSRFGuardBackend.connect_tcp 拒绝内网解析、固定 IP 连接、多 IP 回退与真实连接
"""
import asyncio
import ipaddress
import os
import socket
import threading
import unittest
from unittest import mock

import httpcore
import httpx
import pytest
import webscraper_tool.routers.scrape_router as sr


def _addrinfo(ip: str, port: int = 80):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    return (family, socket.SOCK_STREAM, 6, "", (ip, port))


class TestBlockedIp(unittest.TestCase):
    def test_blocked_categories(self):
        for ip in (
            "127.0.0.1", "::1", "10.1.2.3", "192.168.1.1", "172.16.0.9",
            "169.254.1.1", "0.0.0.0", "224.0.0.1", "100.64.0.1", "fe80::1",
            "fc00::1", "255.255.255.255",
        ):
            assert sr.is_blocked_ip(ipaddress.ip_address(ip)), ip

    def test_public_allowed(self):
        for ip in ("8.8.8.8", "1.1.1.1", "93.184.216.34"):
            assert not sr.is_blocked_ip(ipaddress.ip_address(ip)), ip


class TestUrlValidation(unittest.TestCase):
    def test_scheme_blocklist(self):
        for url in ("ftp://example.com/", "file:///etc/passwd", "gopher://x/"):
            with pytest.raises(ValueError):
                sr.validate_url_for_ssrf(url)

    def test_host_required(self):
        with pytest.raises(ValueError):
            sr.validate_url_for_ssrf("http:///path")

    def test_host_allowlist(self):
        sr_env = {"WEB_SCRAPER_ALLOWED_HOSTS": "example.com"}
        with mock.patch.dict(os.environ, sr_env):
            assert sr.validate_url_for_ssrf("http://EXAMPLE.com/a") is None
            assert sr.validate_url_for_ssrf("http://api.example.com/a") is None
            with pytest.raises(ValueError):
                sr.validate_url_for_ssrf("http://evil.com/a")
            # 子域后缀不能伪装成允许域
            with pytest.raises(ValueError):
                sr.validate_url_for_ssrf("http://example.com.evil.com/a")


class TestResolveAndValidate(unittest.TestCase):
    def test_resolves_and_pins_public_ips(self):
        fake = [_addrinfo("93.184.216.34"), _addrinfo("2606:2800:220:1:248:1893:25c8:1946")]
        with mock.patch.object(socket, "getaddrinfo", return_value=fake):
            ips = sr.resolve_and_validate_host_ips("example.com", 80)
        assert ips == ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]

    def test_rejects_private_resolution(self):
        fake = [_addrinfo("10.1.2.3")]
        with mock.patch.object(socket, "getaddrinfo", return_value=fake):
            with pytest.raises(ValueError, match="forbidden"):
                sr.resolve_and_validate_host_ips("rebind.example.com", 80)

    def test_rejects_if_any_result_is_private(self):
        fake = [_addrinfo("93.184.216.34"), _addrinfo("192.168.0.5")]
        with mock.patch.object(socket, "getaddrinfo", return_value=fake):
            with pytest.raises(ValueError, match="forbidden"):
                sr.resolve_and_validate_host_ips("mixed.example.com", 80)

    def test_dns_failure(self):
        with mock.patch.object(
            socket, "getaddrinfo", side_effect=socket.gaierror(1, "nf")
        ):
            with pytest.raises(ValueError, match="failed to resolve"):
                sr.resolve_and_validate_host_ips("nope.example.com", 80)

    def test_async_wrapper_offloads_to_thread(self):
        fake = [_addrinfo("93.184.216.34")]
        with mock.patch.object(socket, "getaddrinfo", return_value=fake) as gi:
            ips = asyncio.run(sr.aresolve_and_validate_host_ips("example.com", 80))
        assert ips == ["93.184.216.34"]
        assert gi.call_count == 1


class TestGuardBackend(unittest.TestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    def test_connects_only_pinned_ip(self):
        fake = [_addrinfo("93.184.216.34")]
        sentinel = object()
        inner = mock.MagicMock(spec=httpcore.AsyncNetworkBackend)
        inner.connect_tcp = mock.AsyncMock(return_value=sentinel)
        with mock.patch.object(socket, "getaddrinfo", return_value=fake):
            backend = sr.SSRFGuardBackend(inner=inner)
            stream = self._run(backend.connect_tcp("example.com", 80, timeout=5.0))
        assert stream is sentinel
        assert inner.connect_tcp.await_count == 1
        # 固定连接到校验过的 IP，而不是再次解析后的未知结果
        args, kwargs = inner.connect_tcp.await_args
        assert args[0] == "93.184.216.34"
        assert args[1] == 80
        assert kwargs.get("timeout") == 5.0

    def test_rejects_private_before_connect(self):
        fake = [_addrinfo("127.0.0.1")]
        inner = mock.MagicMock(spec=httpcore.AsyncNetworkBackend)
        inner.connect_tcp = mock.AsyncMock()
        with mock.patch.object(socket, "getaddrinfo", return_value=fake):
            backend = sr.SSRFGuardBackend(inner=inner)
            with pytest.raises(ValueError, match="forbidden"):
                self._run(backend.connect_tcp("rebind.example.com", 80))
        assert inner.connect_tcp.await_count == 0

    def test_rejects_ip_literal_private_target(self):
        # URL host 本身就是内网 IP 字面量时也必须在连接前拒绝
        inner = mock.MagicMock(spec=httpcore.AsyncNetworkBackend)
        inner.connect_tcp = mock.AsyncMock()
        backend = sr.SSRFGuardBackend(inner=inner)
        with pytest.raises(ValueError):
            self._run(backend.connect_tcp("169.254.169.254", 80))
        assert inner.connect_tcp.await_count == 0

    def test_falls_back_to_next_pinned_ip(self):
        fake = [_addrinfo("93.184.216.34"), _addrinfo("1.1.1.1")]
        sentinel = object()
        calls = []

        async def fake_connect(host, port, **kwargs):
            calls.append(host)
            if host == "93.184.216.34":
                raise httpcore.ConnectError("boom")
            return sentinel

        inner = mock.MagicMock(spec=httpcore.AsyncNetworkBackend)
        inner.connect_tcp = fake_connect
        with mock.patch.object(socket, "getaddrinfo", return_value=fake):
            backend = sr.SSRFGuardBackend(inner=inner)
            stream = self._run(backend.connect_tcp("example.com", 80))
        assert stream is sentinel
        assert calls == ["93.184.216.34", "1.1.1.1"]

    def test_all_attempts_fail_raises_last_error(self):
        fake = [_addrinfo("93.184.216.34")]

        async def always_fail(host, port, **kwargs):
            raise httpcore.ConnectError("down")

        inner = mock.MagicMock(spec=httpcore.AsyncNetworkBackend)
        inner.connect_tcp = always_fail
        with mock.patch.object(socket, "getaddrinfo", return_value=fake):
            backend = sr.SSRFGuardBackend(inner=inner)
            with pytest.raises(httpcore.ConnectError):
                self._run(backend.connect_tcp("example.com", 80))

    def test_real_backend_connects_over_loopback_without_mocking_connect(self):
        """不 mock connect_tcp，使用真实 AnyIOBackend + 本地回环 TCP 服务验证端到端通畅"""
        body = b"<html><body><h1>ok</h1></body></html>"
        raw_response = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/html\r\n"
            + f"Content-Length: {len(body)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
            + body
        )
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _serve_once():
            conn, _ = srv.accept()
            with conn:
                conn.recv(4096)
                conn.sendall(raw_response)

        thread = threading.Thread(target=_serve_once, daemon=True)
        thread.start()

        async def _send():
            # 仅放行 is_blocked_ip 以便访问本地回环测试服务，connect_tcp 走真实 AnyIOBackend
            with mock.patch.object(sr, "is_blocked_ip", return_value=False):
                async with httpx.AsyncClient(
                    transport=sr.GuardedTransport(),
                ) as client:
                    resp = await client.get(f"http://127.0.0.1:{port}/")
                    return resp.status_code, resp.text

        try:
            status, text = self._run(_send())
        finally:
            thread.join(timeout=2.0)
            srv.close()

        assert status == 200
        assert "<h1>ok</h1>" in text


if __name__ == "__main__":
    unittest.main()
