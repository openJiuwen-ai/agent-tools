"""测试配置加载模块（YAML/环境变量/dotenv 优先级）"""

from openjiuwentools.infer_router.config.config import Settings, create_settings


def _isolate_config_env(monkeypatch):
    """移除可能影响断言的真实环境变量"""
    for name in ("ENABLE_AUTH", "API_KEY", "LOG_LEVEL", "HOST", "PORT"):
        monkeypatch.delenv(name, raising=False)


def test_yaml_value_overridden_by_env_var_case_insensitive(tmp_path, monkeypatch):
    """YAML 中的键应被任意大小写的同名环境变量覆盖（pydantic-settings 默认大小写不敏感）"""
    _isolate_config_env(monkeypatch)
    # 切换到临时目录，避免读取仓库内真实的 .env
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "enable_auth: false\napi_key: yaml-key\nlog_level: debug\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ENABLE_AUTH", "true")

    settings = Settings.from_yaml(str(config_file))
    assert settings.enable_auth is True
    # 未被环境变量覆盖的键仍来自 YAML
    assert settings.api_key == "yaml-key"
    assert settings.log_level == "debug"


def test_yaml_value_overridden_by_dotenv_file(tmp_path, monkeypatch):
    """YAML 中的键应被 .env 文件覆盖（dotenv 优先级高于 init kwargs）"""
    _isolate_config_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    (tmp_path / ".env").write_text(
        "ENABLE_AUTH=true\nAPI_KEY=dotenv-key\n",
        encoding="utf-8",
    )
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "enable_auth: false\napi_key: yaml-key\nlog_level: debug\n",
        encoding="utf-8",
    )

    settings = Settings.from_yaml(str(config_file))
    assert settings.enable_auth is True
    assert settings.api_key == "dotenv-key"
    assert settings.log_level == "debug"


def test_yaml_value_applies_when_not_overridden(tmp_path, monkeypatch):
    """没有被环境变量/dotenv 覆盖时，YAML 值正常生效"""
    _isolate_config_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "log_level: debug\nport: 9000\n",
        encoding="utf-8",
    )

    settings = Settings.from_yaml(str(config_file))
    assert settings.log_level == "debug"
    assert settings.port == 9000


def test_create_settings_prefers_env_and_dotenv_over_yaml(tmp_path, monkeypatch):
    """server 启动使用的 create_settings 同样遵循 env/dotenv > YAML 的优先级"""
    _isolate_config_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    (tmp_path / ".env").write_text(
        "API_KEY=dotenv-key\n",
        encoding="utf-8",
    )
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "api_key: yaml-key\nlog_level: debug\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LOG_LEVEL", "info")

    cfg = create_settings(str(config_file))
    assert cfg.api_key == "dotenv-key"
    assert cfg.log_level == "info"
