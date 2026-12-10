from __future__ import annotations

import importlib.util
import json

import pytest

pytest.importorskip("mcp")

from _mcp_fakes import PagedRetriever  # noqa: E402

from pyrlm_runtime.adapters import FakeAdapter, GenericChatAdapter  # noqa: E402
from pyrlm_runtime.mcp_server.config import (  # noqa: E402
    ConfigError,
    Secrets,
    ServerConfig,
    build_adapter,
    build_retriever,
)

P = "PYRLM_MCP_"


class TestFromEnv:
    def test_defaults_with_empty_environment(self):
        config = ServerConfig.from_env({})

        assert config == ServerConfig()
        assert config.transport == "stdio"
        assert config.host == "127.0.0.1"
        assert config.default_search_mode == "hybrid"

    def test_parses_lists_booleans_numbers_and_json(self):
        config = ServerConfig.from_env(
            {
                P + "TRANSPORT": "streamable-http",
                P + "PORT": "9001",
                P + "ALLOWED_HOSTS": "mcp.example.com, mcp.example.com:*",
                P + "ALLOW_UNAUTHENTICATED": "1",
                P + "SEARCH_MODES": "lexical,hybrid",
                P + "MAX_TOP_K": "7",
                P + "METADATA_DENYLIST": "ssn",
                P + "FILTERABLE_FIELDS": "year,doc_id",
                P + "BASE_FILTERS": '{"tenant": "acme"}',
            }
        )

        assert config.transport == "streamable-http"
        assert config.port == 9001
        assert config.allowed_hosts == ("mcp.example.com", "mcp.example.com:*")
        assert config.allow_unauthenticated is True
        assert config.search_modes == ("lexical", "hybrid")
        assert config.default_search_mode == "lexical"
        assert config.max_top_k == 7
        assert config.metadata_denylist == ("ssn",)
        assert config.filterable_fields == ("year", "doc_id")
        assert config.base_filters == {"tenant": "acme"}

    @pytest.mark.parametrize(
        "name, value",
        [
            ("TRANSPORT", "sse"),
            ("PORT", "eighty"),
            ("SEARCH_MODES", "fuzzy"),
            ("ALLOW_UNAUTHENTICATED", "maybe"),
            ("BASE_FILTERS", "[1, 2]"),
            ("BASE_FILTERS", "{not json"),
            ("MAX_TOP_K", "0"),
        ],
    )
    def test_invalid_values_raise_config_error(self, name, value):
        with pytest.raises(ConfigError):
            ServerConfig.from_env({P + name: value})

    def test_empty_filterable_fields_allows_no_filter_key(self):
        assert ServerConfig.from_env({P + "FILTERABLE_FIELDS": ""}).filterable_fields == ()

    def test_elasticsearch_without_embedding_model_publishes_lexical_only(self):
        config = ServerConfig.from_env({P + "ES_HOST": "http://es:9200", P + "ES_INDEX": "docs"})

        assert config.elasticsearch is not None
        assert config.elasticsearch.index == "docs"
        assert config.search_modes == ("lexical",)

    def test_elasticsearch_with_embedding_model_keeps_every_mode(self):
        config = ServerConfig.from_env(
            {
                P + "ES_HOST": "http://es:9200",
                P + "ES_INDEX": "docs",
                P + "EMBEDDING_MODEL": "text-embedding-3-small",
            }
        )

        assert config.search_modes == ("hybrid", "lexical", "semantic")

    def test_es_host_without_index_is_rejected(self):
        with pytest.raises(ConfigError, match="ES_INDEX"):
            ServerConfig.from_env({P + "ES_HOST": "http://es:9200"})

    def test_elasticsearch_and_factory_are_exclusive(self):
        with pytest.raises(ConfigError):
            ServerConfig.from_env(
                {
                    P + "ES_HOST": "http://es:9200",
                    P + "ES_INDEX": "docs",
                    P + "RETRIEVER_FACTORY": "_mcp_fakes:make_retriever",
                }
            )


class TestLLMConfig:
    def test_no_llm_by_default(self):
        assert build_adapter(ServerConfig.from_env({})) is None

    def test_llm_model_alone_selects_openai_compat(self):
        config = ServerConfig.from_env({P + "LLM_MODEL": "gpt-x"})

        assert config.llm_provider == "openai_compat"

    def test_parses_deep_search_settings(self):
        config = ServerConfig.from_env(
            {
                P + "DEEP_SEARCH_DEFAULT_EFFORT": "medium",
                P + "DEEP_SEARCH_MAX_EFFORT": "high",
                P + "DEEP_SEARCH_TIMEOUT_S": "12.5",
                P + "MAX_CONCURRENT_DEEP_SEARCH": "2",
                P + "LLM_CALL_TIMEOUT_S": "7",
                P + "CACHE_DIR": "/tmp/cache",
                P + "REWRITE_PROMPT_FILE": "/etc/prompt.txt",
            }
        )

        assert config.deep_search_default_effort == "medium"
        assert config.deep_search_max_effort == "high"
        assert config.deep_search_timeout_s == 12.5
        assert config.max_concurrent_deep_search == 2
        assert config.llm_call_timeout_s == 7
        assert config.cache_dir == "/tmp/cache"
        assert config.rewrite_prompt_file == "/etc/prompt.txt"

    def test_deep_search_defaults(self):
        config = ServerConfig()

        assert config.deep_search_default_effort == "low"
        assert config.deep_search_max_effort == "medium"
        assert config.deep_search_timeout_s == 90
        assert config.max_concurrent_deep_search == 4
        assert config.cache_dir is None

    @pytest.mark.parametrize(
        "env",
        [
            {P + "DEEP_SEARCH_DEFAULT_EFFORT": "extreme"},
            {P + "DEEP_SEARCH_DEFAULT_EFFORT": "high"},
            {P + "MAX_CONCURRENT_DEEP_SEARCH": "0"},
            {P + "DEEP_SEARCH_TIMEOUT_S": "0"},
            {P + "LLM_PROVIDER": "vertex_ai", P + "LLM_MODEL": "m"},
            {P + "LLM_PROVIDER": "openai_compat"},
            {
                P + "LLM_PROVIDER": "openai_compat",
                P + "LLM_MODEL": "m",
                P + "ADAPTER_FACTORY": "x:y",
            },
        ],
    )
    def test_invalid_llm_settings_raise_config_error(self, env):
        with pytest.raises(ConfigError):
            ServerConfig.from_env(env)

    def test_base_url_is_read_only_from_the_prefixed_variable(self):
        ambient = {"OPENAI_BASE_URL": "http://openai", "LLM_BASE_URL": "http://llm"}

        assert ServerConfig.from_env(ambient).llm_base_url == "https://api.openai.com/v1"
        assert (
            ServerConfig.from_env({**ambient, P + "LLM_BASE_URL": "http://mine"}).llm_base_url
            == "http://mine"
        )

    def test_openai_compat_makes_one_attempt_per_call_with_the_configured_timeout(self):
        config = ServerConfig(llm_provider="openai_compat", llm_model="m", llm_call_timeout_s=7)

        adapter = build_adapter(config, Secrets(llm_api_key="sk-SECRET"))

        assert isinstance(adapter, GenericChatAdapter)
        assert adapter.max_retries == 0
        assert adapter.timeout == 7
        assert adapter.model == "m"
        adapter.close()

    def test_adapter_factory_builds_the_adapter(self):
        adapter = build_adapter(ServerConfig(adapter_factory="_mcp_fakes:make_llm"))

        assert isinstance(adapter, FakeAdapter)

    def test_adapter_factory_returning_a_non_adapter_is_rejected(self):
        with pytest.raises(ConfigError, match="complete"):
            build_adapter(ServerConfig(adapter_factory="_mcp_fakes:make_not_a_retriever"))


class TestRunConfig:
    def test_rlm_run_is_off_by_default_and_monty_only(self):
        config = ServerConfig()

        assert config.rlm_run_enabled is False
        assert config.repl_backend == "monty"
        assert config.allow_unsafe_python_repl is False
        assert config.max_query_chars == 10_000

    def test_parses_rlm_run_settings(self):
        config = ServerConfig.from_env(
            {
                P + "RLM_RUN": "1",
                P + "RLM_FACTORY": "_run_fakes:make_rlm",
                P + "RLM_MAX_STEPS": "4",
                P + "RLM_MAX_SUBCALLS": "9",
                P + "RLM_MAX_TOTAL_TOKENS": "1000",
                P + "RLM_PARALLEL_SUBCALLS": "true",
                P + "RLM_TIMEOUT_S": "30",
                P + "RLM_SYNC_WAIT_S": "0.5",
                P + "RLM_STATUS_MAX_WAIT_S": "5",
                P + "RUN_LEASE_S": "10",
                P + "RUN_TTL_S": "20",
                P + "RLM_CELL_TIMEOUT_S": "3",
                P + "MAX_CONTEXT_CHARS": "100",
                P + "MAX_QUERY_CHARS": "50",
                P + "MAX_CONCURRENT_RUNS": "1",
            }
        )

        assert config.rlm_run_enabled is True
        assert config.rlm_factory == "_run_fakes:make_rlm"
        assert config.rlm_max_steps == 4
        assert config.rlm_max_subcalls == 9
        assert config.rlm_max_total_tokens == 1000
        assert config.rlm_parallel_subcalls is True
        assert config.rlm_timeout_s == 30
        assert config.rlm_sync_wait_s == 0.5
        assert config.rlm_status_max_wait_s == 5
        assert config.run_lease_s == 10
        assert config.run_ttl_s == 20
        assert config.rlm_cell_timeout_s == 3
        assert config.max_context_chars == 100
        assert config.max_query_chars == 50
        assert config.max_concurrent_runs == 1

    def test_python_backend_needs_the_unsafe_flag(self):
        with pytest.raises(ConfigError, match="ALLOW_UNSAFE_PYTHON_REPL"):
            ServerConfig.from_env({P + "REPL_BACKEND": "python"})

        config = ServerConfig.from_env(
            {P + "REPL_BACKEND": "python", P + "ALLOW_UNSAFE_PYTHON_REPL": "1"}
        )
        assert config.repl_backend == "python"

    @pytest.mark.parametrize(
        "env",
        [
            {P + "RLM_FACTORY": "_run_fakes:make_rlm"},
            {P + "RLM_RUN": "1", P + "REPL_BACKEND": "wasm"},
            {P + "RLM_RUN": "1", P + "RLM_TIMEOUT_S": "0"},
            {P + "RLM_RUN": "1", P + "MAX_CONCURRENT_RUNS": "0"},
        ],
    )
    def test_invalid_run_settings_raise_config_error(self, env):
        with pytest.raises(ConfigError):
            ServerConfig.from_env(env)


class TestSecrets:
    ENV = {
        P + "BEARER_TOKEN": "tok-SECRET",
        P + "ES_API_KEY": "es-SECRET",
        P + "ES_HOST": "http://es:9200",
        P + "ES_INDEX": "docs",
        P + "LLM_MODEL": "gpt-x",
        P + "LLM_API_KEY": "llm-SECRET",
    }

    def test_config_round_trips_through_json_without_secrets(self):
        config = ServerConfig.from_env(self.ENV)

        dumped = config.model_dump_json()

        assert "SECRET" not in dumped
        assert ServerConfig.model_validate(json.loads(dumped)) == config

    def test_secrets_are_read_but_not_printed(self):
        secrets = Secrets.from_env(self.ENV)

        assert secrets.bearer_token == "tok-SECRET"
        assert secrets.es_api_key == "es-SECRET"
        assert secrets.llm_api_key == "llm-SECRET"
        assert "SECRET" not in repr(secrets)

    def test_ambient_openai_key_is_not_sent_to_another_llm_host(self):
        # Regression: OPENAI_API_KEY used to be the fallback key for any base URL.
        env = {
            "OPENAI_API_KEY": "sk-openai-SECRET",
            "LLM_API_KEY": "llm-SECRET",
            P + "LLM_MODEL": "m",
            P + "LLM_BASE_URL": "https://llm.other-vendor.example/v1",
        }

        adapter = build_adapter(ServerConfig.from_env(env), Secrets.from_env(env))

        assert Secrets.from_env(env).llm_api_key is None
        assert "Authorization" not in adapter.headers
        adapter.close()

    def test_llm_key_stays_out_of_the_adapter_repr(self):
        adapter = build_adapter(ServerConfig.from_env(self.ENV), Secrets.from_env(self.ENV))

        assert "SECRET" not in repr(adapter)
        adapter.close()


class TestBuildRetriever:
    def test_nothing_configured_returns_none(self):
        assert build_retriever(ServerConfig()) is None

    def test_factory_builds_the_retriever(self):
        retriever = build_retriever(ServerConfig(retriever_factory="_mcp_fakes:make_retriever"))

        assert isinstance(retriever, PagedRetriever)

    @pytest.mark.parametrize(
        "path", ["no_colon", "_mcp_fakes:missing", "missing_module_xyz:thing", ":x"]
    )
    def test_bad_factory_path_raises_config_error(self, path):
        with pytest.raises(ConfigError):
            build_retriever(ServerConfig(retriever_factory=path))

    def test_factory_returning_a_non_retriever_is_rejected(self):
        with pytest.raises(ConfigError, match="RetrieverProtocol"):
            build_retriever(ServerConfig(retriever_factory="_mcp_fakes:make_not_a_retriever"))

    @pytest.mark.skipif(
        importlib.util.find_spec("elasticsearch") is not None,
        reason="elasticsearch is installed",
    )
    def test_elasticsearch_without_the_extra_fails_at_startup(self):
        config = ServerConfig.from_env({P + "ES_HOST": "http://es:9200", P + "ES_INDEX": "docs"})

        with pytest.raises(ConfigError, match=r"pyrlm-runtime\[mcp,elasticsearch\]"):
            build_retriever(config)


def test_cli_missing_env_file_exits_with_an_error(tmp_path, capsys):
    from pyrlm_runtime.mcp_server.__main__ import main

    assert main(["--env-file", str(tmp_path / "missing.env")]) == 2
    assert "env file not found" in capsys.readouterr().err
