"""Catalog memory providers are resolved through Hermes, not bundled imports."""

from __future__ import annotations

import importlib
import sys
import types

from conftest import mnemosyne


class FakeProvider:
    def __init__(self, name):
        self.name = name
        self.initialized = False

    def is_available(self):
        return True

    def initialize(self, *args, **kwargs):
        self.initialized = True


def test_inner_providers_load_from_catalog_resolver(monkeypatch):
    loaded = []

    def load(name, *, register_skills):
        loaded.append((name, register_skills))
        return FakeProvider(name)

    plugins = types.ModuleType("plugins")
    memory = types.ModuleType("plugins.memory")
    memory.load_memory_provider = load
    plugins.memory = memory
    monkeypatch.setitem(sys.modules, "plugins", plugins)
    monkeypatch.setitem(sys.modules, "plugins.memory", memory)

    provider = mnemosyne.MnemosyneMemoryProvider.__new__(mnemosyne.MnemosyneMemoryProvider)
    provider._honcho = provider._hindsight = None
    provider._load_inner_providers()

    assert loaded == [("honcho", False), ("hindsight", False)]
    assert provider._honcho.name == "honcho"
    assert provider._hindsight.name == "hindsight"
    assert provider.is_available()


def test_cli_uses_catalog_resolver(monkeypatch, capsys):
    loaded = []

    def load(name, *, register_skills):
        loaded.append((name, register_skills))
        return FakeProvider(name)

    plugins = types.ModuleType("plugins")
    memory = types.ModuleType("plugins.memory")
    memory.load_memory_provider = load
    plugins.memory = memory
    monkeypatch.setitem(sys.modules, "plugins", plugins)
    monkeypatch.setitem(sys.modules, "plugins.memory", memory)

    cli = importlib.import_module(f"{mnemosyne.__name__}.cli")
    assert cli._cmd_status() == 0
    output = capsys.readouterr().out
    assert "Honcho:     available=True" in output
    assert "Hindsight:  available=True" in output
    provider = cli._make_hindsight()
    assert provider is not None and provider.initialized
    assert loaded == [("honcho", False), ("hindsight", False), ("hindsight", False)]
