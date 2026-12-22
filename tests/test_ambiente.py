"""Teste de fumaça da etapa 0: confere se o ambiente tem tudo o que o projeto usa.

Se este teste falhar, o problema é a instalação (venv ou requirements.txt),
não o código do projeto.
"""

import importlib
import sys

import pytest

BIBLIOTECAS = ["pandas", "numpy", "scipy", "sklearn", "requests", "matplotlib", "streamlit"]


def test_versao_do_python():
    # numpy, scipy e scikit-learn nas versões fixadas exigem Python 3.12+
    assert sys.version_info >= (3, 12)


@pytest.mark.parametrize("nome", BIBLIOTECAS)
def test_biblioteca_importa(nome):
    importlib.import_module(nome)
