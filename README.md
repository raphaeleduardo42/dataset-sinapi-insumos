# DATASET Sinapi Fichas Especificação Técnica Insumos

Script para geração de um Dataset com as especificações de Insumo disponibilizadas pelo IBGE e Caixa.
Fornece uma base de insumos de construção civil para RAG e/ou outros treinamentos de aprendizado de Máquina.

Dataset formado disponível em [hf:raphaeleduardo/SINAPI-Insumos](https://huggingface.co/datasets/raphaeleduardo/SINAPI-Insumos)

## Uso

Use o packet manager [uv](https://docs.astral.sh/uv/) para executar esse script.

```bash
uv run main.py --token HF_TOKEN --workers int
```

## Fonte dos Dados

- SINAPI - SISTEMA NACIONAL DE PESQUISA DE CUSTOS E ÍNDICES DA CONSTRUÇÃO CIVIL
- CAIXA - CAIXA ECONOMICA FEDERAL
- IBGE - INSTITUTO BRASILEIRO DE GEOGRAFIA E ESTATÍSTICA

## Licença de Direito de Uso

Os direitos desse dataset seguem os mesmos da Fonte.
