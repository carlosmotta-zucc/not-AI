"""Pesos pré-treinados: o GPT-2 da OpenAI no GPTModel do projeto (Sprint 6, seção 5.5).

    Hugging Face (openai-community) --download_gpt2--> checkpoints/gpt2/<tamanho>/model.safetensors
        --SafetensorsFile--> tensores com os nomes da OpenAI
        --load_gpt2_weights (tabela de correspondência)--> GPTModel (Sprint 4) com pesos treinados

- download.py -- download com revisão, tamanho e SHA-256 fixados.
- safetensors.py -- leitura e escrita do formato, sem dependência nova.
- gpt2.py -- pretrained_config (contexto 1 024 e bias em Q, K e V), a tabela
  nome da OpenAI -> nome do projeto, a carga com conferência de shapes e de
  cobertura, e o caminho inverso (export_gpt2_weights).

Correspondência com os nomes do livro:

    livro (seção 5.5)                 projeto
    ------------------------------    ------------------------------------
    download_and_load_gpt2            download_gpt2 + SafetensorsFile
    settings (hparams.json)           pretrained_config
    params["blocks"][b]["attn"]...    os nomes planos do arquivo (h.<b>.attn...)
    assign                            a conferência de shape em load_gpt2_weights
    load_weights_into_gpt             load_gpt2_weights
    NEW_CONFIG + GPTModel + load      load_pretrained_gpt2

O pacote usa `model` e não é usado por ele: o GPTModel continua sem saber de
onde vêm os pesos. Quem usa os pesos são o fine-tuning para classificação
(src/classification/) e o fine-tuning por instruções.
"""

from .download import (
    GPT2_DIR,
    GPT2_RELEASES,
    OPENAI_SIZE_NAMES,
    download_gpt2,
    gpt2_weights_path,
)
from .gpt2 import (
    GPT2_CONTEXT_LENGTH,
    IGNORED_SUFFIXES,
    LoadReport,
    WeightAssignment,
    check_compatibility,
    count_blocks,
    export_gpt2_weights,
    gpt2_weight_map,
    load_gpt2_from_file,
    load_gpt2_weights,
    load_pretrained_gpt2,
    parameters_in,
    pretrained_config,
)
from .safetensors import SafetensorsFile, read_safetensors, save_safetensors

__all__ = [
    "GPT2_CONTEXT_LENGTH",
    "GPT2_DIR",
    "GPT2_RELEASES",
    "IGNORED_SUFFIXES",
    "LoadReport",
    "OPENAI_SIZE_NAMES",
    "SafetensorsFile",
    "WeightAssignment",
    "check_compatibility",
    "count_blocks",
    "download_gpt2",
    "export_gpt2_weights",
    "gpt2_weight_map",
    "gpt2_weights_path",
    "load_gpt2_from_file",
    "load_gpt2_weights",
    "load_pretrained_gpt2",
    "parameters_in",
    "pretrained_config",
    "read_safetensors",
    "save_safetensors",
]
