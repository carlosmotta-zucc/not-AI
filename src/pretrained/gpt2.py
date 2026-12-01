"""Os pesos da OpenAI dentro do GPTModel do projeto (seção 5.5).

    model.safetensors (nomes da OpenAI)            GPTModel (nomes do projeto)
    ---------------------------------------        ---------------------------------------------
    wte.weight             (V, D)        copia ->  embedding.token_embedding.table.weight
    wpe.weight             (1024, D)     copia ->  embedding.positional_embedding.table.weight
    h.<i>.ln_1.weight/.bias              copia ->  trf_blocks.<i>.norm1.scale/.shift
    h.<i>.attn.c_attn.weight (D, 3D)  3 fatias ->  trf_blocks.<i>.att.W_query/W_key/W_value.weight  (transpostas)
    h.<i>.attn.c_attn.bias   (3D,)    3 fatias ->  trf_blocks.<i>.att.W_query/W_key/W_value.bias
    h.<i>.attn.c_proj.weight (D, D)   transp. ->  trf_blocks.<i>.att.out_proj.weight
    h.<i>.ln_2.weight/.bias              copia ->  trf_blocks.<i>.norm2.scale/.shift
    h.<i>.mlp.c_fc.weight    (D, 4D)  transp. ->  trf_blocks.<i>.ff.layers.0.weight
    h.<i>.mlp.c_proj.weight  (4D, D)  transp. ->  trf_blocks.<i>.ff.layers.2.weight
    ln_f.weight/.bias                    copia ->  final_norm.scale/.shift
    wte.weight (de novo)                 copia ->  out_head.weight        (weight tying do GPT-2)
    h.<i>.attn.bias       (1, 1, 1024, 1024)   ->  ignorado: é a máscara causal, que o projeto recria

Três diferenças de convenção explicam toda a "adivinhação" de que o livro fala
(p. 166):

- TRANSPOSIÇÃO. O GPT-2 original usa uma camada "Conv1D" que é uma Linear com
  o peso guardado como (entrada, saída); o nn.Linear guarda (saída, entrada).
  Toda matriz de projeção chega transposta. Nas quadradas (c_proj da atenção,
  D x D) esquecer a transposição não dá erro de shape -- só um modelo que gera
  lixo. Os experimentos medem isso.
- Q, K E V JUNTAS. A OpenAI faz as três projeções com uma matriz só, (D, 3D):
  as primeiras D colunas são a query, as seguintes a key, as últimas a value.
  O projeto tem três Linear (Sprint 3), então a matriz é cortada em três.
- NOMES. ln_1/ln_2/ln_f com `weight`/`bias` são as LayerNorm com
  `scale`/`shift` da Sprint 4; c_fc e c_proj da mlp são as duas Linear da
  FeedForward (índices 0 e 2 do Sequential, com a GELU no 1).

O GPT-2 original amarra a cabeça de saída à tabela de tokens (weight tying):
não existe "out_head" no arquivo. Com `tie_weights=False` (o padrão, como no
livro), a tabela é copiada para a cabeça e as duas viram parâmetros separados
-- 163 M de parâmetros em vez de 124 M. Com `tie_weights=True`, o GPTModel já
compartilha a matriz e não há o que copiar.

Diferente do `assign` do livro, que troca cada parâmetro por um nn.Parameter
novo, aqui os valores são copiados para dentro dos parâmetros que já existem
(`copy_`). O resultado é o mesmo; a diferença é que referências guardadas ao
parâmetro (um otimizador, um gancho) continuam valendo depois da carga.
"""

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

import torch
import torch.nn as nn

from src.model import GPT2_CONFIGS, GPTConfig, GPTModel

from .download import download_gpt2
from .safetensors import SafetensorsFile

# Sufixo dos tensores do arquivo que não são pesos: a máscara causal de cada
# bloco, que o GPTModel recria como buffer (Sprint 3, causal_mask). Arquivos
# convertidos de versões antigas do transformers trazem também "masked_bias".
IGNORED_SUFFIXES = (".attn.bias", ".attn.masked_bias")

QKV_PARTS = ("W_query", "W_key", "W_value")

# Contexto com que a OpenAI treinou os quatro tamanhos do GPT-2.
GPT2_CONTEXT_LENGTH = 1024


def pretrained_config(model_name: str = "gpt2-small", drop_rate: float = 0.0) -> GPTConfig:
    """A configuração do GPTModel que recebe os pesos de `model_name`.

    Args:
        model_name: chave de GPT2_CONFIGS ("gpt2-small", "gpt2-medium", ...).
        drop_rate: dropout. O livro usa 0,1 na seção 5.5 (só gera texto, em
            eval(), onde ele não age) e 0,0 no fine-tuning do capítulo 6.

    Returns:
        A configuração do tamanho pedido com as duas mudanças que os pesos
        exigem (p. 164): contexto de 1 024 tokens e bias nas projeções Q, K e
        V. O GPT_CONFIG_124M do capítulo 4 já tem o contexto de 1 024; o
        BOOK_MODEL_CONFIG da Sprint 5 tem 256, e com ele os pesos de posição
        não caberiam.
    """
    try:
        base = GPT2_CONFIGS[model_name]
    except KeyError:
        raise ValueError(
            f"modelo {model_name!r} desconhecido; os disponíveis são {sorted(GPT2_CONFIGS)}"
        ) from None
    return replace(
        base,
        context_length=GPT2_CONTEXT_LENGTH,
        qkv_bias=True,
        drop_rate=drop_rate,
    )


@dataclass(frozen=True)
class WeightAssignment:
    """Uma linha da tabela de correspondência: de onde vem e para onde vai um peso.

    Attributes:
        source: nome do tensor no arquivo da OpenAI.
        target: nome do parâmetro no GPTModel (named_parameters()).
        qkv_part: 0, 1 ou 2 quando o tensor de origem é o c_attn, que junta Q,
            K e V na última dimensão: qual dos três terços vai para `target`.
        transpose: a origem está como (entrada, saída) e o destino como
            (saída, entrada).
    """

    source: str
    target: str
    qkv_part: int | None = None
    transpose: bool = False

    def convert(self, tensor: torch.Tensor) -> torch.Tensor:
        """Aplica ao tensor de origem o corte e a transposição desta linha."""
        if self.qkv_part is not None:
            tensor = tensor.chunk(len(QKV_PARTS), dim=-1)[self.qkv_part]
        if self.transpose:
            tensor = tensor.T
        return tensor

    @property
    def operation(self) -> str:
        """Descrição curta, para a tabela dos relatórios."""
        partes = []
        if self.qkv_part is not None:
            partes.append(f"terço {self.qkv_part + 1} de 3")
        if self.transpose:
            partes.append("transposta")
        return ", ".join(partes) or "cópia"


def gpt2_weight_map(n_layers: int, tie_weights: bool = False) -> list[WeightAssignment]:
    """A tabela completa de correspondência para um GPT-2 de `n_layers` blocos.

    Args:
        n_layers: blocos do modelo; é o único número da arquitetura que muda
            a tabela (o resto muda só os shapes).
        tie_weights: o GPTModel compartilha a tabela de tokens com a cabeça de
            saída; nesse caso, a linha da cabeça não existe.

    Returns:
        Uma linha por parâmetro do GPTModel, na ordem do forward. A tabela tem
        4 + 16·n_layers linhas (5 + 16·n_layers sem weight tying): 2
        embeddings, 16 parâmetros por bloco, 2 da norma final e a cabeça.
    """
    table = [
        WeightAssignment("wte.weight", "embedding.token_embedding.table.weight"),
        WeightAssignment("wpe.weight", "embedding.positional_embedding.table.weight"),
    ]

    for i in range(n_layers):
        src = f"h.{i}"
        dst = f"trf_blocks.{i}"
        table += [
            WeightAssignment(f"{src}.ln_1.weight", f"{dst}.norm1.scale"),
            WeightAssignment(f"{src}.ln_1.bias", f"{dst}.norm1.shift"),
        ]
        for part, name in enumerate(QKV_PARTS):
            table += [
                WeightAssignment(
                    f"{src}.attn.c_attn.weight", f"{dst}.att.{name}.weight", part, transpose=True
                ),
                WeightAssignment(f"{src}.attn.c_attn.bias", f"{dst}.att.{name}.bias", part),
            ]
        table += [
            WeightAssignment(
                f"{src}.attn.c_proj.weight", f"{dst}.att.out_proj.weight", transpose=True
            ),
            WeightAssignment(f"{src}.attn.c_proj.bias", f"{dst}.att.out_proj.bias"),
            WeightAssignment(f"{src}.ln_2.weight", f"{dst}.norm2.scale"),
            WeightAssignment(f"{src}.ln_2.bias", f"{dst}.norm2.shift"),
            WeightAssignment(f"{src}.mlp.c_fc.weight", f"{dst}.ff.layers.0.weight", transpose=True),
            WeightAssignment(f"{src}.mlp.c_fc.bias", f"{dst}.ff.layers.0.bias"),
            WeightAssignment(f"{src}.mlp.c_proj.weight", f"{dst}.ff.layers.2.weight", transpose=True),
            WeightAssignment(f"{src}.mlp.c_proj.bias", f"{dst}.ff.layers.2.bias"),
        ]

    table += [
        WeightAssignment("ln_f.weight", "final_norm.scale"),
        WeightAssignment("ln_f.bias", "final_norm.shift"),
    ]
    if not tie_weights:
        # O GPT-2 reaproveita a tabela de tokens como cabeça (weight tying);
        # sem amarrar, a cabeça recebe uma cópia dela (p. 166).
        table.append(WeightAssignment("wte.weight", "out_head.weight"))
    return table


@dataclass(frozen=True)
class LoadReport:
    """O que load_gpt2_weights fez: para a tabela dos relatórios e para os testes."""

    assignments: tuple[WeightAssignment, ...]
    ignored_sources: tuple[str, ...]
    parameters_loaded: int
    source_values: int

    @property
    def source_tensors(self) -> int:
        """Tensores de peso distintos lidos do arquivo (sem os ignorados)."""
        return len({a.source for a in self.assignments})


def count_blocks(source: Mapping[str, torch.Tensor]) -> int:
    """Quantos blocos (h.<i>) o arquivo tem."""
    indices = {int(m.group(1)) for name in source if (m := re.match(r"h\.(\d+)\.", name))}
    return len(indices)


def _shape_of(source: Mapping[str, torch.Tensor], name: str) -> tuple[int, ...]:
    if isinstance(source, SafetensorsFile):
        return source.shape(name)
    return tuple(source[name].shape)


def check_compatibility(model: GPTModel, source: Mapping[str, torch.Tensor]) -> None:
    """Compara a arquitetura do arquivo com a do modelo antes de copiar qualquer coisa.

    Raises:
        ValueError: com a causa em termos de configuração (n_layers,
            vocab_size, context_length, emb_dim, qkv_bias), e não só um shape
            que não bate.
    """
    cfg = model.cfg
    problems = []

    blocks = count_blocks(source)
    if blocks != cfg.n_layers:
        problems.append(f"n_layers: o arquivo tem {blocks} blocos, o modelo {cfg.n_layers}")

    if "wte.weight" in source:
        vocab, emb = _shape_of(source, "wte.weight")
        if vocab != cfg.vocab_size:
            problems.append(f"vocab_size: arquivo {vocab}, modelo {cfg.vocab_size}")
        if emb != cfg.emb_dim:
            problems.append(f"emb_dim: arquivo {emb}, modelo {cfg.emb_dim}")
    if "wpe.weight" in source:
        context = _shape_of(source, "wpe.weight")[0]
        if context != cfg.context_length:
            problems.append(f"context_length: arquivo {context}, modelo {cfg.context_length}")

    if blocks and "h.0.attn.c_attn.bias" in source and not cfg.qkv_bias:
        problems.append(
            "qkv_bias: o arquivo tem bias nas projeções Q, K e V e o modelo foi criado "
            "com qkv_bias=False (use pretrained_config)"
        )

    if problems:
        raise ValueError("pesos incompatíveis com o modelo:\n  " + "\n  ".join(problems))


@torch.no_grad()
def load_gpt2_weights(model: GPTModel, source: Mapping[str, torch.Tensor]) -> LoadReport:
    """Copia os pesos no formato da OpenAI para dentro de `model` -- o load_weights_into_gpt do livro.

    Args:
        model: GPTModel criado com a configuração do arquivo (pretrained_config).
        source: nome da OpenAI -> tensor; um SafetensorsFile ou um dicionário.

    Returns:
        LoadReport com a tabela usada e as contagens.

    Raises:
        ValueError: arquitetura incompatível (check_compatibility); shape que
            não bate depois do corte e da transposição -- o `assign` do livro;
            tensor do arquivo sem destino; ou parâmetro do modelo sem origem.
            As duas últimas são o que garante que nenhum peso ficou aleatório
            em silêncio.

    A cópia preserva o dtype e o device do parâmetro de destino: o arquivo é
    lido na CPU e vai para onde o modelo estiver.
    """
    check_compatibility(model, source)

    table = gpt2_weight_map(model.cfg.n_layers, tie_weights=model.cfg.tie_weights)
    parameters = dict(model.named_parameters())

    targets = {a.target for a in table}
    missing_in_table = sorted(set(parameters) - targets)
    if missing_in_table:
        raise ValueError(f"parâmetros do modelo sem peso de origem: {missing_in_table}")

    used_sources = {a.source for a in table}
    ignored = sorted(name for name in source if name.endswith(IGNORED_SUFFIXES))
    unknown = sorted(set(source) - used_sources - set(ignored))
    if unknown:
        raise ValueError(f"tensores do arquivo sem destino no modelo: {unknown}")
    absent = sorted(used_sources - set(source))
    if absent:
        raise ValueError(f"o arquivo não tem os tensores {absent}")

    # Cada tensor de origem é lido uma vez, mesmo quando abastece vários
    # destinos (c_attn -> Q, K, V; wte -> tabela e cabeça).
    cache_name, cache_tensor = None, None
    loaded = 0
    for assignment in table:
        if assignment.source != cache_name:
            cache_name, cache_tensor = assignment.source, source[assignment.source]
        value = assignment.convert(cache_tensor)
        parameter = parameters[assignment.target]
        if tuple(value.shape) != tuple(parameter.shape):
            raise ValueError(
                f"shape não bate em {assignment.source} -> {assignment.target} "
                f"({assignment.operation}): arquivo {tuple(value.shape)}, "
                f"modelo {tuple(parameter.shape)}"
            )
        parameter.copy_(value)
        loaded += parameter.numel()

    source_values = sum(_numel(source, name) for name in used_sources)
    return LoadReport(tuple(table), tuple(ignored), loaded, source_values)


def _numel(source: Mapping[str, torch.Tensor], name: str) -> int:
    if isinstance(source, SafetensorsFile):
        return source.numel(name)
    return source[name].numel()


def load_gpt2_from_file(
    path: str | Path,
    cfg: GPTConfig,
    device: str | torch.device = "cpu",
) -> GPTModel:
    """Cria um GPTModel com `cfg` e o preenche com os pesos do arquivo.

    Args:
        path: um model.safetensors no formato da OpenAI.
        cfg: a configuração correspondente (pretrained_config).
        device: onde o modelo fica.

    Returns:
        O modelo em eval(), pronto para gerar texto.

    Carregar não consome o gerador global, como o load_checkpoint da Sprint 5:
    o construtor sorteia pesos aleatórios que a carga sobrescreve, e o estado
    do gerador é devolvido no fim. Quem chama continua sorteando como se não
    tivesse carregado nada -- o que mantém, por exemplo, a cabeça de
    classificação do capítulo 6 com os mesmos números do livro.
    """
    rng_state = torch.get_rng_state()
    try:
        model = GPTModel(cfg)
        with SafetensorsFile(path) as source:
            load_gpt2_weights(model, source)
    finally:
        torch.set_rng_state(rng_state)
    return model.to(device).eval()


def load_pretrained_gpt2(
    model_name: str = "gpt2-small",
    drop_rate: float = 0.0,
    device: str | torch.device = "cpu",
) -> GPTModel:
    """O GPT-2 da OpenAI no GPTModel do projeto, baixando os pesos na primeira vez.

    Args:
        model_name: "gpt2-small" (124M), "gpt2-medium" (355M), "gpt2-large"
            (774M) ou "gpt2-xl" (1558M).
        drop_rate: dropout do modelo (ver pretrained_config).
        device: onde o modelo fica.

    Returns:
        O modelo em eval().
    """
    path = download_gpt2(model_name)
    return load_gpt2_from_file(path, pretrained_config(model_name, drop_rate), device)


@torch.no_grad()
def export_gpt2_weights(model: GPTModel) -> dict[str, torch.Tensor]:
    """O caminho inverso: o state_dict do GPTModel com os nomes e layouts da OpenAI.

    Returns:
        nome da OpenAI -> tensor na CPU. load_gpt2_weights sobre este
        dicionário devolve exatamente os mesmos pesos.

    Existe para os testes conferirem a tabela sem download (exportar e
    recarregar tem que ser a identidade) e para o arquivo exportado ser lido
    por qualquer código que entenda o formato da OpenAI. A cabeça de saída
    não é exportada: no GPT-2 ela é a tabela de tokens.
    """
    parameters = dict(model.named_parameters())
    exported: dict[str, torch.Tensor] = {}
    qkv: dict[str, list[torch.Tensor | None]] = {}

    for assignment in gpt2_weight_map(model.cfg.n_layers, model.cfg.tie_weights):
        if assignment.target == "out_head.weight":
            continue
        value = parameters[assignment.target].detach().cpu()
        if assignment.transpose:
            value = value.T
        if assignment.qkv_part is None:
            exported[assignment.source] = value.contiguous().clone()
        else:
            parts = qkv.setdefault(assignment.source, [None] * len(QKV_PARTS))
            parts[assignment.qkv_part] = value
            if all(part is not None for part in parts):
                exported[assignment.source] = torch.cat(parts, dim=-1).contiguous()
    return exported


def parameters_in(module: nn.Module) -> int:
    """Total de parâmetros de um módulo (treináveis ou não)."""
    return sum(parameter.numel() for parameter in module.parameters())
