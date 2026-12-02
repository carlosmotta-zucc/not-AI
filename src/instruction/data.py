"""Os dados do fine-tuning por instruções (seções 7.2 a 7.4).

    instruction-data.json (repositório do livro) -> 1 100 pares instrução / resposta
      -> divisão sem embaralhar: 935 treino, 110 teste, 55 validação
      -> formato Alpaca: preâmbulo + ### Instruction + (### Input) + ### Response
      -> InstructionDataset: o texto inteiro pré-tokenizado, sem padding
      -> instruction_collate: cada LOTE completado até a sua maior sequência,
         alvos deslocados de uma posição, padding extra trocado por -100
      -> DataLoaders de lotes (8, T), com T diferente em cada lote

O que muda em relação ao capítulo 6:

- O ALVO É O TEXTO. No capítulo 6 o rótulo era uma classe, lida na última
  posição. Aqui o modelo continua prevendo o próximo token em todas as
  posições, como no pré-treino: o alvo é a própria entrada deslocada de uma
  posição. A arquitetura não muda -- nem a cabeça, que continua com as 50 257
  saídas do vocabulário.
- PADDING POR LOTE. No capítulo 6 tudo era completado até a maior mensagem
  do treino (120 tokens). Aqui cada lote é completado só até a sua maior
  sequência, o que poupa conta: as entradas vão de ~60 a ~200 tokens, e
  completar tudo até a maior desperdiçaria a maior parte de cada lote.
- O PRIMEIRO <|endoftext|> FICA. Cada sequência ganha um 50256 no fim, e ele
  é alvo de verdade: é com ele que o modelo aprende a terminar a resposta, e
  é ele que a geração usa para parar. Os 50256 seguintes são só preenchimento
  e viram -100 nos alvos, o valor que a cross-entropy do PyTorch ignora
  (ignore_index=-100 é o padrão de F.cross_entropy). Sem isso, o modelo
  aprenderia a prever "mais padding" depois do fim e as sequências curtas
  pesariam na perda pelo tamanho do lote em que caíram.
- MÁSCARA DA INSTRUÇÃO (exercício 7.2). Opcional: as posições cujo alvo é um
  token do prompt também viram -100, e a perda passa a cobrir só a resposta
  (o "### Response:" e o texto dela) e o <|endoftext|>.

O dataset é baixado de um commit fixo do repositório do livro e conferido
pelo SHA-256, como o SMS Spam Collection do capítulo 6.
"""

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from src.corpus import DATA_DIR
from src.dataset import SupportsEncode

INSTRUCTION_DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/"
    "4ac480c9ae56ead3ba3bf71060ecbcd783bb8dc6/ch07/01_main-chapter-code/instruction-data.json"
)
INSTRUCTION_DATA_FILENAME = "instruction-data.json"
INSTRUCTION_DATA_SHA256 = "7e09a9af353722ca15c18bc580f093f9c39d3178335a75177319cb1e1d163944"
INSTRUCTION_DATA_ENTRIES = 1_100

# <|endoftext|> no BPE do GPT-2. Aqui ele tem dois papéis: o primeiro, no fim
# de cada sequência, marca o fim da resposta; os demais são preenchimento.
END_OF_TEXT_ID = 50_256
# O valor que F.cross_entropy ignora por padrão.
IGNORE_INDEX = -100

# Frações do livro (listing 7.3): o teste vem logo depois do treino, e a
# validação fica com o resto (5%).
TRAIN_FRACTION = 0.85
TEST_FRACTION = 0.10

# O estilo Alpaca (listing 7.2, figura 7.4).
PROMPT_PREAMBLE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)
INSTRUCTION_HEADER = "\n\n### Instruction:\n"
INPUT_HEADER = "\n\n### Input:\n"
RESPONSE_HEADER = "\n\n### Response:\n"

Entry = dict[str, str]
"""Uma entrada do dataset: {"instruction", "input", "output"}; "input" pode ser ""."""


def load_instruction_data(force_download: bool = False) -> list[Entry]:
    """As 1 100 entradas do instruction-data.json, baixando na primeira vez (listing 7.1).

    Args:
        force_download: baixa de novo mesmo com o arquivo presente.

    Returns:
        Lista de dicionários na ordem do arquivo.

    Raises:
        ValueError: arquivo diferente do esperado (SHA-256 ou contagem).
    """
    path = DATA_DIR / INSTRUCTION_DATA_FILENAME
    if force_download or not path.exists():
        with urllib.request.urlopen(INSTRUCTION_DATA_URL, timeout=60) as response:
            raw = response.read()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INSTRUCTION_DATA_SHA256:
        raise ValueError(f"{path} não é o arquivo esperado. Rode com force_download=True.")

    data = json.loads(raw.decode("utf-8"))
    if len(data) != INSTRUCTION_DATA_ENTRIES:
        raise ValueError(f"{path} tem {len(data)} entradas; esperado {INSTRUCTION_DATA_ENTRIES}")
    return data


def format_input(entry: Entry) -> str:
    """O prompt no estilo Alpaca -- o format_input do livro (listing 7.2).

    Args:
        entry: {"instruction", "input", "output"}.

    Returns:
        Preâmbulo + "### Instruction:" + a instrução e, só quando o input não
        estiver vazio, "### Input:" + o input. A resposta não entra: é o que o
        modelo vai escrever.

    Sem o "### Input:" vazio, a instrução sem texto de apoio (775 das 1 100)
    não ganha uma seção que o modelo aprenderia a esperar preenchida.
    """
    text = PROMPT_PREAMBLE + INSTRUCTION_HEADER + entry["instruction"]
    if entry["input"]:
        text += INPUT_HEADER + entry["input"]
    return text


def format_response(entry: Entry) -> str:
    """O que vem depois do prompt no treino: "### Response:" e a resposta esperada."""
    return RESPONSE_HEADER + entry["output"]


@dataclass(frozen=True)
class InstructionSplits:
    """Os três conjuntos do capítulo 7, na ordem do arquivo."""

    train: tuple[Entry, ...]
    validation: tuple[Entry, ...]
    test: tuple[Entry, ...]

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "validation": len(self.validation), "test": len(self.test)}


def split_instruction_data(
    data: Sequence[Entry],
    train_fraction: float = TRAIN_FRACTION,
    test_fraction: float = TEST_FRACTION,
) -> InstructionSplits:
    """Divide sem embaralhar, como o listing 7.3.

    Args:
        data: as entradas, na ordem do arquivo.
        train_fraction, test_fraction: frações, truncadas como o int() do livro.

    Returns:
        treino = data[:935], teste = data[935:1045], validação = o resto (55).

    Raises:
        ValueError: frações fora de (0, 1) ou que não deixam validação.

    O livro não embaralha: o arquivo já vem sem ordem por tipo de tarefa, e
    manter a ordem deixa os conjuntos idênticos aos do capítulo.
    """
    if not (0 < train_fraction < 1 and 0 < test_fraction < 1 and train_fraction + test_fraction < 1):
        raise ValueError(f"frações inválidas: treino {train_fraction}, teste {test_fraction}")
    train_end = int(len(data) * train_fraction)
    test_end = train_end + int(len(data) * test_fraction)
    return InstructionSplits(
        train=tuple(data[:train_end]),
        validation=tuple(data[test_end:]),
        test=tuple(data[train_end:test_end]),
    )


def prepare_instruction_splits() -> InstructionSplits:
    """Download e divisão, na ordem do livro (seção 7.2)."""
    return split_instruction_data(load_instruction_data())


class InstructionExample(NamedTuple):
    """Uma entrada tokenizada: o texto inteiro e quantos tokens são do prompt."""

    token_ids: list[int]
    prompt_length: int


class InstructionDataset(Dataset):
    """Prompt + resposta pré-tokenizados -- o InstructionDataset do livro (listing 7.4).

    Cada item é um InstructionExample, sem padding: o tamanho de cada lote só
    se decide no collate.
    """

    def __init__(self, entries: Sequence[Entry], tokenizer: SupportsEncode) -> None:
        """Tokeniza todas as entradas de uma vez.

        Args:
            entries: as entradas do conjunto.
            tokenizer: objeto com encode(str) -> list[int]; o BPETokenizer.

        Raises:
            ValueError: conjunto vazio, ou um prompt cujos tokens não são o
                começo exato dos tokens do texto inteiro.

        O comprimento do prompt é o de format_input tokenizado sozinho, como
        na solução do exercício 7.2. Isso só serve para mascarar se o BPE
        cortar o texto inteiro no mesmo ponto -- o que acontece porque a
        resposta começa por "\\n\\n", e o BPE do GPT-2 nunca funde espaço em
        branco com o caractere visível anterior. Um prompt que terminasse em
        quebra de linha quebraria isso (o "\\n" final se juntaria ao "\\n\\n"
        num token só); nenhuma das 1 100 entradas termina assim. A conferência
        fica aqui, e não só num teste: uma máscara deslocada de um token
        passaria calada.
        """
        if not entries:
            raise ValueError("conjunto sem entradas")

        self.entries = list(entries)
        self.examples: list[InstructionExample] = []
        for entry in self.entries:
            prompt_ids = tokenizer.encode(format_input(entry))
            full_ids = tokenizer.encode(format_input(entry) + format_response(entry))
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(f"o prompt não é prefixo do texto tokenizado: {entry['instruction'][:60]!r}")
            self.examples.append(InstructionExample(full_ids, len(prompt_ids)))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> InstructionExample:
        return self.examples[index]

    @property
    def lengths(self) -> list[int]:
        """Tokens de cada texto inteiro (prompt + resposta), sem o <|endoftext|>."""
        return [len(example.token_ids) for example in self.examples]


def instruction_collate(
    batch: Sequence[InstructionExample | Sequence[int]],
    pad_token_id: int = END_OF_TEXT_ID,
    ignore_index: int = IGNORE_INDEX,
    allowed_max_length: int | None = None,
    mask_prompt: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Monta um lote de entradas e alvos -- o custom_collate_fn do livro (listing 7.5).

    Args:
        batch: InstructionExample (do InstructionDataset) ou listas simples de
            Token IDs (o lote de brinquedo das p. 215-221).
        pad_token_id: o <|endoftext|>, que fecha cada sequência e completa o lote.
        ignore_index: o valor dos alvos que a perda ignora.
        allowed_max_length: corta entradas e alvos nesse tamanho; o livro usa
            1 024, o contexto do GPT-2. None não corta.
        mask_prompt: também ignora os alvos que são tokens do prompt
            (exercício 7.2). Exige InstructionExample.

    Returns:
        (entradas, alvos), ambos (B, T) torch.long, com T = o tamanho da
        maior sequência do lote: cada sequência ganha um <|endoftext|>, o
        lote é completado até a maior + 1, e entradas e alvos são essa
        sequência sem o último e sem o primeiro token.

    Raises:
        ValueError: lote vazio, ou mask_prompt sem o comprimento do prompt.

    O livro troca por -100 todo alvo IGUAL a 50256 menos o primeiro; aqui a
    troca é por POSIÇÃO (tudo depois do primeiro 50256 do fim). Nos dados do
    capítulo, que não têm 50256 no texto, as duas dão o mesmo resultado; num
    texto que tivesse o marcador literal, a do livro apagaria do alvo um token
    real e manteria o do fim.

    Com a máscara, as primeiras prompt_length - 1 posições do alvo viram -100:
    o alvo da posição i é o token i + 1, então essas são exatamente as que
    preveem tokens do prompt. A posição prompt_length - 1, cujo alvo é o
    primeiro token da resposta ("\\n\\n" de "### Response:"), continua contando.
    """
    if not batch:
        raise ValueError("lote vazio")

    sequences = []
    for item in batch:
        if isinstance(item, InstructionExample):
            sequences.append((list(item.token_ids), item.prompt_length))
        else:
            if mask_prompt:
                raise ValueError("mask_prompt precisa do comprimento do prompt (InstructionExample)")
            sequences.append((list(item), 0))

    # +1: o <|endoftext|> que fecha cada sequência, inclusive a maior.
    batch_max_length = max(len(ids) for ids, _ in sequences) + 1
    inputs_list, targets_list = [], []
    for ids, prompt_length in sequences:
        padded = ids + [pad_token_id] * (batch_max_length - len(ids))
        inputs = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)

        # targets[len(ids) - 1] é o <|endoftext|> que fica; dali em diante, padding.
        targets[len(ids):] = ignore_index
        if mask_prompt:
            targets[: max(prompt_length - 1, 0)] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]
        inputs_list.append(inputs)
        targets_list.append(targets)

    return torch.stack(inputs_list), torch.stack(targets_list)


class InstructionLoaders(NamedTuple):
    """Os três DataLoaders do capítulo 7."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader


def create_instruction_loaders(
    splits: InstructionSplits,
    tokenizer: SupportsEncode,
    batch_size: int = 8,
    allowed_max_length: int | None = 1024,
    mask_prompt: bool = False,
    pad_token_id: int = END_OF_TEXT_ID,
) -> InstructionLoaders:
    """Os DataLoaders do livro (listing 7.6).

    Args:
        splits: os três conjuntos.
        tokenizer: o BPETokenizer.
        batch_size: entradas por lote; 8 no livro.
        allowed_max_length: corte das sequências; 1 024 no livro (nenhuma
            entrada chega perto disso).
        mask_prompt: a máscara da instrução do exercício 7.2.
        pad_token_id: o <|endoftext|>.

    Returns:
        InstructionLoaders. Treino embaralhado e sem o lote incompleto
        (116 lotes de 8); validação e teste em ordem fixa, com o último lote
        incompleto (7 e 14 lotes).

    Como no capítulo 6, os loaders não sorteiam nada ao serem criados, só ao
    serem iterados: o embaralhamento do treino sai do gerador global.
    """
    collate = partial(
        instruction_collate,
        pad_token_id=pad_token_id,
        allowed_max_length=allowed_max_length,
        mask_prompt=mask_prompt,
    )

    def loader(entries: Sequence[Entry], shuffle: bool) -> DataLoader:
        return DataLoader(
            InstructionDataset(entries, tokenizer),
            batch_size=batch_size,
            collate_fn=collate,
            shuffle=shuffle,
            drop_last=shuffle,
            num_workers=0,
        )

    return InstructionLoaders(
        train=loader(splits.train, shuffle=True),
        validation=loader(splits.validation, shuffle=False),
        test=loader(splits.test, shuffle=False),
    )
