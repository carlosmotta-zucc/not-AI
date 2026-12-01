"""Os dados do fine-tuning para classificação (seções 6.2 e 6.3): SMS Spam Collection.

    SMSSpamCollection.zip (UCI) -> 5 572 mensagens rotuladas "ham" / "spam"
      -> balanceamento por subamostragem: 747 ham sorteadas + as 747 spam
      -> embaralhamento e corte 70 / 10 / 20: treino, validação, teste
      -> ClassificationDataset: Token IDs com padding até a maior mensagem do treino
      -> DataLoaders de lotes (8, 120) de Token IDs e (8,) de rótulos

Por que cada passo:

- BALANCEAR. O conjunto original tem 4 825 ham e 747 spam (13% de spam). O
  livro descarta ham até as duas classes empatarem, por simplicidade e para o
  treino ser curto (p. 174). As 4 078 ham descartadas não são jogadas fora
  aqui: ficam em SpamSplits.unused_ham, um conjunto que nenhuma etapa do
  treino viu, e o Entregável 4 as usa para medir o classificador na
  proporção real das classes.
- TRÊS CONJUNTOS. Treino ajusta os pesos; validação acompanha o treino e
  orienta escolhas (épocas, camadas treináveis); teste só é olhado no fim.
- PADDING. Mensagens têm tamanhos diferentes, e um lote é um tensor
  retangular. O livro completa todas com o Token ID 50256 (<|endoftext|>) até
  o tamanho da maior mensagem do TREINO (120 tokens); validação e teste são
  completadas ou cortadas nesse mesmo tamanho (p. 176-178).

Reprodutibilidade. O livro faz tudo com pandas: `df.sample(n,
random_state=123)` para sortear as ham e `df.sample(frac=1,
random_state=123)` para embaralhar. As duas chamadas são, por dentro,
`numpy.random.RandomState(123).choice(n, k, replace=False)`; o projeto chama
exatamente isso, sem pandas, e obtém as mesmas mensagens nas mesmas posições.
A leitura do TSV também precisa ser a do pandas: 54 mensagens começam com
aspas, e o leitor de CSV trata o trecho até a próxima aspa como um campo só,
o que junta três linhas do arquivo numa mensagem -- 5 574 linhas viram 5 572
mensagens. O módulo csv da biblioteca padrão segue a mesma regra; os testes
conferem as contagens do livro.
"""

import csv
import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.corpus import DATA_DIR
from src.dataset import SupportsEncode

SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SPAM_ZIP_MEMBER = "SMSSpamCollection"
SPAM_DIR = DATA_DIR / "sms_spam_collection"
SPAM_FILENAME = "SMSSpamCollection.tsv"
# SHA-256 do arquivo de mensagens dentro do zip (não do zip, que pode ser
# recomprimido sem mudar o conteúdo).
SPAM_SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"

# Rótulos: "ham" vira 0 e "spam" vira 1 (p. 174). O índice é a posição na
# saída da cabeça de classificação.
LABEL_IDS = {"ham": 0, "spam": 1}
CLASS_NAMES = ("not spam", "spam")

# <|endoftext|> no BPE do GPT-2: o padding do livro (p. 176).
PAD_TOKEN_ID = 50_256

# Seed dos sorteios do capítulo 6 (pandas random_state e torch.manual_seed).
SPAM_SEED = 123
TRAIN_FRACTION = 0.7
VALIDATION_FRACTION = 0.1


class Example(NamedTuple):
    """Uma mensagem rotulada."""

    text: str
    label: int


def load_sms_spam(force_download: bool = False) -> list[tuple[str, str]]:
    """As 5 572 mensagens do SMS Spam Collection, baixando na primeira vez.

    Args:
        force_download: baixa de novo mesmo com o arquivo presente.

    Returns:
        Lista de (rótulo, texto), rótulo "ham" ou "spam", na ordem do arquivo.

    Raises:
        ValueError: arquivo diferente do esperado (SHA-256).
    """
    path = SPAM_DIR / SPAM_FILENAME
    if force_download or not path.exists():
        with urllib.request.urlopen(SPAM_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        SPAM_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(SPAM_ZIP_MEMBER))

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPAM_SHA256:
        raise ValueError(f"{path} não é o arquivo esperado. Rode com force_download=True.")

    # newline="" é o que o módulo csv pede para tratar quebras dentro de campos.
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t")
    return [(label, text) for label, text in reader]


def sample_positions(population: int, size: int, seed: int) -> list[int]:
    """As posições que `df.sample(size, random_state=seed)` do pandas escolhe.

    Args:
        population: tamanho do conjunto de onde se sorteia.
        size: quantas posições, sem repetição.
        seed: o random_state.

    Returns:
        Lista de `size` posições distintas em [0, population), na ordem do
        sorteio -- que é a ordem das linhas no resultado do pandas.

    RandomState é o gerador "legado" do NumPy, e é justamente por isso que
    serve: a NumPy garante a mesma sequência para a mesma seed em todas as
    versões, enquanto o default_rng pode mudar.
    """
    rng = np.random.RandomState(seed)
    return rng.choice(population, size=size, replace=False).tolist()


@dataclass(frozen=True)
class SpamSplits:
    """O conjunto balanceado dividido, e o que sobrou de fora.

    Attributes:
        train, validation, test: os três conjuntos, em Example(texto, rótulo).
        unused_ham: as mensagens ham que o balanceamento descartou -- nenhuma
            delas está nos três conjuntos acima.
    """

    train: tuple[Example, ...]
    validation: tuple[Example, ...]
    test: tuple[Example, ...]
    unused_ham: tuple[Example, ...]

    @property
    def sizes(self) -> dict[str, int]:
        return {
            "treino": len(self.train),
            "validação": len(self.validation),
            "teste": len(self.test),
            "ham fora do balanceamento": len(self.unused_ham),
        }


def balance_by_undersampling(
    rows: Sequence[tuple[str, str]], seed: int = SPAM_SEED
) -> tuple[list[Example], list[Example]]:
    """Subamostra a classe majoritária até empatar -- o create_balanced_dataset do livro (listing 6.2).

    Args:
        rows: (rótulo, texto) como load_sms_spam devolve.
        seed: o random_state do sorteio das ham.

    Returns:
        (balanceado, descartado). O balanceado tem as ham sorteadas, na ordem
        do sorteio, seguidas de todas as spam, na ordem do arquivo -- a ordem
        do pd.concat do livro. O descartado tem as ham que sobraram, na ordem
        do arquivo.
    """
    ham = [Example(text, LABEL_IDS[label]) for label, text in rows if label == "ham"]
    spam = [Example(text, LABEL_IDS[label]) for label, text in rows if label == "spam"]

    chosen = sample_positions(len(ham), len(spam), seed)
    chosen_set = set(chosen)
    balanced = [ham[i] for i in chosen] + spam
    discarded = [example for i, example in enumerate(ham) if i not in chosen_set]
    return balanced, discarded


def random_split(
    examples: Sequence[Example],
    train_fraction: float = TRAIN_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
    seed: int = SPAM_SEED,
) -> tuple[list[Example], list[Example], list[Example]]:
    """Embaralha e corta em três -- o random_split do livro (listing 6.3).

    Args:
        examples: o conjunto balanceado.
        train_fraction, validation_fraction: frações do treino e da
            validação; o teste fica com o resto (20% com os padrões).
        seed: o random_state do embaralhamento.

    Returns:
        (treino, validação, teste). Os tamanhos são truncados como no livro:
        int(1 494 · 0,7) = 1 045, int(1 494 · 0,1) = 149, e o teste com os 300
        restantes.

    Raises:
        ValueError: frações fora de (0, 1) ou somando 1 ou mais.
    """
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1):
        raise ValueError("as frações precisam estar em (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("treino + validação precisam deixar sobra para o teste")

    order = sample_positions(len(examples), len(examples), seed)
    shuffled = [examples[i] for i in order]

    train_end = int(len(shuffled) * train_fraction)
    validation_end = train_end + int(len(shuffled) * validation_fraction)
    return shuffled[:train_end], shuffled[train_end:validation_end], shuffled[validation_end:]


def prepare_spam_splits(seed: int = SPAM_SEED) -> SpamSplits:
    """Download, balanceamento e divisão, na ordem do livro (seção 6.2)."""
    balanced, unused = balance_by_undersampling(load_sms_spam(), seed)
    train, validation, test = random_split(balanced, seed=seed)
    return SpamSplits(tuple(train), tuple(validation), tuple(test), tuple(unused))


class ClassificationDataset(Dataset):
    """Mensagens tokenizadas e completadas até um tamanho fixo -- o SpamDataset do livro (listing 6.4).

    Cada item é (Token IDs (max_length,), rótulo ()), ambos torch.long.
    """

    def __init__(
        self,
        examples: Sequence[Example],
        tokenizer: SupportsEncode,
        max_length: int | None = None,
        pad_token_id: int = PAD_TOKEN_ID,
    ) -> None:
        """Tokeniza todas as mensagens de uma vez e completa com padding.

        Args:
            examples: Example(texto, rótulo).
            tokenizer: objeto com encode(str) -> list[int]; o BPETokenizer.
            max_length: tamanho final de cada sequência. None usa a maior
                mensagem deste conjunto (o que se faz no treino); validação e
                teste recebem o max_length do treino, e o que passar dele é
                cortado no fim.
            pad_token_id: Token ID do preenchimento.

        Raises:
            ValueError: conjunto vazio, ou max_length < 1.
        """
        if not examples:
            raise ValueError("conjunto sem mensagens")

        encoded = [tokenizer.encode(example.text) for example in examples]
        self.longest_length = max(len(ids) for ids in encoded)
        if max_length is None:
            max_length = self.longest_length
        if max_length < 1:
            raise ValueError(f"max_length={max_length} precisa ser positivo")

        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.lengths = [min(len(ids), max_length) for ids in encoded]
        self.truncated = sum(len(ids) > max_length for ids in encoded)

        padded = [ids[:max_length] + [pad_token_id] * (max_length - len(ids[:max_length])) for ids in encoded]
        self._inputs = torch.tensor(padded, dtype=torch.long)
        self._labels = torch.tensor([example.label for example in examples], dtype=torch.long)
        self.texts = [example.text for example in examples]

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._inputs[index], self._labels[index]

    @property
    def inputs(self) -> torch.Tensor:
        """Todas as sequências, (N, max_length)."""
        return self._inputs

    @property
    def labels(self) -> torch.Tensor:
        """Todos os rótulos, (N,)."""
        return self._labels


class ClassificationLoaders(NamedTuple):
    """Os três DataLoaders do capítulo 6 e o tamanho comum das sequências."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader
    max_length: int


def create_classification_loaders(
    splits: SpamSplits,
    tokenizer: SupportsEncode,
    batch_size: int = 8,
    max_length: int | None = None,
    pad_token_id: int = PAD_TOKEN_ID,
) -> ClassificationLoaders:
    """Os DataLoaders do livro (listing 6.5).

    Args:
        splits: os três conjuntos.
        tokenizer: o BPETokenizer.
        batch_size: mensagens por lote; 8 no livro.
        max_length: tamanho das sequências. None = a maior mensagem do treino
            (120 tokens); o exercício 6.1 usa 1 024.
        pad_token_id: Token ID do preenchimento.

    Returns:
        ClassificationLoaders. Treino com shuffle e drop_last (130 lotes de 8),
        validação e teste em ordem fixa e com o último lote incompleto (19 e
        38 lotes).

    Os loaders não sorteiam nada ao serem criados, só ao serem iterados; o
    embaralhamento do treino sai do gerador global, como na Sprint 5.
    """
    train_dataset = ClassificationDataset(splits.train, tokenizer, max_length, pad_token_id)
    shared_length = train_dataset.max_length
    validation_dataset = ClassificationDataset(splits.validation, tokenizer, shared_length, pad_token_id)
    test_dataset = ClassificationDataset(splits.test, tokenizer, shared_length, pad_token_id)

    train = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    validation = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    return ClassificationLoaders(train, validation, test, shared_length)


def examples_loader(
    examples: Sequence[Example],
    tokenizer: SupportsEncode,
    max_length: int,
    batch_size: int = 8,
    pad_token_id: int = PAD_TOKEN_ID,
) -> DataLoader:
    """Um DataLoader em ordem fixa para um conjunto qualquer de avaliação (ex.: unused_ham)."""
    dataset = ClassificationDataset(examples, tokenizer, max_length, pad_token_id)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
