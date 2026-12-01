"""Hiperparâmetros do fine-tuning para classificação num lugar só (seções 6.4 a 6.7).

O mesmo molde do TrainingConfig da Sprint 5: dataclass congelada, nomes do
livro, validação na construção, `dataclasses.replace` para os experimentos
variarem uma coisa de cada vez e `asdict` para ir junto com os pesos salvos.
Os padrões são os do capítulo 6: quem não mexe em nada refaz o livro.
"""

from dataclasses import dataclass

from src.model import GPT2_CONFIGS

from .data import SPAM_SEED


@dataclass(frozen=True)
class ClassificationConfig:
    """Configuração completa de um fine-tuning para classificação.

    Attributes:
        model_name: tamanho do GPT-2 de partida (chave de GPT2_CONFIGS).
        pretrained: True carrega os pesos da OpenAI; False parte de pesos
            aleatórios, com a mesma arquitetura (a comparação do Entregável 4).
        drop_rate: dropout durante o fine-tuning; 0,0 no livro (p. 182).
        num_classes: saídas da cabeça nova.
        trainable_blocks: blocos treináveis, contando de cima; None = o modelo
            inteiro (exercício 6.2). Ver freeze_for_classification.
        train_final_norm: a LayerNorm final treina junto com a cabeça.
        token_index: posição da sequência que decide a classe; -1 é a última.
        max_length: tamanho das sequências; None = a maior mensagem do treino.
        num_epochs, batch_size, learning_rate, weight_decay: o treino da
            seção 6.7 -- 5 épocas, lotes de 8, AdamW com lr 5e-5 e wd 0,1.
        eval_freq: a cada quantos passos as perdas são avaliadas.
        eval_iter: lotes por avaliação (perdas e acurácias); None = todos.
        seed: semente da cabeça nova e do treino (a mesma 123 dos dados).
    """

    model_name: str = "gpt2-small"
    pretrained: bool = True
    drop_rate: float = 0.0
    num_classes: int = 2
    trainable_blocks: int | None = 1
    train_final_norm: bool = True
    token_index: int = -1
    max_length: int | None = None
    num_epochs: int = 5
    batch_size: int = 8
    learning_rate: float = 5e-5
    weight_decay: float = 0.1
    eval_freq: int = 50
    eval_iter: int | None = 5
    seed: int = SPAM_SEED

    def __post_init__(self) -> None:
        """Rejeita valores que só falhariam no meio do treino.

        Raises:
            ValueError: modelo desconhecido, contagem não positiva ou taxa fora
                do domínio.
        """
        if self.model_name not in GPT2_CONFIGS:
            raise ValueError(f"model_name={self.model_name!r} desconhecido; use {sorted(GPT2_CONFIGS)}")
        if self.num_classes < 2:
            raise ValueError(f"num_classes={self.num_classes}: classificar pede pelo menos 2 classes")
        for nome, valor in {"batch_size": self.batch_size, "eval_freq": self.eval_freq}.items():
            if valor < 1:
                raise ValueError(f"{nome}={valor} precisa ser positivo")
        for nome, valor in {
            "eval_iter": self.eval_iter,
            "max_length": self.max_length,
        }.items():
            if valor is not None and valor < 1:
                raise ValueError(f"{nome}={valor} precisa ser positivo ou None")
        if self.trainable_blocks is not None and self.trainable_blocks < 0:
            raise ValueError(f"trainable_blocks={self.trainable_blocks} não pode ser negativo")
        if self.num_epochs < 0:
            raise ValueError(f"num_epochs={self.num_epochs} não pode ser negativo")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate={self.learning_rate} precisa ser positiva")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay={self.weight_decay} não pode ser negativo")
        if not 0.0 <= self.drop_rate < 1.0:
            raise ValueError(f"drop_rate={self.drop_rate} fora de [0, 1)")


# O fine-tuning do capítulo 6: GPT-2 small pré-treinado, cabeça de 2 classes,
# último bloco e norma final treináveis, 5 épocas de AdamW com lr 5e-5.
BOOK_CLASSIFICATION_CONFIG = ClassificationConfig()
