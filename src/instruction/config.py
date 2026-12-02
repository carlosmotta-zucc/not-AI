"""Hiperparâmetros do fine-tuning por instruções num lugar só (seções 7.4 a 7.7).

O mesmo molde do ClassificationConfig: dataclass congelada, nomes do livro,
validação na construção, `dataclasses.replace` para os experimentos variarem
uma coisa de cada vez e `asdict` para ir junto com os pesos salvos. Os padrões
são os do capítulo 7: quem não mexe em nada refaz o livro.
"""

from dataclasses import dataclass

from src.model import GPT2_CONFIGS


@dataclass(frozen=True)
class InstructionConfig:
    """Configuração completa de um fine-tuning por instruções.

    Attributes:
        model_name: tamanho do GPT-2 de partida (chave de GPT2_CONFIGS). O
            livro troca o small pelo medium: com 124 M de parâmetros, as
            respostas não ficam boas (p. 226).
        drop_rate: dropout durante o fine-tuning; 0,0 no livro.
        batch_size: entradas por lote; 8.
        allowed_max_length: corte das sequências no collate; 1 024.
        mask_prompt: a perda ignora os tokens do prompt (exercício 7.2).
        num_epochs, learning_rate, weight_decay: 2 épocas de AdamW com lr
            5e-5 e wd 0,1 (listing 7.8). Todos os pesos treinam: ao contrário
            do capítulo 6, nada é congelado.
        eval_freq: a cada quantos passos as perdas são avaliadas; 5.
        eval_iter: lotes por avaliação; 5.
        seed: semente do treino (embaralhamento dos lotes); 123.
        sample_tokens: tokens da amostra gulosa do fim de cada época; 50.
        response_tokens: limite de tokens de cada resposta gerada no teste;
            256 (listing 7.9). A geração para antes, no <|endoftext|>.
    """

    model_name: str = "gpt2-medium"
    drop_rate: float = 0.0
    batch_size: int = 8
    allowed_max_length: int | None = 1024
    mask_prompt: bool = False
    num_epochs: int = 2
    learning_rate: float = 5e-5
    weight_decay: float = 0.1
    eval_freq: int = 5
    eval_iter: int | None = 5
    seed: int = 123
    sample_tokens: int = 50
    response_tokens: int = 256

    def __post_init__(self) -> None:
        """Rejeita valores que só falhariam no meio do treino.

        Raises:
            ValueError: modelo desconhecido, contagem não positiva ou taxa fora
                do domínio.
        """
        if self.model_name not in GPT2_CONFIGS:
            raise ValueError(f"model_name={self.model_name!r} desconhecido; use {sorted(GPT2_CONFIGS)}")
        for nome, valor in {
            "batch_size": self.batch_size,
            "eval_freq": self.eval_freq,
            "response_tokens": self.response_tokens,
        }.items():
            if valor < 1:
                raise ValueError(f"{nome}={valor} precisa ser positivo")
        for nome, valor in {
            "eval_iter": self.eval_iter,
            "allowed_max_length": self.allowed_max_length,
        }.items():
            if valor is not None and valor < 1:
                raise ValueError(f"{nome}={valor} precisa ser positivo ou None")
        if self.num_epochs < 0:
            raise ValueError(f"num_epochs={self.num_epochs} não pode ser negativo")
        if self.sample_tokens < 0:
            raise ValueError(f"sample_tokens={self.sample_tokens} não pode ser negativo")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate={self.learning_rate} precisa ser positiva")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay={self.weight_decay} não pode ser negativo")
        if not 0.0 <= self.drop_rate < 1.0:
            raise ValueError(f"drop_rate={self.drop_rate} fora de [0, 1)")


# O fine-tuning do capítulo 7: GPT-2 medium pré-treinado, todos os pesos
# treináveis, 2 épocas de AdamW com lr 5e-5, avaliação a cada 5 passos.
BOOK_INSTRUCTION_CONFIG = InstructionConfig()
