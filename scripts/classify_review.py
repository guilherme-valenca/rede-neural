#!/usr/bin/env python3
import argparse
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras


DEFAULT_MODEL_PATH = Path("models/review_recommendation_bilingual.pkl")
NOTEBOOK_MODEL_PATH = Path("models/imdb_keras_text_classifier.pkl")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Classifica uma avaliação em português ou inglês como positiva/recomenda ou negativa/não recomenda.",
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Caminho para um arquivo .txt ou texto literal para classificar.",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Caminho para o arquivo .pkl. O padrão é o modelo bilíngue treinado por script.",
    )
    parser.add_argument(
        "--file",
        action="store_true",
        help="Força a leitura do argumento input como caminho de arquivo.",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Força o uso do argumento input como texto literal.",
    )
    return parser.parse_args()


def read_input(args):
    if args.file and args.text:
        raise ValueError("Use apenas --file ou --text, não ambos.")

    user_input = args.input
    if not user_input:
        user_input = input("Digite o caminho de um .txt ou cole uma avaliação em português ou inglês: ").strip()

    if not user_input:
        raise ValueError("Nenhum texto foi informado.")

    candidate_path = Path(user_input).expanduser()
    if args.file:
        return candidate_path.read_text(encoding="utf-8")
    if args.text:
        return user_input
    if candidate_path.exists() and candidate_path.is_file():
        return candidate_path.read_text(encoding="utf-8")
    return user_input


def tokenize(text):
    return re.findall(r"[a-zA-Z']+", text.lower())


def text_to_sequence(text, word_index, num_words):
    sequence = [1]
    for token in tokenize(text):
        index = word_index.get(token, 2)
        if index >= num_words:
            index = 2
        sequence.append(index)
    return sequence


def predict_legacy_imdb_review(text, bundle):
    model = bundle["model"]
    word_index = bundle["word_index"]
    config = bundle["config"]

    sequence = text_to_sequence(
        text=text,
        word_index=word_index,
        num_words=config["num_words"],
    )
    padded = keras.preprocessing.sequence.pad_sequences(
        [sequence],
        value=word_index["<PAD>"],
        padding=config["padding"],
        maxlen=config["max_len"],
    )

    probability = float(model.predict(padded, verbose=0)[0][0])
    threshold = config["threshold"]
    predicted_class = int(probability >= threshold)
    label = config["class_names"][predicted_class]

    return {
        "label": label,
        "probability": probability,
        "threshold": threshold,
        "tokens": len(sequence) - 1,
        "mode": "legacy_imdb",
    }


def predict_raw_text_review(text, bundle):
    model = bundle["model"]
    config = bundle["config"]
    probability = float(model.predict(np.array([text], dtype=object), verbose=0)[0][0])
    threshold = config["threshold"]
    predicted_class = int(probability >= threshold)
    label = config["class_names"][predicted_class]
    return {
        "label": label,
        "probability": probability,
        "threshold": threshold,
        "tokens": len(tokenize(text)),
        "mode": "raw_text",
        "languages": config.get("languages", []),
    }


def predict_review(text, bundle):
    if bundle.get("config", {}).get("input_type") == "raw_text":
        return predict_raw_text_review(text, bundle)
    return predict_legacy_imdb_review(text, bundle)


def main():
    args = parse_args()
    model_path = Path(args.model).expanduser()

    if not model_path.exists():
        print(f"Modelo não encontrado: {model_path}", file=sys.stderr)
        if model_path == DEFAULT_MODEL_PATH:
            print("Execute primeiro: python3 scripts/train_review_classifier.py", file=sys.stderr)
            print(f"O modelo antigo do notebook continua em: {NOTEBOOK_MODEL_PATH}", file=sys.stderr)
        else:
            print("Verifique o caminho informado em --model.", file=sys.stderr)
        return 1

    try:
        text = read_input(args)
        with model_path.open("rb") as file:
            bundle = pickle.load(file)
        result = predict_review(text, bundle)
    except Exception as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    print("Classificação concluída")
    print(f"Resultado: {result['label']}")
    print(f"Probabilidade da classe positiva/recomenda: {result['probability']:.4f}")
    print(f"Limiar usado: {result['threshold']:.2f}")
    print(f"Tokens aproximados no texto: {result['tokens']}")
    if result["mode"] == "legacy_imdb":
        print("Modelo usado: legado IMDB do notebook, treinado apenas em inglês.")
    else:
        print("Modelo usado: bilíngue IMDB + B2W, treinado para textos em português e inglês.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
