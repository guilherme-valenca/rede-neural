#!/usr/bin/env python3
import argparse
import csv
import io
import pickle
import random
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras


B2W_URL = "https://raw.githubusercontent.com/americanas-tech/b2w-reviews01/main/B2W-Reviews01.csv"
DEFAULT_MODEL_PATH = Path("models/review_recommendation_bilingual.pkl")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treina um classificador binário com IMDB em inglês e B2W em português.",
    )
    parser.add_argument(
        "--b2w-csv",
        default=B2W_URL,
        help="URL raw ou caminho local para B2W-Reviews01.csv. Por padrão, lê remotamente a cada treino.",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_MODEL_PATH),
        help="Caminho do arquivo .pkl a ser exportado.",
    )
    parser.add_argument("--max-tokens", type=int, default=20000)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--b2w-limit",
        type=int,
        default=None,
        help="Limita a quantidade de linhas B2W para testes rápidos.",
    )
    return parser.parse_args()


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def decode_imdb_review(sequence, reverse_word_index):
    return " ".join(reverse_word_index.get(index, "") for index in sequence if index > 3)


def load_imdb_examples(num_words):
    imdb = keras.datasets.imdb
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=num_words)

    word_index = imdb.get_word_index()
    word_index = {word: index + 3 for word, index in word_index.items()}
    reverse_word_index = {index: word for word, index in word_index.items()}

    sequences = list(x_train) + list(x_test)
    labels = np.concatenate([y_train, y_test]).astype("int32")
    texts = [decode_imdb_review(sequence, reverse_word_index) for sequence in sequences]
    sources = ["imdb"] * len(texts)
    return texts, labels, sources


def open_csv_source(source):
    if source.startswith(("http://", "https://")):
        response = urllib.request.urlopen(source, timeout=120)
        return io.TextIOWrapper(response, encoding="utf-8", errors="replace", newline="")
    return Path(source).open("r", encoding="utf-8", newline="")


def load_b2w_examples(source, limit=None):
    texts = []
    labels = []
    sources = []

    with open_csv_source(source) as file:
        reader = csv.DictReader(file)
        for row in reader:
            raw_label = (row.get("recommend_to_a_friend") or "").strip()
            if raw_label not in {"Yes", "No"}:
                continue

            title = (row.get("review_title") or "").strip()
            review = (row.get("review_text") or "").strip()
            text = f"{title}. {review}".strip(". ").strip()
            if not text:
                continue

            texts.append(text)
            labels.append(1 if raw_label == "Yes" else 0)
            sources.append("b2w")

            if limit is not None and len(texts) >= limit:
                break

    return texts, np.array(labels, dtype="int32"), sources


def split_examples(texts, labels, sources, seed):
    texts = np.array(texts, dtype=object)
    labels = np.array(labels, dtype="int32")
    sources = np.array(sources, dtype=object)
    stratify_key = np.array([f"{source}_{label}" for source, label in zip(sources, labels)])

    x_train, x_temp, y_train, y_temp, source_train, source_temp, strat_train, strat_temp = train_test_split(
        texts,
        labels,
        sources,
        stratify_key,
        test_size=0.30,
        random_state=seed,
        stratify=stratify_key,
    )
    x_val, x_test, y_val, y_test, source_val, source_test = train_test_split(
        x_temp,
        y_temp,
        source_temp,
        test_size=0.50,
        random_state=seed,
        stratify=strat_temp,
    )
    return x_train, y_train, source_train, x_val, y_val, source_val, x_test, y_test, source_test


def build_model(max_tokens, sequence_length, embedding_dim):
    vectorizer = keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=sequence_length,
    )
    model = keras.Sequential([
        keras.layers.Input(shape=(1,), dtype=tf.string),
        vectorizer,
        keras.layers.Embedding(max_tokens, embedding_dim),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model, vectorizer


def print_distribution(name, labels, sources):
    print(f"\n{name}: {len(labels)} exemplos")
    for source in sorted(set(sources)):
        mask = sources == source
        counts = np.bincount(labels[mask], minlength=2)
        print(f"- {source}: classe 0={counts[0]} | classe 1={counts[1]}")


def evaluate_split(name, model, texts, labels, sources):
    probabilities = model.predict(texts, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype("int32")
    print(f"\n{name}")
    print(confusion_matrix(labels, predictions))
    print(classification_report(
        labels,
        predictions,
        target_names=["negativa/não", "positiva/sim"],
        digits=4,
        zero_division=0,
    ))

    for source in sorted(set(sources)):
        mask = sources == source
        print(f"{name} - {source}")
        print(classification_report(
            labels[mask],
            predictions[mask],
            target_names=["negativa/não", "positiva/sim"],
            digits=4,
            zero_division=0,
        ))


def balanced_class_weight(labels):
    counts = np.bincount(labels, minlength=2)
    total = counts.sum()
    return {
        class_id: total / (len(counts) * count)
        for class_id, count in enumerate(counts)
        if count > 0
    }


def main():
    args = parse_args()
    set_seeds(args.seed)

    print("Carregando IMDB...")
    imdb_texts, imdb_labels, imdb_sources = load_imdb_examples(args.max_tokens)
    print(f"IMDB: {len(imdb_texts)} exemplos")

    print("Carregando B2W...")
    print(f"Fonte B2W: {args.b2w_csv}")
    b2w_texts, b2w_labels, b2w_sources = load_b2w_examples(args.b2w_csv, args.b2w_limit)
    print(f"B2W: {len(b2w_texts)} exemplos")

    texts = imdb_texts + b2w_texts
    labels = np.concatenate([imdb_labels, b2w_labels])
    sources = np.array(imdb_sources + b2w_sources, dtype=object)

    x_train, y_train, source_train, x_val, y_val, source_val, x_test, y_test, source_test = split_examples(
        texts,
        labels,
        sources,
        args.seed,
    )

    print_distribution("Treino", y_train, source_train)
    print_distribution("Validação", y_val, source_val)
    print_distribution("Teste", y_test, source_test)

    model, vectorizer = build_model(args.max_tokens, args.sequence_length, args.embedding_dim)
    print("\nAdaptando vocabulário...")
    vectorizer.adapt(x_train)

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )

    print("Treinando modelo bilíngue...")
    class_weight = balanced_class_weight(y_train)
    print(f"Pesos de classe: {class_weight}")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early_stop],
        class_weight=class_weight,
        verbose=2,
    )

    evaluate_split("Avaliação no teste combinado", model, x_test, y_test, source_test)

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "config": {
            "input_type": "raw_text",
            "threshold": 0.5,
            "class_names": {0: "negativa/não recomenda", 1: "positiva/recomenda"},
            "languages": ["pt-BR", "en"],
            "sources": ["imdb", "b2w"],
            "task": "binary_review_recommendation_or_sentiment",
            "max_tokens": args.max_tokens,
            "sequence_length": args.sequence_length,
            "embedding_dim": args.embedding_dim,
        },
        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
    }
    with output_path.open("wb") as file:
        pickle.dump(bundle, file)

    print(f"\nModelo exportado: {output_path.resolve()}")
    print("Modelo antigo do notebook permanece em models/imdb_keras_text_classifier.pkl.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
