import argparse
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from app.config import settings
from app.face_encoder import FaceEncoder


def evaluate_directory(known_faces_dir: Path, threshold: float) -> None:
    """
    Benchmarks embedding extraction latency and pairwise cosine similarity
    (genuine same-person vs impostor different-person pairs) on an image folder.
    """
    encoder = FaceEncoder(video_mode=False)
    embeddings_by_person: Dict[str, List[np.ndarray]] = {}
    latencies_ms: List[float] = []

    for filename in sorted(os.listdir(known_faces_dir)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        person = os.path.splitext(filename)[0].split("_")[0].split("-")[0].capitalize()
        img = cv2.imread(str(known_faces_dir / filename))
        if img is None:
            continue

        t0 = time.perf_counter()
        emb = encoder.encode_image(img)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if emb is not None:
            latencies_ms.append(elapsed_ms)
            embeddings_by_person.setdefault(person, []).append(emb)

    if not latencies_ms:
        print("No valid face images found to benchmark.")
        return

    mean_ms = statistics.mean(latencies_ms)
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    print(f"Images benchmarked : {len(latencies_ms)}")
    print(f"Unique identities  : {len(embeddings_by_person)}")
    print(f"Mean latency       : {mean_ms:.1f} ms/frame (~{fps:.1f} FPS)")

    genuine_scores: List[float] = []
    impostor_scores: List[float] = []
    people = list(embeddings_by_person.keys())

    for i, p1 in enumerate(people):
        vecs1 = embeddings_by_person[p1]
        for a in range(len(vecs1)):
            for b in range(a + 1, len(vecs1)):
                genuine_scores.append(float(np.dot(vecs1[a], vecs1[b])))
        for j in range(i + 1, len(people)):
            for v1 in vecs1:
                for v2 in embeddings_by_person[people[j]]:
                    impostor_scores.append(float(np.dot(v1, v2)))

    if genuine_scores:
        tp = sum(1 for s in genuine_scores if s >= threshold)
        tar = (tp / len(genuine_scores)) * 100.0
        print(f"Genuine pairs ({len(genuine_scores)}): mean sim={statistics.mean(genuine_scores):.4f}, TAR@{threshold}={tar:.1f}%")
    if impostor_scores:
        fp = sum(1 for s in impostor_scores if s >= threshold)
        far = (fp / len(impostor_scores)) * 100.0
        print(f"Impostor pairs ({len(impostor_scores)}): mean sim={statistics.mean(impostor_scores):.4f}, FAR@{threshold}={far:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark face recognition latency and similarity metrics.")
    parser.add_argument("--dir", type=Path, default=settings.known_faces_dir)
    parser.add_argument("--threshold", type=float, default=settings.cosine_match_threshold)
    args = parser.parse_args()
    evaluate_directory(args.dir, args.threshold)
