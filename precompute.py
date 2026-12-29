import os
import sys
import time
import gc
import numpy as np
import pyarrow.parquet as pq
import onnxruntime as ort
from pathlib import Path
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download, HfApi

from config import NUM_CORES


def _onnx_providers():
    if (
        os.environ.get("JEPA_ONNX_GPU", "0") == "1"
        and "CUDAExecutionProvider" in ort.get_available_providers()
    ):
        try:
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
        except Exception:
            pass
        return [
            ("CUDAExecutionProvider", {
                "device_id": int(os.environ.get("JEPA_ONNX_DEVICE_ID", "0"))
            }),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]


def precompute_embeddings(config):
    """
    Предвычисляет BGE embeddings из датасета и сохраняет в shards.
    Использует ONNX для инференса, mmap для памяти.
    """
    if config.total_examples == 0:
        config.total_examples = config.num_files_to_process * config.examples_per_file

    print("=" * 60)
    print("🚀 ЭТАП 1: ПРЕДВЫЧИСЛЕНИЕ EMBEDDINGS (Весь датасет)")
    print("=" * 60)
    print(f"📁 Файлов для обработки: {config.num_files_to_process}")
    print(f"📊 Примеров с каждого файла: {config.examples_per_file}")
    print(f"🎯 Всего примеров: {config.total_examples}")

    shards_dir = Path(config.shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)

    existing_shards = list(shards_dir.glob("embeddings_*.npy"))
    if existing_shards:
        print(f"⚠️  Найдено {len(existing_shards)} существующих шардов.")
        response = os.environ.get("JEPA_FORCE_RECOMPUTE")
        if response is None:
            response = input("Удалить и пересоздать? (y/n): ").strip().lower() if sys.stdin.isatty() else "n"
        response = response.strip().lower()
        if response == 'y':
            for f in shards_dir.glob("*.npy"):
                f.unlink()
            print("🗑  Старые шарды удалены")
        else:
            print("✅ Используем существующие шарды")
            return

    print("📦 Загрузка ONNX модели...")
    if not Path(config.model_path).exists():
        print(f"❌ Папка {config.model_path} не найдена!")
        sys.exit(1)

    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    onnx_files = sorted([f for f in os.listdir(config.model_path) if f.endswith('.onnx')])

    # Агрессивная оптимизация ONNX Runtime
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = NUM_CORES
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    ort_session = ort.InferenceSession(
        os.path.join(config.model_path, onnx_files[0]),
        sess_options=sess_options,
        providers=_onnx_providers()
    )

    expected_inputs = [inp.name for inp in ort_session.get_inputs()]
    print(f"📥 Модель ожидает входы: {expected_inputs}")

    print(f"\n🔍 Поиск parquet-файлов в {config.dataset_name}...")
    api = HfApi()
    try:
        all_files = api.list_repo_files(repo_id=config.dataset_name, repo_type="dataset")
    except Exception as e:
        print(f"❌ Ошибка доступа к репозиторию: {e}")
        sys.exit(1)

    config_path = config.dataset_config.replace("-", "/") if config.dataset_config else ""
    parquet_files = [
        f for f in all_files
        if f.endswith('.parquet') and config_path in f
    ]
    parquet_files = sorted(parquet_files)

    if not parquet_files:
        print("❌ Parquet файлы не найдены!")
        sys.exit(1)

    files_to_process = parquet_files[:config.num_files_to_process]
    print(f"✅ Будет обработано файлов: {len(files_to_process)}")

    temp_dl_dir = Path(os.environ.get("JEPA_TMP_DIR", "./tmp_jepa/temp_downloads"))
    temp_dl_dir.mkdir(parents=True, exist_ok=True)

    onnx_batch_size = int(os.environ.get("JEPA_ONNX_BATCH", "32"))
    current_shard_idx = 0
    emb_buffer = []
    mask_buffer = []
    total_processed = 0
    start_time = time.time()

    file_idx = -1
    for file_idx, parquet_path in enumerate(files_to_process):
        file_processed = 0
        print(f"\n{'='*60}")
        print(f"📥 [{file_idx+1}/{len(files_to_process)}] Скачивание: {parquet_path}")
        print(f"{'='*60}")

        gc.collect()

        try:
            local_path = hf_hub_download(
                repo_id=config.dataset_name,
                filename=parquet_path,
                repo_type="dataset",
                local_dir=str(temp_dl_dir),
                force_download=False
            )
            file_size_gb = os.path.getsize(local_path) / (1024**3)
            print(f"   ✅ Скачано: {file_size_gb:.2f} GB")
        except Exception as e:
            print(f"   ❌ Ошибка скачивания: {e}, пропускаем")
            continue

        try:
            parquet_file = pq.ParquetFile(local_path)
        except Exception as e:
            print(f"   ❌ Ошибка открытия parquet: {e}")
            if config.delete_parquet_after:
                try:
                    os.remove(local_path)
                except:
                    pass
            continue

        texts_buffer = []

        try:
            for batch in parquet_file.iter_batches(batch_size=config.parquet_batch_size, columns=['text']):
                if file_processed >= config.examples_per_file:
                    break

                df_batch = batch.to_pandas()
                texts = df_batch['text'].dropna().tolist()
                texts = [t for t in texts if isinstance(t, str) and len(t) > 10]
                texts_buffer.extend(texts)

                del df_batch, batch, texts
                gc.collect()

                while len(texts_buffer) >= onnx_batch_size and file_processed < config.examples_per_file:
                    onnx_texts = texts_buffer[:onnx_batch_size]
                    texts_buffer = texts_buffer[onnx_batch_size:]

                    try:
                        inputs = tokenizer(
                            onnx_texts, padding='max_length', truncation=True,
                            max_length=config.max_seq_len, return_tensors="np"
                        )

                        ort_inputs = {
                            "input_ids": inputs["input_ids"].astype(np.int64),
                            "attention_mask": inputs["attention_mask"].astype(np.int64)
                        }

                        if "token_type_ids" in expected_inputs:
                            if "token_type_ids" in inputs:
                                ort_inputs["token_type_ids"] = inputs["token_type_ids"].astype(np.int64)
                            else:
                                ort_inputs["token_type_ids"] = np.zeros_like(inputs["input_ids"], dtype=np.int64)

                        outputs = ort_session.run(None, ort_inputs)
                        embeddings = outputs[0].astype(np.float32)

                        # L2 normalization
                        norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
                        embeddings = embeddings / np.maximum(norms, 1e-9)
                        masks = (inputs["attention_mask"] == 0)

                        emb_buffer.append(embeddings)
                        mask_buffer.append(masks)

                    except Exception as e:
                        print(f"\n   ⚠️  Ошибка инференса: {e}")
                        continue

                    file_processed += len(onnx_texts)
                    total_processed += len(onnx_texts)

                    if file_processed % 1000 < onnx_batch_size:
                        elapsed = time.time() - start_time
                        speed = total_processed / elapsed if elapsed > 0 else 0
                        eta = (config.total_examples - total_processed) / speed if speed > 0 else 0
                        print(f"\r   📊 Файл: {file_processed}/{config.examples_per_file} | Всего: {total_processed}/{config.total_examples} | Скорость: {speed:.1f} ex/s | ETA: {eta/60:.1f} мин", end='', flush=True)

                    # Проверяем объём буфера и сохраняем shard если нужно
                    total_in_buffer = sum(len(e) for e in emb_buffer)
                    if total_in_buffer >= config.shard_size:
                        all_embs = np.concatenate(emb_buffer, axis=0)
                        all_masks = np.concatenate(mask_buffer, axis=0)

                        emb_path = shards_dir / f"embeddings_{current_shard_idx:03d}.npy"
                        mask_path = shards_dir / f"masks_{current_shard_idx:03d}.npy"

                        np.save(emb_path, all_embs)
                        np.save(mask_path, all_masks)
                        print(f"\n   💾 Shard {current_shard_idx}: {len(all_embs)} примеров")

                        del all_embs, all_masks
                        emb_buffer = []
                        mask_buffer = []
                        current_shard_idx += 1
                        gc.collect()

                if file_processed >= config.examples_per_file:
                    break

        except Exception as e:
            print(f"\n   ❌ Ошибка чтения: {e}")

        del parquet_file
        gc.collect()

        if config.delete_parquet_after:
            try:
                os.remove(local_path)
                print(f"\n   🗑  Удалён parquet (освобождено {file_size_gb:.2f} GB)")
            except Exception as e:
                print(f"\n   ⚠️  Не удалось удалить файл: {e}")

        print(f"\n   ✅ Файл обработан: {file_processed} примеров")

        if total_processed >= config.total_examples:
            break

    # Сохраняем остаток в последний shard
    if emb_buffer:
        all_embs = np.concatenate(emb_buffer, axis=0)
        all_masks = np.concatenate(mask_buffer, axis=0)
        emb_path = shards_dir / f"embeddings_{current_shard_idx:03d}.npy"
        mask_path = shards_dir / f"masks_{current_shard_idx:03d}.npy"
        np.save(emb_path, all_embs)
        np.save(mask_path, all_masks)
        print(f"\n💾 Shard {current_shard_idx}: {len(all_embs)} примеров (финальный)")

    total_time = time.time() - start_time
    print(f"\n\n{'='*60}")
    print(f"✅ ПРЕДВЫЧИСЛЕНИЕ ЗАВЕРШЕНО!")
    print(f"{'='*60}")
    print(f"   Время: {total_time/60:.1f} минут")
    print(f"   Обработано файлов: {file_idx + 1}")
    print(f"   Всего примеров: {total_processed}")
    print(f"   Шардов создано: {current_shard_idx + 1}")
    print(f"   Размер шардов: ~{sum(f.stat().st_size for f in shards_dir.glob('*.npy')) / 1e9:.2f} GB")
