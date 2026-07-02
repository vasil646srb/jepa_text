import argparse
from config import Config
from precompute import precompute_embeddings
from train import train_jepa


def main():
    parser = argparse.ArgumentParser(description="Text-JEPA: Precompute + Train")
    parser.add_argument("--precompute", action="store_true", help="Только предвычисление embeddings")
    parser.add_argument("--train", action="store_true", help="Только обучение")
    parser.add_argument("--all", action="store_true", help="Precompute + Train последовательно")
    parser.add_argument("--resume", type=str, default=None, help="Путь к чекпоинту для восстановления")
    parser.add_argument("--total-examples", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    args = parser.parse_args()

    config = Config()

    if args.total_examples: config.total_examples = args.total_examples
    if args.shard_size: config.shard_size = args.shard_size
    if args.total_steps: config.total_steps = args.total_steps

    mode = "precompute" if args.precompute else ("train" if args.train else "all")

    print(f"🎯 Режим: {mode}")
    print(f"📊 Примеров для precompute: {config.total_examples}")
    print(f"🔢 Шагов обучения: {config.total_steps}")
    print(f"💾 Shard size: {config.shard_size}")

    if mode in ["precompute", "all"]:
        precompute_embeddings(config)
    if mode in ["train", "all"]:
        train_jepa(config, resume_checkpoint=args.resume)


if __name__ == "__main__":
    main()