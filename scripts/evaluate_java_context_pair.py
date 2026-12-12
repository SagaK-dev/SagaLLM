"""Re-evaluate pinned v0.18 base and best checkpoints on identical Java prompts.

Compile only; never execute generated Java. Does not retrain or select weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sagallm import java_instruction_sft as sft
from sagallm.java_diverse_corpus import verify_java_diverse_corpus
from sagallm.model import SagaTransformer
from sagallm.tokenization import load_tokenizer
from sagallm.training import restore_checkpoint


def evaluate(base: Path, best: Path, tokenizer_file: Path, dataset: Path,
             *, cases: int = 8) -> dict:
    if not 1 <= cases <= 12:
        raise ValueError("Cases must be between 1 and 12")
    state, original, best_state, config = sft.load_pinned_context_pair(base, best, tokenizer_file)
    verify_java_diverse_corpus(dataset)
    tokenizer = load_tokenizer(tokenizer_file)
    rows, counts = sft.read_split(dataset, "test", tokenizer, config.max_position_embeddings,
                                  original_context=original.max_position_embeddings)
    if len(rows) < cases:
        raise ValueError("Too few accepted test examples for the paired comparison")
    # Validate benchmark reference sources independently of generated output.
    # Do not use test references for checkpoint or decoding hyperparameter selection.
    references = sft.compile_heldout_references(rows, max_cases=cases)
    model = SagaTransformer(config)
    model.eval()
    sft.restore_verified_base_weights(model, state, original)
    baseline = sft.heldout_compilation(model, tokenizer, rows, max_cases=cases)
    restore_checkpoint(best_state, model)
    selected = sft.heldout_compilation(model, tokenizer, rows, max_cases=cases)
    return {
        "status": "PAIRED_COMPILE_ONLY",
        "baseline_sha256": sft.V017_SFT_BEST_SHA256,
        "best_sha256": sft.V018_SFT_BEST_SHA256,
        "tokenizer_sha256": sft.V016_TOKENIZER_SHA256,
        "test_split": counts,
        "reference_compilation": references,
        "base": baseline,
        "best": selected,
        "java_executed": False,
        "root_cause": "NOT_ESTABLISHED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--best", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("Refuse to overwrite evaluation evidence")
    result = evaluate(args.base, args.best, args.tokenizer, args.dataset, cases=args.cases)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({"status": result["status"],
                      "base_compiled": result["base"]["compiled"],
                      "best_compiled": result["best"]["compiled"],
                      "root_cause": result["root_cause"]}))


if __name__ == "__main__":
    main()
