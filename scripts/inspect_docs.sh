#!/usr/bin/env bash
set -e
echo "First 3 processed docs:"
head -n 3 data/processed/docs_squad_train.jsonl | jq -C .
wc -l data/processed/docs_squad_train.jsonl
