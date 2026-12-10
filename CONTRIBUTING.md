# Contributing

Thanks for helping with Browser Guard.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Wrong verdicts

Open an [issue](https://github.com/Gitguy268/browser-guard/issues/new/choose) with the URL or page text, what the guard did and what it should do. Remove tokens, email addresses and anything private first.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Change the generator in `build_datasets.py` (tracker families, functional keys, injection templates, hard negatives), then rebuild:

   ```sh
   source env.sh
   python fetch_sources.py      # once: web text and public injection sets into data/raw
   python build_datasets.py     # fails its self-check if splits leak
   ```

3. Train, export and score (Apple silicon, about an hour on an M4 Air):

   ```sh
   ./train_all.sh
   python export.py --model runs/url32/best --out models/url_cleaner --name url_cleaner --seq 64 128 --batch 1 4 8 12
   python export.py --model runs/injection/best --out models/injection_guard --name injection_guard --seq 256 384 512
   python eval.py
   ```

4. Don't edit the hand-written test sets (`data/real_urls_test.jsonl`, `data/injection_real_test.jsonl`) to make a score go up. Add new cases to the dev sets instead, and say so in the pull request.
5. Run `node --test js/guard.test.ts` (after `cd js && npm ci`) and open a pull request with the template filled in.
