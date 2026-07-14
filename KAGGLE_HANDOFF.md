# Kaggle handoff: manual steps

Everything in this repo runs locally against synthetic data. The steps below are
the ones that need a Kaggle account and therefore cannot be automated here.

## 1. API credentials

1. Log in at kaggle.com, open **Settings** (avatar menu).
2. Under **API**, click **Create New Token**. Kaggle shows a `KGAT_...` token
   **once** and you cannot view it again, so copy it immediately (regenerate a
   fresh one if you lose it or it leaks).
3. Save it where the CLI reads it automatically (this file lives in `~/.kaggle/`,
   outside the repo — never commit it):

   ```sh
   mkdir -p ~/.kaggle
   echo 'KGAT_your_token_here' > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```

   Or, instead of the file, `export KAGGLE_API_TOKEN=KGAT_...` in your shell.
4. Verify: `uv run kaggle competitions list` should print a table, not an auth error.

   > Older Kaggle docs describe a `kaggle.json` username/key file; the CLI still
   > accepts it, but the current token format above is preferred.

## 2. Accept the competition rules

Open <https://www.kaggle.com/competitions/optiver-trading-at-the-close/rules>
and click **I Understand and Accept**. The data download 403s until this is done.

## 3. Download the data

```sh
./scripts/download_data.sh   # ~611MB train.csv into data/raw/
```

## 4. Calibration run (do this BEFORE trusting any of our scores)

Late submissions in this competition show a **public score of 0.0000** — that is
normal; only the private score matters. To confirm the late-submission harness
returns sane private scores, first late-submit one or two known public notebooks
and check the returned private score lands near its documented ballpark:

1. **`sohier/optiver-2023-basic-submission-demo`**
   (<https://www.kaggle.com/code/sohier/optiver-2023-basic-submission-demo>) —
   the host's demo that predicts 0 for every row. Submit it unmodified
   (Copy & Edit -> Save Version -> Submit). Expected private score: roughly the
   mean |target| of the private period, i.e. in the **~5.8–6.0** band. If it
   comes back 0.0000 in the private column too, or wildly outside that band,
   the harness run failed — check the notebook log.
2. **`tomforbes/optiver-trading-at-the-close-introduction`**
   (<https://www.kaggle.com/code/tomforbes/optiver-trading-at-the-close-introduction>) —
   the most-read public LightGBM walkthrough for this competition; its public
   LB score during the competition was ~5.34 (the widely referenced public
   baseline band was ~5.33–5.35). A faithful late run should land in the
   **~5.45–5.55** private band. Note: it was written for the 2023 image — run it
   as a Copy & Edit of the py3.10 demo notebook (see warning below) and expect
   to pin package versions if imports fail.

Reference points for interpreting private scores: 1st place = **5.4030**
(3,225 teams); the winner's published ablation puts a single CatBoost with
strong features (no online learning) at **5.4523**. This project targets
**~5.48–5.53**.

## 5. Submitting this project's model

1. Train on real data: `uv run tatc-train` (after step 3).
2. Create a **private Kaggle Dataset** containing `models/model.txt` and
   `models/features.json`, e.g. named `optiver-tatc-model`.
3. On the competition page, open the demo notebook
   `sohier/optiver-2023-basic-submission-demo` and click **Copy & Edit**.
   **Do not create a fresh notebook**: fresh notebooks get the py3.12 image
   where `optiver2023.make_env()` crashes with
   `ModuleNotFoundError: optiver2023.competition`. The fork inherits the
   pinned py3.10 environment, which works.
4. Replace the notebook body with `notebooks/submission_template.py`, attach
   the model dataset (update `MODEL_DIR` if the dataset name differs), keep
   **Internet OFF**.
5. Save Version (full run), then **Submit** from the version page.
6. Read the **private** score; public will show 0.0000.
