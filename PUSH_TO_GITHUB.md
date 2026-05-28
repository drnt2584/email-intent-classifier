# Push This Repo to github.com/drnt2584

Step-by-step for getting `email-intent-classifier` onto your GitHub account.

> Your real CSVs and the two `.mlproj` folders are listed in `.gitignore` so they will **not** be uploaded — only the Python scripts, sample data, trained `.mlmodel` files, and docs go up. Verify with the safety-check grep below.

---

## 0. Folder rename (one-off, recommended)

GitHub repo names can't contain spaces, but your local folder does (`email classifier`). Rename it first so the local folder matches the repo name:

```bash
mv "/Users/drnt/AI/email classifier" "/Users/drnt/AI/email-intent-classifier"
cd "/Users/drnt/AI/email-intent-classifier"
```

(If you skip this, all the commands below still work — just keep using the quoted path with the space.)

---

## 1. Create the empty repo on GitHub

1. Go to https://github.com/new (sign in as `drnt2584`).
2. Repository name: `email-intent-classifier`
3. **Public**.
4. Don't tick README / .gitignore / license — you already have them.
5. Click **Create repository**.

---

## 2. Initialise locally

```bash
cd "/Users/drnt/AI/email-intent-classifier"   # or with the space if you didn't rename
git init -b main
git add .

# CRITICAL — verify no real data is staged
git status | grep -E "eclass\.csv|cleaned_eclass\.csv|updated_cleaned_eclass\.csv|final_cleaned_eclass\.csv|text_data_with_labels\.csv|textdata\.csv|zeroshot\.csv|\.mlproj/"
# ↑ this MUST print NOTHING. If anything shows up, the .gitignore isn't catching it. Stop and tell me.

git commit -m "Initial commit: email intent classifier — 13 intents, 5 architectures (KMeans / BART zero-shot / Create ML)"
```

---

## 3. Wire up the remote and push

```bash
git remote add origin https://github.com/drnt2584/email-intent-classifier.git
git push -u origin main
```

When it asks:
- **Username:** `drnt2584`
- **Password:** paste your `ghp_...` PAT

Repo will be live at **https://github.com/drnt2584/email-intent-classifier**.

---

## 4. Polish the repo page

On the GitHub repo page:

1. Click ⚙️ next to **About** in the right sidebar:
   - **Description:** `Email intent classifier — 13 business intents, 5 model architectures (KMeans · BART zero-shot · Create ML BERT/ELMO/MaxEnt/Static).`
   - **Topics:** `nlp` · `text-classification` · `bert` · `zero-shot` · `coreml` · `create-ml` · `scikit-learn` · `huggingface` · `tfidf` · `kmeans`
2. Confirm the README renders with banner + architecture diagram.
3. Pin to your profile.

---

## 5. The links to send the MDEC officer

> **GitHub:** https://github.com/drnt2584/email-intent-classifier  
> **Case study:** https://github.com/drnt2584/email-intent-classifier/blob/main/PORTFOLIO.md  
> **Companion projects:**
> - https://github.com/drnt2584/advanced_segment_clustering
> - https://github.com/drnt2584/ImgClass_Gender

---

## Common snags

| Problem | Fix |
|---|---|
| `git status` shows real CSVs or `.mlproj/` as staged | `.gitignore` wasn't loaded before `git add`. Run `git rm --cached -r *.csv MyTextClassifier.mlproj genmclass.mlproj` then re-`git add .` |
| Push rejected — "remote contains work…" | `git pull origin main --rebase --allow-unrelated-histories` then `git push -u origin main` |
| Folder name has space, git complains | Wrap the path in quotes: `cd "/Users/drnt/AI/email classifier"` — or just do the rename in step 0. |
| Want to nuke history and start over | `rm -rf .git && git init -b main` then redo from step 2. |
