# CS520-Fab4-Project
Final Project Repo for MSR Mining Challenge 2027: GitSkill focused

Our project analyzes skill structure, reuse, duplication, and maintenance using the GitSkills dataset.

## Team Setup

1. Accept the GitHub repository invitation.
2. On this repository's GitHub page, click **Code → HTTPS** and copy the URL.
3. Open VS Code and press **Ctrl + Shift + P**.
4. Select **Git: Clone**, paste the URL, and choose where to save the project.
5. Click **Open** when cloning finishes.

## Dataset Setup

Each member must download the dataset separately.

1. Visit the [GitSkills sample repository](https://github.com/giuseppedestefanis/gitskills-sample).
2. Download `agent_skills_sample.zip` and extract it.
3. Create a `data` folder inside your cloned project folder.
4. Move `agent_skills_sample.db` into it.

The database should be located at:

    data/agent_skills_sample.db

The dataset is ignored by Git and will not be uploaded to GitHub.

## Check Your Setup

With Python installed, open **Terminal → New Terminal** in VS Code.
From the project's main folder, run:

    python scripts/inspect_data.py

On Windows, if `python` is not recognized, try:

    py scripts/inspect_data.py

The script should print the database tables, columns, and basic counts.

## Sharing Changes

Before starting work, pull the latest changes:

    git pull

After finishing a task, stage only the files you changed, commit, and push.
For example:

    git add scripts/inspect_data.py
    git commit -m "Add database inspection script"
    git push

Coordinate before editing the same file. Share code, notes, and small results;
do not upload the database or dataset ZIP.

## Evaluation

`docs/EVALUATION.md` lists the metrics and statistical tests available for each
research question, what each one tells us, and which ones the sanity checks
recommend. To rerun the checks:

    pip install -r requirements.txt
    python scripts/eval_sanity_checks.py

Results are written to `results/eval/` and figures to `figures/eval_*.png`.
