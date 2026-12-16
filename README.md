# FAB capstone: Dispatch (Group NN)

> This is a starter. Replace every section below with your own content, then delete this note.
> The headings follow "What the README must contain" on the Dispatch tab of the capstone page.

## Group

Group number:

| Full name | Email |
| --- | --- |
|  |  |
|  |  |
|  |  |
|  |  |
|  |  |

## Repository overview

What is in this repository, and its folder structure.

```
fab-capstone-group-NN/
├── README.md          # pipeline overview, run instructions, EDA summary
├── eda.ipynb          # exploratory data analysis
├── src/               # pipeline code
│   └── ...
├── requirements.txt   # dependencies (or pyproject.toml and uv.lock)
└── slides.pdf         # your presentation
```

## How to run

1. Put the dataset at `data/delivery.db`. Do not commit it.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the pipeline from the base of the repository:

   ```bash
   python src/pipeline.py
   ```

How to change the pipeline's parameters:

## Pipeline design

The logical steps of the pipeline. A flow chart helps.

## EDA summary

The key findings from your EDA, and the choices you made in the pipeline because of them. Keep the detail in `eda.ipynb`.

## Feature processing

| Feature | How it is processed |
| --- | --- |
|  |  |

## Models

Your choice of models for each machine learning task, with reasons.

## Evaluation

How you evaluated the models, with each metric explained.

## Deployment considerations

Other considerations for deploying the models.
