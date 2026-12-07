# Damage Atlas

Damage Atlas estimates building damage from post-disaster satellite imagery. Mark a building in a full scene or upload individual building crops to classify each structure as **no damage**, **minor damage**, **major damage**, or **destroyed**.

![Damage Atlas workspace showing a sample batch of satellite images](docs/workspace.png)

## Quick start

Install Docker with Docker Compose, then run the following commands.

```sh
git clone https://github.com/chanukyalatchubukta/damage-atlas.git
cd damage-atlas
docker compose up -d --build --wait
```

Open [Damage Atlas](http://127.0.0.1:8742). The repository includes the trained ONNX weights and a [sample pack](static/test-images.zip). Inference runs locally on CPU. Stop the app with `docker compose down`. A named volume preserves assessments and review history.

On Windows, double-click **Start Damage Atlas.cmd** to launch the app. The launcher uses Docker when available and falls back to a local Python 3.13 environment.

## Try a first assessment

1. Choose **Mark a building** and select **Load sample scene**. The sample loads with a building already outlined.
2. Select **Assess marked building**. Inspect the highlighted area, building crop, and four class scores.
3. Record a reviewer decision and a note. The assessment log retains the original prediction and all reviewer edits.
4. Open **Assessment log** to filter by review status, search incidents, or export a CSV.

**Compare dates** displays two aligned building crops with a slider. The after image supplies the severity estimate. **Batch uploads** processes up to 16 building crops in one submission. Images can be JPEG, PNG, or WebP, with a 32 MB total request limit.

The [sample guide](samples/START%20HERE.txt) includes bounding boxes and hazard types for two scenes, two image pairs, and four building crops. The [sample results](samples/sample-results.csv) list the human annotations and model predictions separately.

## How it works

A Flask API serves the browser workspace and handles uploads. ONNX Runtime combines two convolutional networks.

- **ResNet-50** uses satellite-pretrained features, a 160 × 160 scene window, and a mask identifying the selected structure.
- **ResNet-18** scores the individual building crop. The service adjusts its class scores when the user supplies a known hazard.

The service combines the two sets of scores using weights selected on validation scenes. It flags major damage, destroyed buildings, and predictions with a top score below 0.75 for review. SQLite stores image previews, model versions, decisions, and review notes in the default deployment.

## Evaluation

Both predictors were evaluated on the same buildings in each row. The scene workflow used the marked footprint and the known hazard where supported.

| Test set | Buildings | Crop baseline | Marked-scene accuracy |
| --- | ---: | ---: | ---: |
| Hurricane Florence and Santa Rosa wildfire | 2,273 | 80.2% | 87.7% |
| Woolsey fire, Tuscaloosa tornado and Sunda tsunami | 2,524 | 74.6% | 79.7% |
| Additional scenes from the same three events | 2,885 | 79.8% | 87.1% |

Partial damage remains difficult to identify from overhead imagery. On the 2,885-building follow-up, the scene model identified 3.1% of minor cases and 15.0% of major cases. Use human review for operational decisions. The model scores are uncalibrated.

See the [evaluation report](models/context_evaluation.json), [per-building predictions](models/context_predictions.csv), and [follow-up results](models/context_confirmation.csv). The [training scripts](scripts/) cover data preparation, CNN fine-tuning, ONNX export, and evaluation.

## Local development

Use Python 3.13 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python app.py
```

Native runs keep their database in `data/`. Set `ATLAS_DATA` to select a different storage directory.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Check readiness and model version |
| POST | `/api/assessments` | Submit multipart images and an optional hazard or incident name |
| GET | `/api/assessments` | List stored assessments |
| GET, POST | `/api/assessments/{id}/reviews` | Read review history or save a decision |
| GET | `/api/export.csv` | Export the assessment log |

```sh
curl -F "images=@samples/crops/minor-damage.jpg" -F "hazard=Hurricane" http://127.0.0.1:8742/api/assessments
```

Repeat the `images` field for a batch. For comparison, provide an additional `before` file. To mark a building, send a full scene and a `building_box` JSON array of left, top, right, and bottom pixel coordinates.

## Multi-worker deployment

Set `ATLAS_DB_PASSWORD` to a URL-safe secret in your shell and keep it for subsequent runs. The cluster uses two Flask workers behind Nginx and shares image previews and reviews through PostgreSQL.

```sh
docker compose -f compose.cluster.yaml up -d --build --wait
```

Open the [local cluster](http://127.0.0.1:8744). Its database volume is separate from the default SQLite deployment.

## Data and attribution

Building annotations come from xBD by Gupta et al. Satellite imagery comes from the Maxar Open Data Program. The bundled samples are for non-commercial demonstration under the applicable xView2 data terms. [xBD paper](https://arxiv.org/abs/1911.09296) · [xView2 terms](https://xview2.org/terms)

The scene encoder uses fMoW geography-aware self-supervised pretraining. [TorchGeo weights](https://huggingface.co/torchgeo/resnet50_fmow_rgb_gassl) · [Research paper](https://arxiv.org/abs/2011.09980) · [Torchvision license](models/TORCHVISION-LICENSE.txt)
