# RGDA OpenVid Automation Pipeline

This code path automates the paper pipeline:

1. take an input image and a text prompt;
2. retrieve a matching OpenVid-1M clip with LanguageBind using a fused text+image query;
3. run a stock Wan image-to-video baseline from the image and prompt;
4. save the Wan baseline video and its first generated frame;
5. run Video-As-Prompt using that first generated frame as the target image and the retrieved OpenVid clip as the motion reference.

## New Code Layout

- `rgda_pipeline/openvid.py`: discovers extracted OpenVid videos and optional metadata.
- `rgda_pipeline/languagebind_embedder.py`: wraps LanguageBind text/video/image embeddings.
- `rgda_pipeline/retrieval.py`: builds and queries a cosine LanguageBind index with weighted text+image queries.
- `rgda_pipeline/wan_baseline.py`: runs baseline Wan image-to-video and records the first frame.
- `rgda_pipeline/vap_runner.py`: calls the existing `scripts/run_vap_wan_demo.py` runner.
- `rgda_pipeline/orchestrator.py`: executes the full pipeline in order.
- `scripts/build_openvid_languagebind_index.py`: builds the OpenVid retrieval index.
- `scripts/run_rgda_openvid_pipeline.py`: one-command local/remote pipeline entrypoint.
- `scripts/submit_rgda_openvid_pipeline_l40.slurm`: Slurm wrapper for the lab L40 server.

## Environment

Install the normal Wan / Video-As-Prompt runtime first, then add:

```bash
pip install -r scripts/requirements_rgda_pipeline.txt
git clone https://github.com/PKU-YuanGroup/LanguageBind /path/to/LanguageBind
pip install -e /path/to/LanguageBind
```

The pipeline expects extracted OpenVid video files. If the dataset is still stored as `OpenVid_part*.zip`, extract the shard(s) you want to index first. The retrieval code can be ready before the dataset is present, but the full OpenVid search will not be meaningful until real extracted clips are available under `--openvid-root`.

## Build the OpenVid Index

```bash
python scripts/build_openvid_languagebind_index.py \
  --openvid-root /home/yudanni/hdd/datasets/OpenVid-1M-subset/extracted \
  --index-dir /home/yudanni/hdd/indexes/openvid_languagebind \
  --languagebind-cache-dir /home/yudanni/hdd/.cache/languagebind \
  --device cuda \
  --batch-size 4
```

For a quick smoke index:

```bash
python scripts/build_openvid_languagebind_index.py \
  --openvid-root /path/to/extracted/openvid \
  --index-dir outputs/openvid_languagebind_smoke \
  --max-videos 16 \
  --device cuda
```

If you have a metadata file with captions, pass `--manifest path/to/metadata.jsonl`. Supported formats are `jsonl`, `json`, `csv`, and `tsv`; common caption columns such as `caption`, `text`, `prompt`, and `description` are detected automatically.

## Run the Full Pipeline

```bash
python scripts/run_rgda_openvid_pipeline.py \
  --image /path/to/input.png \
  --prompt "A cinematic shot of a dog running through a park" \
  --openvid-index-dir /home/yudanni/hdd/indexes/openvid_languagebind \
  --vap-model-dir /home/yudanni/hdd/models/Video-As-Prompt-Wan2.1-14B \
  --output-root outputs/rgda_openvid_runs \
  --height 480 \
  --width 832 \
  --num-frames 25 \
  --query-text-weight 0.5 \
  --query-image-weight 0.5
```

If `--wan-model-dir` is omitted, the baseline stage defaults to `--vap-model-dir` so comparisons stay on the same Wan-family checkpoint unless you explicitly provide a different baseline model.

On the L40 Slurm wrapper, the default LanguageBind settings now point at the already-downloaded local checkpoints under `/home/yudanni/hdd/models/LanguageBind_Video_FT` and `/home/yudanni/hdd/models/LanguageBind_Image` instead of relying on Hub-name resolution at runtime.

Each run writes:

- `inputs/`: copied input image and prompt text;
- `retrieval/languagebind_retrieval.json`: top-K OpenVid retrieval records;
- `baseline_wan/wan_baseline.mp4`: stock Wan output;
- `baseline_wan/wan_baseline_first_frame.png`: first frame used for VAP;
- `video_as_prompt/vap_result.mp4`: final Video-As-Prompt output;
- `run_manifest.json`: all paths, configs, and selected retrieval metadata.

## Slurm Example

```bash
INPUT_IMAGE=/home/yudanni/ssd/examples/start.png \
PROMPT="A cinematic shot of a dog running through a park" \
VAP_MODEL_DIR=/home/yudanni/hdd/models/Video-As-Prompt-Wan2.1-14B \
OPENVID_INDEX_DIR=/home/yudanni/hdd/indexes/openvid_languagebind \
sbatch scripts/submit_rgda_openvid_pipeline_l40.slurm
```

To let the job build a small index before running:

```bash
AUTO_BUILD_INDEX=1 \
OPENVID_ROOT=/home/yudanni/hdd/datasets/OpenVid-1M-subset/extracted \
INPUT_IMAGE=/home/yudanni/ssd/examples/start.png \
PROMPT="A cinematic shot of a dog running through a park" \
sbatch scripts/submit_rgda_openvid_pipeline_l40.slurm
```

## Frame Count for Video-As-Prompt

The shared runner `scripts/run_vap_wan_demo.py` defaults to `--num-frames 25`, and the RGDA wrapper passes that value through unchanged unless you override `--num-frames`. The faster smoke run we used on the server was an explicit `17`-frame override, not the default behavior.
