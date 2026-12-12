# Sign Language Recognition with Landmark Shape Completion

This project asks how SiLT, a transformer that recognises signs from MediaPipe hand and pose landmarks, copes when some landmarks are missing. It compares two remedies on WLASL100 (100 sign classes):

1. **Mask training**: train SiLT while 20% of the 75 landmarks are zeroed in every frame.
2. **Shape completion**: a small separate model fills in the missing landmark coordinates before SiLT classifies the clip.

All four test conditions (clean, 10%, 20% and 30% masked) use the same 258 test clips. SiLT and its code come from the paper credited at the bottom of this file.

## Results (top-1 test accuracy)

| Test set | Baseline SiLT | Baseline + completion | Mask-trained SiLT | Mask-trained + completion |
| --- | ---: | ---: | ---: | ---: |
| Clean | 60.08% | 60.08% | 49.22% | 49.22% |
| 10% masked | 38.37% | 56.98% | 52.33% | 48.06% |
| 20% masked | 27.13% | 55.04% | 50.78% | 46.90% |
| 30% masked | 11.63% | 50.39% | 48.06% | 43.41% |

- Completion is skipped on clean clips, so those columns match their direct results.
- Baseline SiLT with completion scores highest in all three masked conditions. The plain baseline is best on clean clips.
- With 258 clips, one clip is about 0.39 percentage points, so small gaps should be read with care.

[Accuracy chart](out-img/WLASL100_landmark_completion/accuracy_comparison.png) | [Classification metrics](out-img/WLASL100_landmark_completion/classification_metrics.csv) | [Reconstruction metrics](out-img/WLASL100_landmark_completion/reconstruction_metrics.csv) | [Baseline vs mask-trained metrics](out-img/WLASL100_SiLT_masked20_evaluation/metrics.csv)

## Folder layout

```
.
├── 01_masking_training.ipynb          train SiLT with 20% landmark masking (optional)
├── 02_evaluate_saved_models.ipynb     baseline vs mask-trained on the four test sets
├── 03_evaluate_shape_completion.ipynb shape completion results (the table above)
├── src/                               code: models, masking, completion, evaluation
├── inputs/WLASL100/MediaPipe_data/x-y/
│   ├── WLASL100_train.csv, _val.csv, _test.csv
│   └── masked_test/                   10%, 20% and 30% masked copies of the test set
├── out-checkpoints/
│   ├── WLASL100_SiLT_baseline/        baseline SiLT (checkpoint_v_15.pth, epoch 153)
│   ├── WLASL100_SiLT_masked20/        mask-trained SiLT (epoch 214 of 350)
│   └── WLASL100_landmark_completion/  completion model
├── out-img/                           metrics, confusion matrices, charts, training_curves/
├── training-logs/                     logs of the baseline and mask-trained runs
├── requirements/                      torch.txt (PyTorch) and models.txt (other packages)
├── original_paper/                    logs, plots and weights from the original paper
└── archive/                           executed training notebook, partial run log, baseline-only evaluation
```

**About the checkpoint names.** In `checkpoint_v_15.pth` the `15` is not an epoch. `train.py` resets its best-validation tracker every 10 epochs and numbers each window, so `v_15` is the best-validation model from the window of epochs ~150-160. The best point in that window is epoch 153 (67.46% validation accuracy). The mask-trained checkpoint was saved with `--best_validation_only`, which keeps one best model across all epochs (epoch 214 of 350, 56.51% validation accuracy).

## Data

The inputs are MediaPipe landmark CSVs for WLASL100, kept in `inputs/WLASL100/MediaPipe_data/x-y/`. **The four test files are in the repository, so all reported results can be reproduced without downloading anything.** The training and validation files are too large for git and are needed only for retraining.

| File | Size | In git | Used for | SHA-256 |
| --- | ---: | --- | --- | --- |
| `WLASL100_test.csv` | 24 MB | yes | evaluation | `4cbd95b180b39988bcaf183fa7c47cc23a0bb97c11883625f4747c8b3e050cd6` |
| `masked_test/WLASL100_test_masked_10.csv` | 23 MB | yes | evaluation | `dc7e478e52f9b268bd9d48d179e7f46362034c9beb4174186eb3cd0df8d8ae9d` |
| `masked_test/WLASL100_test_masked_20.csv` | 22 MB | yes | evaluation | `abf695c9d52d713278ca80f40d65bbe8008c67410e94700b01676f3de8dcb901` |
| `masked_test/WLASL100_test_masked_30.csv` | 20 MB | yes | evaluation | `b9812791aee236a584106bc2ef059fc635d4e21e6c0ee3afdeea0b935f525789` |
| `WLASL100_train.csv` | 142 MB | no | retraining | `af7a68f0053ca711775a04b4d77c7f407d0f5d588ae97c20a2d3368d4c822888` |
| `WLASL100_val.csv` | 34 MB | no | retraining | `9115a43f42d8ea97b73592bf8db3563ea68c7a56e9da6ac97fdcb01bee0b72bb` |

**Getting the training and validation files**

1. Download the pre-processed inputs (about 1 GB) shared by the authors of the original SiLT paper: <https://drive.upm.es/s/AsErgLlRn5WJ0zM>
2. Copy `WLASL100_train.csv` and `WLASL100_val.csv` into `inputs/WLASL100/MediaPipe_data/x-y/`.
3. Check that each file matches its SHA-256 above:

```powershell
Get-FileHash inputs/WLASL100/MediaPipe_data/x-y/WLASL100_train.csv, inputs/WLASL100/MediaPipe_data/x-y/WLASL100_val.csv
```

The WLASL dataset has its own licence terms, described on the [WLASL page](https://dxli94.github.io/WLASL/).

## Setup

Python 3.9 and PyTorch 1.13.1 were used. Run these from the project root in PowerShell.

```powershell
py -3.9 -m venv .venv
```

Install PyTorch with **one** of the following. The first needs an NVIDIA GPU with CUDA 11.7; the second runs on any machine and is enough for everything except retraining.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/torch.txt
```

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==1.13.1 torchvision==0.14.1
```

Then install the remaining packages and register the notebook kernel.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/models.txt jupyterlab ipykernel
.\.venv\Scripts\python.exe -m ipykernel install --user --name signlanguage-project --display-name "Python 3 (SignLanguage Project)"
.\.venv\Scripts\python.exe -m jupyterlab
```

## Reproduce the results

Everything below uses the checkpoints and CSVs in this folder; no retraining is needed. Evaluating the saved models gives the same accuracies on CPU or GPU.

**Baseline vs mask-trained SiLT.** Open `02_evaluate_saved_models.ipynb`, select the **Python 3 (SignLanguage Project)** kernel and run all cells. Or run it from the command line:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_metrics --checkpoint out-checkpoints/WLASL100_SiLT_masked20/WLASL100_SiLT_masked20_best.pth --baseline-checkpoint out-checkpoints/WLASL100_SiLT_baseline/checkpoint_v_15.pth --output-dir out-img/reproduced_evaluation
```

This writes `metrics.csv` (accuracy, macro precision, recall and F1) and a confusion matrix per model and condition. The values should match `out-img/WLASL100_SiLT_masked20_evaluation/metrics.csv`.

**Shape completion.** Open `03_evaluate_shape_completion.ipynb`, keep `train_new_completion = False` and run all cells. It reproduces the accuracy table above.

## Optional: retrain everything from scratch

You do not need this to reproduce the reported numbers. Follow the four steps in order to rebuild all three models. They need the training and validation CSVs (see [Data](#data)). Everything new is written to separate folders, so the shipped models and results are not replaced.

SiLT training uses 350 epochs for each model and takes several hours per model. Both SiLT runs keep the earliest epoch with the highest accuracy on the clean validation clips.

### Step 1. Train the baseline SiLT (no masking)

```powershell
.\.venv\Scripts\python.exe -m src.train --experiment_name WLASL100_SiLT_baseline --output_dir out-training --model2use ownModelwquery --num_classes 100 --hidden_dim 150 --n_heads 10 --epochs 350 --lr 0.001 --seed 379 --mediaPipe True --training_set_path inputs/WLASL100/MediaPipe_data/x-y/WLASL100_train.csv --validation_set_path inputs/WLASL100/MediaPipe_data/x-y/WLASL100_val.csv --best_validation_only
```

Result: `out-training/out-checkpoints/WLASL100_SiLT_baseline/checkpoint_best_validation.pth`. The shipped baseline reached its best validation accuracy, 67.46%, at epoch 153. With seed 379, the first three epochs of this command, run on either CPU or GPU, match `training-logs/WLASL100_SiLT_baseline_None.log` exactly.

### Step 2. Train SiLT with 20% landmark masking

The training loader adds Gaussian noise, then zeroes 15 of the 75 landmarks across every frame of each video, drawing new landmarks on each access.

```powershell
.\.venv\Scripts\python.exe -m src.train --experiment_name WLASL100_SiLT_masked20 --output_dir out-training --model2use ownModelwquery --num_classes 100 --hidden_dim 150 --n_heads 10 --epochs 350 --lr 0.001 --seed 379 --mediaPipe True --training_set_path inputs/WLASL100/MediaPipe_data/x-y/WLASL100_train.csv --validation_set_path inputs/WLASL100/MediaPipe_data/x-y/WLASL100_val.csv --best_validation_only --landmark_mask_percent 20
```

Result: `out-training/out-checkpoints/WLASL100_SiLT_masked20/checkpoint_best_validation.pth`. The shipped model reached 56.51% at epoch 214. `01_masking_training.ipynb` walks through this step; set `run_training = True`.

**CPU or GPU:** the shipped mask-trained model was trained on CPU, which took about 13.5 hours. GPU results for this step have not been compared with it, so use CPU for the closest match. To hide the GPU, run this in the same PowerShell terminal before the training command:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
```

### Step 3. Compare the two SiLT models on the test sets

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_metrics --baseline-checkpoint out-training/out-checkpoints/WLASL100_SiLT_baseline/checkpoint_best_validation.pth --checkpoint out-training/out-checkpoints/WLASL100_SiLT_masked20/checkpoint_best_validation.pth --output-dir out-training/evaluation
```

Result: `out-training/evaluation/metrics.csv` and confusion matrices.

### Step 4. Train the completion model and test all four combinations

This trains the completion model for 15 epochs, then tests both SiLT models from steps 1 and 2, with and without completion. The `--output-dir` must not already exist.

```powershell
.\.venv\Scripts\python.exe -m src.landmark_completion --baseline-checkpoint out-training/out-checkpoints/WLASL100_SiLT_baseline/checkpoint_best_validation.pth --masked-checkpoint out-training/out-checkpoints/WLASL100_SiLT_masked20/checkpoint_best_validation.pth --output-dir out-training/completion --checkpoint-dir out-training/completion_model
```

Result: `out-training/completion/classification_metrics.csv` and `reconstruction_metrics.csv`, the new version of the results table above.

To train only the completion model and test it with the shipped SiLT models, leave out the two `--...-checkpoint` options. Run that way on CPU, this step reproduces the shipped accuracies exactly. Always pass `--checkpoint-dir`, or the shipped completion model is overwritten.

Retrained numbers may differ from the shipped ones, because results vary with hardware and library versions.

**Regenerate the masked test sets** (already included): `python -m src.create_masked_test`.

---

# Original paper (reference only)

The rest of this file is the README of the original SiLT code base. Its commands use the paper authors' folder layout and checkpoints, which are not included here. To reproduce this project, use the sections above.

## InterpretableTransformer_SignLanguage
Repository with the code of the paper: [Interpreting Sign Language Recognition using Transformers and MediaPipe Landmarks](https://dl.acm.org/doi/10.1145/3577190.3614143)


---

# First steps

## Installation

To install the python packages, create a new virtual environment and run:

    pip install -r requirements/models.txt


** If problems installing certain libraries, try to update your pip version: pip3 install --upgrade pip
and run again the previous command

Some MediaPipe versions may conflict with the transformer requirements. For the optional pre-processing
steps below, use a separate virtual environment and install `mediapipe` and `opencv-python` there.
The pre-extracted landmark CSVs in `inputs/` make this unnecessary for reproducing this project.



## Download datasets
For reproducing the experiments, first you need to download the dataset used for the experiments: 

- [x] [WLASL100](https://dxli94.github.io/WLASL/)
- [x] [IPNHand](https://gibranbenitez.github.io/IPN_Hand/)


Once downloaded, put them in your working directory, in what follows, we will refer to these directories as: 

* \<WLASL100_dir> : Root Directory where we downloaded the WLASL dataset
* \<IPNHand_dir> : Root Directory where we downloaded the IPNHand dataset


# Pre-processing Inputs

## Download pre-processed samples of WLASL and IPNHand
To download the original files employed to train the models with the landmarks extracted from the files, click on the following link (~1GB): 
- [Inputs](https://drive.upm.es/s/AsErgLlRn5WJ0zM)

If you prefer to extract your own features, follow the steps below (notice that in some cases you will need to substitute some of the paths and being working int he correct virtual environment).

## Feature Extraction - Pre-processing

### Generation of files for WLASL
Convert the JSON into 3 CSVs: WLASL100_v0.3.csv, WLASL300_v0.3.csv, WLASL1000_v0.3.csv,
according to the WLASL100, WLASL300 and WLASL1000 datasets

    python3 src/preProcessing/extraProcessingWLASL.py
    --originalJSONfile WLASL100_dir/start_kit/WLASL_v0.3.json
    --out_dir WLASL100_dir


### Frame Extraction

    python3 src/preProcessing/FrameExtractor.py 
    --videos_path WLASL100_dir/WLASL2000
    --out_dir WLASL100_dir/raw_frames_WLASL2000

    

    python3 src/preProcessing/FrameExtractor.py 
    --videos_path IPNHand_dir/IPNHand_videos
    --out_dir IPNHand_dir/raw_frames_IPNHand



### Landmark Extraction
To extract the landmarks, we employed [MediaPipe library](https://google.github.io/mediapipe/)

    python3 src/preProcessing/HandsPoseLandmarksExtractor.py
    --frames_path WLASL100_dir/raw_frames_WLASL2000
    --labels_path WLASL100_dir/WLASL100_v0.3.csv
    --out_dir WLASL100_dir/landmarks

    




### Generation of intermedian files for IPNHand
Compact the landmarks into one single file for all the videos

    python3 src/preProcessing/extraProcessingIPNHand.py 
    --videos_csv_path IPNHand_dir/data/IPN_Hand/videos_list.txt
    --path_DS_distribution IPNHand_dir/Annot_List.txt
    --path_landmarks IPNHand_dir/pose_features
    --out_dir IPNHand_dir/coordinates_frames_labelled.csv


        
    

### Adaptation to SPOTER loader:

    python3 src/preProcessing/DSadaptation2spoterFormat.py 
    --path_DS_distribution WLASL100_dir/WLASL100_v0.3.csv"
    --path_landmarks WLASL100_dir/pose_features
    --nameOfDS WLASL100
    --out_dir WLASL100_dir/data/inputs/WLASL100/MediaPipe_data

    python3 src/preProcessing/DSadaptation2spoterFormat.py 
    --path_DS_distribution IPNHand_dir/Annot_List.txt
    --path_DS_metadata IPNHand_dir/metadata.csv
    --path_landmarks IPNHand_dir/coordinates_frames_labelled.csv
    --nameOfDS IPNHand
    --out_dir IPNHand_dir/data/inputs/IPNHand/MediaPipe_data/x-y




# Arquitectures/Models
![ar](original_paper/resources/imgs/arquitectures.png)

## Checkpoints of pre-trained models:
To download the pre-trained models, click on the following link (~9GB): 
- [Checkpoints of pre-trained models](https://drive.upm.es/s/Ng7NBRnvWgBAzvU)

If you prefer to train and evaluate your own models, follow the steps below (notice that in some cases you will need to substitute some of the paths and being working int he correct virtual environment).


## Training Models with WLASL
### 0. Original Baseline SPOTER with VisionAPI data:

    python3 train.py --experiment_name test_WLASL100_Spoter_noNorm_noAugm_SPOTERlandmarks
    --epochs 350 --lr 0.001 
    --training_set_path ../InterpretableTransformer_SignLanguage/data/inputs/VisionAPI_WLASL100/WLASL100_train_25fps.csv
    --validation_set_path ../InterpretableTransformer_SignLanguage/data/inputs/VisionAPI_WLASL100/WLASL100_val_25fps.csv
    --testing_set_path ../InterpretableTransformer_SignLanguage/data/inputs/VisionAPI_WLASL100/WLASL100_test_25fps.csv
    --hidden_dim 85 --n_heads 9 --model2use originalSpoterPE --mediaPipe False


### 1. Original Baseline SPOTER with MediaPipe data (Hands + Pose):

    python3 train.py --experiment_name test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3 
    --epochs 350 --lr 0.001 
    --training_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_train.csv
    --validation_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_val.csv 
    --testing_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_test.csv 
    --hidden_dim 150 --n_heads 10 --model2use originalSpoterPE --mediaPipe True



### 2. Original Baseline SPOTER with MediaPipe data (Hands + Pose) - WITHOUT Positional Encoding:

    python3 train.py --experiment_name test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3 
    --epochs 350 --lr 0.001 
    --training_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_train.csv
    --validation_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_val.csv 
    --testing_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_test.csv 
    --hidden_dim 150 --n_heads 10 --model2use originalSpoterNOPE --mediaPipe True


### 3. Explainable Transformer -Class Query- with MediaPipe data (Hands + Pose) (No Positional Encoding):

Training transformer with Class Query at the input of the decoder. Similar to SPOTER architecture.

    python3 train.py --experiment_name test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3NoPosEmbwQuery_None
    --epochs 350 --lr 0.001 
    --training_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_train.csv
    --validation_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_val.csv 
    --testing_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_test.csv 
    --hidden_dim 150 --n_heads 10 --model2use ownModelwquery --mediaPipe True



## Training Models with IPNHand:
Training the top architecture (or more explainable)


### 0. Original Baseline SPOTER with MediaPipe data (Hand):

     python3 train.py --experiment_name test_IPNHand_Spoter_noNorm_noAugm_mediaPipe_HandswithPE13classes
    --epochs 350 --lr 0.001 
     --training_set_path ../InterpretableTransformer_SignLanguage/data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_train.csv
    --validation_set_path ../InterpretableTransformer_SignLanguage/data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_test.csv 
    --testing_set_path ../InterpretableTransformer_SignLanguage/data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_test.csv 
    --hidden_dim 42 --n_heads 7 --num_classes 12 --model2use originalSpoterPE --mediaPipe True

### 2. Original Baseline SPOTER with MediaPipe data (Hand) - WITHOUT Positional Encoding:

    python3 train.py --experiment_name 1IPNHand_SPOTERnoPE_mediaPipeH 
    --epochs 350 --lr 0.001 
    --training_set_path ../data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_train.csv 
    --validation_set_path ../data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_test.csv 
    --testing_set_path ../data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_test.csv 
    --hidden_dim 42 --n_heads 7 --num_classes 13 --model2use originalSpoterNOPE --mediaPipe True

### 3. Explainable Transformer - Query Class - with MediaPipe data (Hands + Pose) (No Positional Encoding):

Training transformer with Class Query at the input of the decoder. Similar to SPOTER architecture.

    python3 train.py --experiment_name test_IPNHand_Spoter_noNorm_noAugm_mediaPipe_HandsNoPosEmbwQuery13Classes
    --epochs 350 --lr 0.001 
    --training_set_path ../InterpretableTransformer_SignLanguage/data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_train.csv
    --validation_set_path ../InterpretableTransformer_SignLanguage/data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_test.csv 
    --testing_set_path ../InterpretableTransformer_SignLanguage/data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_test.csv 
    --hidden_dim 42 --n_heads 7 --num_classes 12 --model2use ownModelwquery --mediaPipe True



# Results

## Metrics

![Results](original_paper/resources/imgs/results.png)

## Explainability
![WLASL100_weigths](original_paper/resources/imgs/WLASL100_weights.png)

![IPNHand_weigths](original_paper/resources/imgs/IPNHand_weights.png)

### 1. WLASL - Explainable Transformer

 - Model with acc: 46.90%

        python3 test.py --experiment_name test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3_None
        --testing_set_path ../data/inputs/VisionAPI_WLASL100/WLASL100_test_25fps.csv 
        --hidden_dim 108 --n_heads 9 --model2use originalSpoterPE --mediaPipe False --namePE None 
        --load_checkpoint ../src/out-checkpoints/0WLASL100_SPOTER_VisionAPI/test_WLASL100_Spoter_noNorm_noAugm_SPOTERlandmarks/checkpoint_t_15.pth
        
       


 - Model with acc: 60.08%

        python3 test.py --experiment_name test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3_None
        --testing_set_path ../data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_test.csv 
        --hidden_dim 150 --n_heads 10 --model2use originalSpoterPE --mediaPipe True --namePE pos 
        --load_checkpoint ../src/out-checkpoints/1WLASL100_SPOTER_mediaPipeHP/test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3/checkpoint_v_18.pth
        
       
    
 - Model with acc: 60.08%

        python3 test.py --experiment_name test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3NoPosEmb_None
        --testing_set_path ../data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_test.csv 
        --hidden_dim 150 --n_heads 10 --model2use originalSpoterNOPE --mediaPipe True
        --load_checkpoint ../src/out-checkpoints/2WLASL100_SPOTERnoPE_mediaPipeHP/test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3NoPosEmb/checkpoint_t_23.pth
        
 - Model with acc: 62.79%

     
    python3 test.py --experiment_name test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3NoPosEmbwQuery_None
    --testing_set_path ../InterpretableTransformer_SignLanguage/data/inputs/WLASL100/MediaPipe_data/x-y/WLASL100_test.csv 
    --hidden_dim 150 --n_heads 10 --model2use ownModelwquery --mediaPipe True --namePE wEnc 
    --load_checkpoint ../InterpretableTransformer_SignLanguage/src/out-checkpoints/3WLASL100_SiLT_QueryClass_MediaPipe/test_WLASL100_Spoter_noNorm_noAugm_mediaPipe_HandsAndPoseV3NoPosEmbwQuery/checkpoint_t_19.pth
    

 

### 2. IPNHand -  Explainable Transformer

- Model with acc: 86.10% 

      python3 test.py --experiment_name test_IPNHand_Spoter_noNorm_noAugm_mediaPipe_HandsNoPosEmbwQuery13Classes
      --num_classes 13
      --testing_set_path ../data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_test.csv 
      --hidden_dim 42 --n_heads 7 --model2use ownModelwquery --mediaPipe True --namePE wEnc 
      --load_checkpoint out-checkpoints/2IPNHand_SiLT_QueryClass_MediaPipe/test_IPNHand_Spoter_noNorm_noAugm_mediaPipe_HandsNoPosEmbwQuery13Classes/checkpoint_v_13.pth


 - Model with acc: 86.65%


 - Model with acc: 86.56%
      
         python3 test.py --experiment_name test_IPNHand_Spoter_noNorm_noAugm_mediaPipe_HandswithPE13classes
          --num_classes 13
          --testing_set_path ../data/inputs/IPNHand/MediaPipe_data/x-y/IPNHand_test.csv 
          --hidden_dim 42 --n_heads 7 --model2use originalSpoterPE --mediaPipe True --namePE pos 
          --load_checkpoint out-checkpoints/0IPNHand_SPOTER_mediaPipeH/test_IPNHand_Spoter_noNorm_noAugm_mediaPipe_HandswithPE13classes/checkpoint_v_7.pth


## FAQs


### License:
This code is leveraged under MIT License, but the datasets employed may have a different license.
The user of the pre-trained models is responsible for checking these licenses and using them under their own responsibility and risk.


### Citation
If you use the code of this work or the generated models, please cite the following paper:


@inproceedings{10.1145/3577190.3614143,
author = {Luna-Jim\'{e}nez, Cristina and Gil-Mart\'{\i}n, Manuel and Kleinlein, Ricardo and San-Segundo, Rub\'{e}n and Fern\'{a}ndez-Mart\'{\i}nez, Fernando},
title = {Interpreting Sign Language Recognition using Transformers and MediaPipe Landmarks},
year = {2023},
isbn = {9798400700552},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3577190.3614143},
doi = {10.1145/3577190.3614143},
abstract = {Sign Language Recognition (SLR) is a challenging task that aims to bridge the communication gap between the deaf and hearing communities. In recent years, deep learning-based approaches have shown promising results in SLR. However, the lack of interpretability remains a significant challenge. In this paper, we seek to understand which hand and pose MediaPipe Landmarks are deemed the most important for prediction as estimated by a Transformer model. We propose to embed a learnable array of parameters into the model that performs an element-wise multiplication of the inputs. This learned array highlights the most informative input features that contributed to solve the recognition task. Resulting in a human-interpretable vector that lets us interpret the model predictions. We evaluate our approach on public datasets called WLASL100 (SRL) and IPNHand (gesture recognition). We believe that the insights gained in this way could be exploited for the development of more efficient SLR pipelines.},
booktitle = {Proceedings of the 25th International Conference on Multimodal Interaction},
pages = {373–377},
numpages = {5},
keywords = {Human-Computer Interaction, Interpretability, MediaPipe Landmarks, Sign Language Recognition, Transformers},
location = {Paris, France},
series = {ICMI '23}
}



### Contact:
If you have any question, or you find a bug in the code, please contact us at: 

- [cristina.lunaj@upm.es](cristina.lunaj@upm.es)

- [manuel.gilmartin@upm.es](manuel.gilmartin@upm.es)


### Acknowledgment 
We would like to thanks to the authors of [SPOTER](https://github.com/matyasbohacek/spoter)
for releasing their code used as baseline to propose our new architectures with interpretable layers. 
