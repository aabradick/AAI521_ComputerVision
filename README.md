# Evaluating Temporal and Social Context in Automated Detection of *Drosophila* Courtship Behavior

This project was completed for **AAI-521: Computer Vision** in the M.S. in Applied Artificial Intelligence program at the University of San Diego (USD).

**Project status:** Completed (December 2026)  
**Author:** April Bradick

## Project Introduction and Objective

Manually identifying animal behavior in video recordings can be time-consuming, particularly in neuroscience research where behavioral events may need to be correlated with neural activity. This project explores whether computer vision-derived tracking information and machine learning can be used to automatically identify male wing-extension behavior in *Drosophila melanogaster* (fruit flies).

The main question is whether movement history and social interaction features improve detection beyond what can be determined from the fly's posture alone. The project compares Random Forest classifiers and temporal convolutional neural networks (TCNNs), looking at both individual frames and complete behavioral events (bouts).

## Methods Used

- Computer vision-derived tracking and video visualization
- Exploratory data analysis and feature engineering
- Binary classification with Random Forests and 1D convolutional neural networks
- Time-series analysis and behavioral event detection
- Recording-level validation and five-fold cross-validation
- Data visualization and model performance comparison

## Technologies

| Technology | Purpose |
| --- | --- |
| Python / Jupyter Notebook | Analysis and model development |
| Google Colab / Google Drive | Computing environment and persistent storage |
| NumPy, pandas, SciPy | Data processing, feature extraction, and MATLAB file access |
| scikit-learn, joblib | Random Forest models, evaluation, and model storage |
| PyTorch | Neural network development and training |
| Matplotlib | Performance visualization |
| OpenCV | Annotated video generation |
| fsspec | Remote access to video files in the dataset archive |
| GitHub | Code sharing and version control |

## Dataset

The project uses the publicly available [Caltech Fly-vs-Fly Dataset](https://doi.org/10.22002/D1.1893), specifically the [Courtship subset](https://data.caltech.edu/records/zrznw-w7386/files/Courtship.zip). The dataset contains video recordings of pairs of fruit flies, precomputed tracking measurements, and expert annotations of behavioral events.

The analysis uses 26 recordings at 30 frames per second. Features are extracted from the existing tracking measurements rather than learned directly from raw video pixels. Raw videos are used for the annotated prediction demonstrations.

| Experimental condition | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Wild-type | 10 | 3 | 3 | 16 |
| Hyper-courting | 6 | 2 | 2 | 10 |
| **Total** | **16** | **5** | **5** | **26** |

After excluding unwanted behaviors and frames with missing essential tracking measurements, 566,560 eligible frames remained. Only 28,822 frames (5.09%) represented wing-extension behavior. To address this imbalance, training examples were sampled using a maximum ratio of three negative examples for each positive example. Validation and test data were not downsampled. Entire recordings were assigned to individual partitions to reduce data leakage.

### Feature Dictionary

The following 15 features were engineered from the tracking files.

| Feature | Category | Description |
| --- | --- | --- |
| `wing_left_abs` | Posture | Absolute left wing angle |
| `wing_right_abs` | Posture | Absolute right wing angle |
| `wing_max_abs` | Posture | Larger absolute wing angle |
| `wing_asymmetry` | Posture | Absolute difference between absolute wing angles |
| `wing_length_left_norm` | Posture | Left wing length relative to median body length |
| `wing_length_right_norm` | Posture | Right wing length relative to median body length |
| `axis_ratio` | Posture | Major-to-minor body axis ratio |
| `body_area_norm` | Posture | Body area divided by squared median body length |
| `foreground_body_ratio` | Posture | Foreground area relative to body area |
| `speed_bodylength_s` | Movement | Speed in body lengths per second |
| `turn_abs_rad_s` | Movement | Absolute turning rate in radians per second |
| `speed_past5_mean` | Movement | Rolling mean speed over up to five frames |
| `distance_other_bodylengths` | Social | Distance between flies in body lengths |
| `other_in_front_cos` | Social | Cosine of the partner's bearing relative to the focal fly's orientation |
| `other_ori_cos` | Social | Cosine of the difference in the flies' orientations |

The target variable is binary: `1` indicates an expert-annotated wing-extension frame and `0` indicates no wing extension among eligible frames.

## Project Description

### Modeling Approach

Six models were evaluated to determine how posture, movement, social interactions, and temporal history contribute to behavioral detection.

| Model | Feature set | Input frames |
| --- | --- | ---: |
| `RF_pose` | Posture | 1 |
| `RF_pose_motion` | Posture + movement | 1 |
| `RF_pose_motion_social` | Posture + movement + social | 1 |
| `CNN_pose_current` | Posture | 1 |
| `TCNN_pose_history` | Posture | 31 |
| `TCNN_full_history` | Posture + movement + social | 31 |

The movement features include some information from previous frames, even in the Random Forest models. The TCNNs explicitly learn from sequences containing the current frame and one second of preceding history.

Missing feature values are handled using training-derived median imputation. Neural network inputs are also standardized using training data. Classification thresholds are selected using validation F1-score, and all six models are compared using the same 116,599 held-out test frames.

### Results

#### Frame-Level and Event-Level Detection

| Model | Frame F1 | Average precision | Raw event F1 | Filtered event F1 |
| --- | ---: | ---: | ---: | ---: |
| `RF_pose` | 0.9084 | 0.9625 | 0.555 | 0.836 |
| `RF_pose_motion` | 0.9109 | **0.9635** | 0.580 | **0.847** |
| `RF_pose_motion_social` | **0.9115** | 0.9628 | 0.583 | 0.843 |
| `CNN_pose_current` | 0.8986 | 0.9442 | 0.514 | 0.814 |
| `TCNN_pose_history` | 0.9052 | 0.9551 | **0.668** | 0.820 |
| `TCNN_full_history` | 0.9000 | 0.9513 | 0.667 | 0.844 |

Posture alone was surprisingly effective at detecting wing extension. Random Forests achieved the highest frame-level F1-scores, although adding temporal history improved the posture-based CNN.

The benefit of temporal information was more apparent at the event level. Adding posture history increased unfiltered event F1 from 0.514 to 0.668. Predicted bouts were matched one-to-one against expert-annotated bouts using temporal intersection over union (IoU) of at least 0.30. A fixed postprocessing filter that bridges eligible gaps of up to two frames and removes predicted bouts shorter than three frames improved event-level performance for all six models.

#### Recording-Level Cross-Validation

Five-fold stratified cross-validation was performed on the Random Forest models, with separate validation recordings used for threshold selection within each fold.

| Feature set | Mean recording F1 | Standard deviation |
| --- | ---: | ---: |
| Posture | 0.8654 | 0.0677 |
| Posture + movement | 0.8747 | 0.0626 |
| Posture + movement + social | **0.8826** | **0.0587** |

The full-context Random Forest improved F1 in 20 of 26 recordings compared with the posture-only model. These results suggest that movement and social information can improve the consistency of detection across recordings.

### Annotated Video Demonstrations

Two 12-second clips were generated using `TCNN_pose_history` and held-out recordings:

- Wild-type: `wild_movie13_TCNN_pose_history_clip1.mp4`
- Hyper-courting: `hyper_movie5_TCNN_pose_history_clip1.mp4`

The videos display tracked fly positions, available wing coordinates, expert annotations, model predictions, and prediction probabilities. Both clips were selected to illustrate wing-extension activity and are qualitative demonstrations rather than randomly sampled evaluations.

### Challenges and Limitations

- The dataset contains many frames but only 26 independent recording units, with five recordings in the initial test split.
- Class imbalance makes accuracy alone an inadequate performance measure.
- The analysis relies on the quality of precomputed tracking and behavioral annotations.
- The temporal CNN adds movement and social features together, so their individual contributions cannot be isolated in that model.
- Cross-validation was performed only for Random Forests, and the models have not been validated on an independent external dataset.

Overall, posture is useful for identifying what the fly is doing, temporal history helps with unfiltered detection of complete behavioral events, and movement and social information appear to improve consistency across recordings. Future work could extend this approach to other courtship behaviors and eventually integrate behavioral detection with neural activity measurements.

## Installation and Setup

### 1. Open the notebook

Download the Jupyter notebook from this repository and open it in [Google Colab](https://colab.research.google.com/). A Google account with access to Google Drive is needed for the existing notebook configuration. The saved experiments used a CPU for the neural network run; a GPU can also be used if available.

### 2. Install dependencies (if needed)

Most required libraries are already available in Google Colab. If a dependency is missing, run the following in a separate Colab code cell:

```python
%pip install numpy pandas scipy scikit-learn joblib matplotlib torch opencv-python fsspec requests aiohttp
```

### 3. Prepare the dataset

Download the [Courtship dataset archive](https://data.caltech.edu/records/zrznw-w7386/files/Courtship.zip) and extract the tracking and behavioral annotation MATLAB files. The notebook expects paired filenames in the form `<condition>_<movie>_track.mat` and `<condition>_<movie>_actions.mat`. Rename the extracted files as needed, preserving the condition and movie identifiers.

Create the following directory in Google Drive and place all 26 recording pairs directly in its `data` folder (52 MATLAB files). The example below shows two of the pairs; include the remaining recordings as well.

```text
MyDrive/
└── AAI521_CV/
    └── Final_Project/
        └── data/
            ├── hyper_movie5_track.mat
            ├── hyper_movie5_actions.mat
            ├── wild_movie13_track.mat
            ├── wild_movie13_actions.mat
            └── ...
```

The notebook mounts Google Drive and uses this project path:

```python
BASE = Path('/content/drive/MyDrive/AAI521_CV/Final_Project')
DATA = BASE / 'data'
```

If the project is stored elsewhere, update `BASE` in the notebook for that location. Original MP4 files are not required for model training. The video section can download the selected clips' source recordings from the remote archive; alternatively, place the corresponding full recordings in `data/` as `hyper_movie5.mp4` and `wild_movie13.mp4`.

### 4. Run the notebook

Run the notebook from top to bottom in the following order:

1. Import libraries, mount Google Drive, and partition recordings.
2. Extract features, create frame labels, and prepare training data.
3. Train and evaluate the three Random Forest models.
4. Train the three CNN configurations and compare all six models.
5. Evaluate complete behavioral events, generate annotated videos, and run recording-level cross-validation.

The notebook uses random seed `42` and creates output directories automatically. Later sections depend on the files generated by earlier sections. Small differences in results may occur across computing environments and library versions.

If video downloads are unavailable, the numerical analyses can still be completed by setting `RUN_ANNOTATED_VIDEOS = False` in the follow-up configuration cell.

## Generated Outputs

The following directory structure is generated in Google Drive when the notebook runs. It describes the generated artifacts, not necessarily files tracked in GitHub.

```text
Final_Project/
├── data/                         # Downloaded tracking and annotation files
├── processed/                    # Per-recording feature arrays (.npz)
├── models/                       # Random Forest models (.joblib)
│   └── temporal_cnn_v1/          # PyTorch checkpoints and scaling parameters
└── results/
    ├── baseline_v1/              # Random Forest metrics and figures
    ├── temporal_cnn_v1/          # CNN metrics, predictions, and figures
    └── followup_v1/              # Event metrics and cross-validation results
        └── annotated_videos/     # MP4 demonstrations
```

Key output files include:

| File | Description |
| --- | --- |
| `baseline_v1/baseline_comparison.png` | Random Forest performance comparison |
| `temporal_cnn_v1/model_comparison.csv` | Frame-level results for all six models |
| `temporal_cnn_v1/test_model_comparison.png` | Held-out frame-level F1 comparison |
| `followup_v1/event_level_comparison.png` | Raw and filtered event-level F1 comparison |
| `followup_v1/event_metrics_summary.csv` | Event-level evaluation metrics |
| `followup_v1/cv_recording_f1.png` | Cross-validation performance by recording |
| `followup_v1/cv_summary.csv` | Cross-validation summary |

All paths in this table are relative to the `results/` folder.

## References

- Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324
- Eyjolfsdottir, E., et al. (2014). Detecting social actions of fruit flies. *Computer Vision – ECCV 2014*, 772–787. https://doi.org/10.1007/978-3-319-10605-2_50
- Eyjolfsdottir, E., et al. (2021). *Fly v. Fly dataset* (Version 1.0) [Data set]. CaltechDATA. https://doi.org/10.22002/D1.1893
- Kabra, M., et al. (2013). JAABA: Interactive machine learning for automatic annotation of animal behavior. *Nature Methods, 10*, 64–67. https://doi.org/10.1038/nmeth.2281
- Lea, C., et al. (2017). Temporal convolutional networks for action segmentation and detection. *2017 IEEE Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR.2017.113

## License

No project code license is specified in this README. Refer to any license provided in the repository before reusing or redistributing the code. The original dataset is subject to its own terms, available through [CaltechDATA](https://doi.org/10.22002/D1.1893).

## Acknowledgments

Thank you to the University of San Diego's Applied Artificial Intelligence program and the AAI-521 course instructor for providing the opportunity to explore computer vision applications in neuroscience. I also acknowledge the researchers who developed and made the Caltech Fly-vs-Fly dataset publicly available.
