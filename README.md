# REVEAL: Restoring and Revealing Batik Patterns Using a Hybrid Image Restoration Framework

**IS794-A Deep Learning (Lecture) & IS794-AL Deep Learning (Lab)**  
Information Systems Study Program · Faculty of Engineering and Informatics · Universitas Multimedia Nusantara (UMN)  
Odd Semester, Academic Year 2026/2027

## Overview

REVEAL is an image restoration research project designed to recover the visual quality of Indonesian batik images affected by nine types of degradation. Batik patterns contain fine lines, complex ornaments, repetitive structures, and diverse colors. Degradation can obscure these details and reduce the usefulness of digital images for documentation, education, research, and cultural preservation.

The project begins with a supervised Residual U-Net baseline trained on paired degraded and clean images. Its initial evaluation reveals that a single general-purpose model does not consistently improve every degradation. REVEAL therefore adopts a degradation-specific hybrid framework combining conventional image processing, deep learning, and their integration where appropriate. The final framework is evaluated using PSNR, SSIM, additional error metrics, and visual comparisons, then implemented in a Streamlit application.

### Project at a glance

| Indicator | Value |
|---|---:|
| Initially collected images | 527 |
| Curated clean images | 506 |
| Standard image resolution | 256 × 256 pixels |
| Supported degradation types | 9 |
| Paired restoration samples | 4,554 |
| Experimental stages | 34 |
| Residual U-Net trainable parameters | 126,771 |
| Test pairs before metric-specific exclusions | 684 |
| Final mean PSNR (report) | 28.72755 dB |
| Final mean SSIM (report) | 0.89162 |

### Key Features

| Feature | Description |
|---|---|
| Multi-degradation restoration | Gaussian blur, horizontal motion blur, Gaussian noise, salt-and-pepper noise, low brightness, low contrast, JPEG compression, downsampling, and occlusion |
| Dataset curation | Exact and perceptual duplicate detection, image readability checks, exploratory data analysis (EDA), RGB preprocessing, and reproducible manifests |
| Supervised baseline | Lightweight three-scale Residual U-Net with skip connections and residual RGB correction |
| Degradation-specific restoration | Conventional and pretrained neural methods selected on validation data |
| Content-aware evaluation | White padding excluded from the loss and evaluation. Metrics cover pixels, structure, detail, and degradation-specific errors |
| Streamlit application | Image upload, automatic or manual degradation selection, restoration, before-and-after comparison, and result download |
| Studio Motif | Pattern exploration using motif families, palettes, repetition, arrangement, and seed-controlled variation |

## Key Contributions

| Area | Contribution |
|---|---|
| Data collection | Team-curated batik images collected manually and through web scraping, with 4,554 reproducible degraded–clean pairs |
| Data splitting | All degraded variants of a source image stay in the same subset to reduce leakage |
| Baseline | A controlled comparison of Residual U-Net across nine degradation categories |
| Method selection | 34 experimental stages, including trials that retained the previous method after validation |
| Final framework | Five conventional approaches, three deep-learning approaches, and one integrated approach, as categorized in the report |
| Evaluation and deployment | Quantitative metrics, visual analysis, and a Streamlit application |

## Project Architecture / Research Workflow

REVEAL follows the six phases of the Cross-Industry Standard Process for Data Mining (CRISP-DM). The experimental implementation is organized into two notebooks.

```mermaid
flowchart TD
    A["1. Business Understanding<br/>Batik preservation and nine degradation types"] --> B["2. Data Understanding<br/>527 collected images<br/>Quality audit and EDA"]
    B --> C["3. Data Preparation<br/>506 RGB images and 4,554 pairs<br/>Source-level split"]
    C --> D["4. Modeling<br/>Train Residual U-Net baseline"]
    D --> E["5. Evaluation<br/>Baseline PSNR, SSIM and visual analysis"]
    E --> F["34 experimental stages<br/>Conventional, neural and hybrid candidates"]
    F --> G["Validation-based method selection"]
    G --> H["Test evaluation and comparison<br/>PSNR, SSIM and additional metrics"]
    H --> I["6. Deployment<br/>Streamlit restoration and Studio Motif"]
    G -. "Refine candidates" .-> F
    classDef warm fill:#FFF3E3,stroke:#99522F,color:#532A17
    class A,B,C,D,E,F,G,H,I warm
```

| CRISP-DM phase | Main activities | Output |
|---|---|---|
| Business Understanding | Identify restoration problems, visual preservation objectives and success measures | Research scope and nine supported degradations |
| Data Understanding | Collect images, audit duplicates and readability, analyze dimensions, colors, texture and pattern repetition | Curated source collection and EDA reports |
| Data Preparation | Convert to RGB, resize with aspect-ratio preservation, generate degraded–clean pairs and split by source | Standardized images, manifests and training/validation/test subsets |
| Modeling | Train Residual U-Net; investigate conventional restoration, pretrained models and combinations | Baseline checkpoint and degradation-specific candidates |
| Evaluation | Compare methods on validation, assess selected methods on test data, inspect visual results | Per-degradation metrics, experiment histories and galleries |
| Deployment | Integrate selected methods into the Streamlit interface | REVEAL application and Studio Motif |

### Notebook organization

| Notebook | Parts | Scope |
|---|---|---|
| [REVEAL_(Tahap_1_Kurasi_Dataset).ipynb](./REVEAL_%28Tahap_1_Kurasi_Dataset%29.ipynb) | A–F | Duplicate detection, renumbering, audit, EDA, clean preprocessing and export |
| [REVEAL_(Tahap_2_Restorasi_Batik).ipynb](./REVEAL_%28Tahap_2_Restorasi_Batik%29.ipynb) | G–L | Pair generation, splitting, training, baseline evaluation, specialized experiments and final results |

### Application workflow

```mermaid
flowchart LR
    A[Upload batik image] --> B{Degradation selection}
    B -->|Automatic| C[Detect degradation]
    B -->|Manual| D[Select degradation]
    C --> E[Route to appropriate restoration method]
    D --> E
    E --> F[Display before and after]
    F --> G[Download restored image]
    classDef warm fill:#FFF3E3,stroke:#99522F,color:#532A17
    class A,B,C,D,E,F,G warm
```

Studio Motif is a separate pattern-exploration feature; it is not part of the supervised restoration benchmark.

## Installation

### Requirements

- Python with Jupyter Notebook, VS Code Jupyter support, or Google Colab.
- PyTorch 2.4 or later, as specified in the Stage 2 dependency installer.
- CPU execution is supported. A CUDA-capable GPU is recommended for training and pretrained neural restoration experiments.
- Sufficient disk space for original images, generated degraded pairs, checkpoints, reports, and pretrained weights.
- Internet access for missing packages and pretrained model weights.

The notebooks detect missing dependencies and install them as needed. A consolidated environment for the research notebooks can also be prepared manually:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the notebook dependencies:

```bash
python -m pip install jupyter ipython numpy pandas Pillow matplotlib tqdm ImageHash "torch>=2.4" scikit-image scipy opencv-python-headless PyWavelets "scikit-learn>=1.5,<2"
```

For manual/automated web acquisition and application development, the report also identifies `requests`, `beautifulsoup4`, and `streamlit`. These can be installed separately when needed:

```bash
python -m pip install requests beautifulsoup4 streamlit
```

PyTorch installation may require a CUDA-specific build appropriate to the machine. The supplied notebooks are the verified research entry points; a standalone acquisition script, application entry point, and application requirements file were not included in the reviewed materials.

### Execution order

| Goal | Steps |
|---|---|
| Run Stage 1 from the source images | Download the [project dataset from Google Drive](https://drive.google.com/drive/folders/1uVtlBvLOo4W_HT45GNEHRsZPWoPARCye). Keep a backup because Stage 1 moves duplicate candidates and renumbers source files. Set the project path in the notebook, put the source PNGs in the configured dataset folder, and run Parts A–F. Section F.1 exports `REVEAL_Tahap2_Data.zip`. |
| Run Stage 2 with the prepared dataset | Download `REVEAL_Tahap2_Data.zip` from the repository's Releases tab, or use the package exported by F.1. Put the ZIP in the folder configured by `CUSTOM_DRIVE_PATH` in Colab. For local execution, use the Stage 2 project directory. An extracted folder named `REVEAL_Tahap2_Data` is also supported. Run Parts G–L. |
| Reuse saved Stage 2 results | Place a compatible `REVEAL_Tahap2_Hasil.zip` in the same project directory if you have one. The notebook checks dataset identity before restoring archived outputs. |

```mermaid
flowchart LR
    A["Source images<br/>Google Drive"] --> B["Stage 1<br/>Curate and export"]
    B --> C["Stage 2 data ZIP<br/>GitHub Releases or Stage 1 export"]
    C --> D["Stage 2<br/>Restore and evaluate"]
    D --> E["Tables, figures, and checkpoints"]
```

### Main technologies

| Area | Technologies |
|---|---|
| Acquisition (report) | Python, BeautifulSoup, Requests, urllib.parse, Pillow |
| Curation and EDA | NumPy, Pandas, Pillow, ImageHash, SHA-256, Matplotlib |
| Modeling and restoration | PyTorch, OpenCV, SciPy, PyWavelets, scikit-learn |
| Neural restoration | Residual U-Net, DnCNN, DRUNet, FBCNN, SwinIR, LaMa |
| Evaluation | scikit-image, NumPy, Pandas, Matplotlib |
| Deployment (report) | Streamlit |

## Dataset Preparation

### REVEAL Batik Image Restoration Dataset

The team collected 527 digital batik images from Pinterest, Unsplash, Pixabay, Vecteezy, and Wikimedia Commons, using Google Search to discover relevant images. Collection combined manual selection and Python-based web scraping. This is a team-curated collection of existing online images, not a benchmark dataset downloaded as a single ready-made repository.

**Dataset source and access:** [Original dataset collection (Google Drive index)](https://docs.google.com/document/d/1UUOmpX4sr7zm_IApxPV5X_dEkKuzmpnbZZIKn7SGw1g/edit?usp=sharing). The report states that this index lists four Drive collections containing the 527 images. Access permissions and public redistribution rights have not been independently verified.

| Dataset property | Description |
|---|---|
| Original collection | 527 images |
| Final curated collection | 506 images |
| Final file format | PNG |
| Color representation | RGB, 3 channels |
| Standardized canvas | 256 × 256 pixels |
| Training target | Standardized clean image |
| Model input | Synthetically degraded version of the corresponding clean image |
| Variants per source | 9 |
| Total restoration pairs | 4,554 |

### Stage 1: Curation and EDA

| Process | Description |
|---|---|
| Duplicate checks | SHA-256 identifies identical files. Perceptual hashing (pHash) flags visually similar candidates at a Hamming distance of 6 or less |
| File curation | Move duplicate candidates to `duplicates_removed/`, renumber retained files, and audit image integrity and readability |
| Exploratory data analysis | Measure dimensions, aspect ratios, resolution, file size, color modes, RGB means, brightness, contrast, entropy, and edge strength |
| Color and pattern analysis | Summarize color proportions across 11 HSV-based families and estimate horizontal and vertical pattern repetition |
| Motif annotation | Read the existing CSV in C.21 when available. A new sheet starts with unreviewed labels. The notebook checks filenames and SHA-256 values against the source images |
| Image standardization | Convert to RGB, resize with Lanczos while preserving aspect ratio, and center on a white 256 × 256 canvas. Record original dimensions and padding |
| Stage 2 export | Include clean images, `preprocessing_manifest.csv`, `clean_metadata.csv`, and `motif_annotations.csv` in the data ZIP |

### Stage 2: Synthetic degradation

The notebook generates one version of each degradation for each clean source. A deterministic seed is derived from base seed 42, the filename, and the degradation type. Every pair is documented in `degradation_manifest.csv` with its identity, seed, hashes and paths.

| Degradation | Simulation configuration |
|---|---|
| Gaussian blur | Random Gaussian radius 1–3 |
| Motion blur | Horizontal averaging kernel of 5, 7, or 9 pixels |
| Gaussian noise | Noise standard deviation 10–35 on the 8-bit pixel scale |
| Salt-and-pepper noise | Randomly targeted 1–5% of pixel positions |
| Low brightness | Brightness factor 0.4–0.8 |
| Low contrast | Contrast factor 0.4–0.8 |
| JPEG compression | JPEG quality 15–50, decoded and stored as PNG |
| Downsampling | Scale factor 2, 3, or 4, then resized to the original canvas |
| Occlusion | Black rectangular occlusion with size in the 30–80 pixel range |

The generated pairs simulate individual degradations, rather than simultaneous real-world combinations.

Part G.3 of the [Stage 2 notebook](./REVEAL_%28Tahap_2_Restorasi_Batik%29.ipynb) shows examples of the synthetic degradations.

### Dataset split

The split is performed at the source-image level using seed 42. All nine variants derived from a single clean image remain in the same subset.

| Subset | Target proportion | Unique clean sources | Pairs |
|---|---:|---:|---:|
| Training | 70% | 354 | 3,186 |
| Validation | 15% | 76 | 684 |
| Test | 15% | 76 | 684 |
| **Total** | **100%** | **506** | **4,554** |

Each degradation has 354 training, 76 validation, and 76 nominal test pairs. Metric-specific exclusions may reduce the effective count, particularly for occlusion.

### Dataset structure

The Stage 1 input directory contains the source PNG images. The exported package has the following internal structure:

```text
REVEAL_Tahap2_Data.zip
├── clean/
│   └── *.png
└── reports/
    ├── preprocessing_manifest.csv
    ├── clean_metadata.csv
    └── motif_annotations.csv
```

Stage 2 creates the following data structure within its dataset-version-specific runtime directory:

```text
clean/
degraded/
├── gaussian_blur/
├── motion_blur/
├── gaussian_noise/
├── salt_pepper/
├── brightness/
├── contrast/
├── jpeg_compression/
├── downsampling/
└── occlusion/
```

The file names of clean and degraded images correspond to each other. Reports are stored separately under `hasil/` with dataset-version-specific subdirectories.

## Training

### Residual U-Net architecture

The baseline is a three-scale encoder–decoder architecture that learns a residual RGB correction. It uses 3 × 3 convolutions, residual blocks with 1 × 1 channel projections where necessary, GroupNorm, LeakyReLU, max pooling, transposed convolutions, and encoder–decoder skip connections. The output correction is added to the input image.

```mermaid
flowchart LR
    A["RGB input"] --> B["Encoder: 8"] --> C["Encoder: 16"] --> D["Encoder: 32"] --> E["Bridge: 64"] --> F["Decoder: 32"] --> G["Decoder: 16"] --> H["Decoder: 8"] --> I["1×1 RGB correction"] --> J["Add input"] --> K["Restored RGB image"]
    D -. skip .-> F
    C -. skip .-> G
    B -. skip .-> H
    A -. residual .-> J
```

### Training configuration

| Parameter | Configuration |
|---|---|
| Learning strategy | Supervised image-to-image learning |
| Input/target canvas | 256 × 256 × 3 |
| Pixel normalization | [0, 1] |
| Model width | 8 base channels |
| Trainable parameters | 126,771 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| LR scheduler | ReduceLROnPlateau, factor 0.5, patience 2 |
| Loss | 0.7 × MAE + 0.3 × MSE, masked to content pixels |
| Default batch size | GPU: 8; CPU: 16 |
| Default training crop | GPU: 128 × 128; CPU: 96 × 96 |
| Default additional epochs | GPU: 15; CPU: 2 |
| Augmentation | Paired random crop and flips; training only |
| Checkpoint selection | Lowest validation MAE |
| Random split seed | 42 |

In Stage 2, Part I runs baseline training. The `MODE_MODEL` setting supports `auto`, `train`, `resume`, and `reuse`. The default `auto` mode reuses completed compatible checkpoints when available; otherwise it trains a model. `MORE_EPOCHS` can be set to a positive integer to change the number of additional training epochs. Do not reuse a checkpoint for a different dataset or experimental configuration.

The report records a 15-epoch run with its best validation MAE of **0.06147** at epoch 15 and training MAE of **0.06318**. The saved output in the supplied Stage 2 notebook is a separate execution: its best checkpoint occurs at epoch 14 (validation MAE **0.06161**). Part I of the Stage 2 notebook shows the curve from the saved notebook execution.

### Final restoration methods

The framework selects methods by degradation rather than assuming that one architecture is optimal for all cases.

| Degradation | Selected final approach | Category (report) |
|---|---|---|
| Gaussian blur | Spatial deconvolution with edge constraints | Conventional |
| Motion blur | Spatial deconvolution with edge constraints | Conventional |
| Occlusion | LaMa inpainting with pattern donors | Integrated |
| Gaussian noise | DRUNet with noise estimation | Deep learning |
| Salt-and-pepper noise | Adaptive median filtering and directional interpolation | Conventional |
| Low brightness | Combined inverse brightness and percentile correction | Conventional |
| Low contrast | Combined inverse contrast and percentile correction | Conventional |
| JPEG compression | Color FBCNN | Deep learning |
| Downsampling | Scale-specific SwinIR selection | Deep learning |

DnCNN, Wiener filtering, ridge correction, non-local means, back-projection, and other variants are investigated during the experiments; they are not all final deployed methods. The notebooks download required pretrained weights when unavailable locally. SwinIR experiments also include batik-specific adaptation and per-scale candidate selection.

## Results

### Evaluation protocol

PSNR (dB) measures pixel-level reconstruction quality and SSIM (unitless) measures structural similarity. Higher values are preferred. Both are evaluated against the corresponding clean reference, excluding the white padding where applicable. Additional metrics include RGB MAE, detail MAE, edge error, contrast difference, column-line error for deblurring, and missing-area MAE for occlusion.

Candidate methods are selected using validation scores and degradation-specific criteria. Test outputs provide quantitative and visual comparisons. The report acknowledges that repeated inspection of test results during development may limit evaluation independence.

### Official report results

The following table reproduces Table 11 of the Week 14 final report (page 45). Deltas compare the selected final method with Residual U-Net, not the degraded input. Values are reported to five decimal places.

| Degradation | U-Net PSNR (dB) | Final PSNR (dB) | Δ PSNR (dB) | U-Net SSIM | Final SSIM | Δ SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian blur | 17.75430 | 19.53619 | +1.78189 | 0.52178 | 0.63690 | +0.11513 |
| Motion blur | 17.53171 | 27.79776 | +10.26605 | 0.56629 | 0.93603 | +0.36974 |
| Occlusion | 25.07272 | 30.46208 | +5.38936 | 0.94501 | 0.97199 | +0.02698 |
| Gaussian noise | 21.61126 | 28.18244 | +6.57118 | 0.76951 | 0.91866 | +0.14915 |
| Salt-and-pepper noise | 20.37639 | 33.15443 | +12.77803 | 0.80221 | 0.98854 | +0.18633 |
| Low brightness | 23.03457 | 39.33041 | +16.29584 | 0.92967 | 0.99373 | +0.06406 |
| Low contrast | 24.81541 | 33.74724 | +8.93183 | 0.93123 | 0.98059 | +0.04937 |
| JPEG compression | 21.71863 | 25.20264 | +3.48401 | 0.80021 | 0.87331 | +0.07310 |
| Downsampling | 18.15324 | 21.13474 | +2.98150 | 0.59091 | 0.72482 | +0.13391 |

Reported deltas are retained as printed, including minor rounding differences.

| Overall mean (equal weight per degradation) | Residual U-Net | Final method | Improvement |
|---|---:|---:|---:|
| PSNR (dB) | 21.11869 | 28.72755 | +7.60886 dB |
| SSIM | 0.76187 | 0.89162 | +0.12975 |

### Saved notebook execution and reproducibility

The supplied Stage 2 notebook contains results from a different baseline training execution than the report. Its Part L.1 output gives the following comparison. The mean is calculated from the nine per-degradation values displayed by the notebook, with equal weight for each category.

| Metric | Residual U-Net (notebook) | Final method (notebook) |
|---|---:|---:|
| Mean PSNR (dB) | 20.87535 | 28.72753 |
| Mean SSIM | 0.74929 | 0.89162 |

The selected final methods agree with the report and the final scores are very close, but the baseline scores and best epoch differ. For exact reproduction of the report, the matching dataset version, checkpoint, and result archive are required. The supplied notebook lists 74 effective test examples for occlusion in Part L.1 and 76 for each of the other categories. This is distinct from the nominal 684 test pairs; infinite PSNR values are handled separately in baseline metric aggregation. The report's official values and notebook-run values are intentionally not combined in one comparison.

### Key findings

| Finding | Evidence |
|---|---|
| Improvement across nine degradations | All final methods improved both PSNR and SSIM against the Residual U-Net baseline in the official report |
| Largest PSNR gain | Low brightness improved by 16.29584 dB |
| Largest SSIM gain | Motion blur improved by 0.36974 |
| Occlusion trade-off | The final LaMa and pattern-donor method prioritized structural similarity and local reconstruction. It recorded a missing-area MAE of 0.11628 |
| Difficult cases | Gaussian blur and downsampling remain challenging where fine detail has been lost |
| Scope | The findings describe degradation-specific selection on the REVEAL dataset with synthetic damage |

### Visual restoration results

| Notebook section | What to compare |
|---|---|
| Part G.3 in [Stage 2](./REVEAL_%28Tahap_2_Restorasi_Batik%29.ipynb) | Clean batik images and examples of the nine synthetic degradations |
| Part L.3 in [Stage 2](./REVEAL_%28Tahap_2_Restorasi_Batik%29.ipynb) | Degraded input, Residual U-Net output, selected restoration, and clean reference from the saved notebook run |

### Deployment results

The report documents the Streamlit implementation on pages 49–51, including automatic detection, manual selection, low-brightness restoration, occlusion restoration, and Studio Motif. The application provides a practical interface for applying the selected methods and viewing or downloading results. A public deployment URL and the application source entry point were not included with the reviewed files; no live-hosting availability or user-testing result is claimed.

### Limitations and future work

- The dataset contains 506 curated sources standardized at 256 × 256 pixels, with synthetic single-degradation inputs. Generalization to naturally degraded, high-resolution, and multiply degraded batik images remains unverified.
- Perceptual duplicate detection may identify genuinely distinct but similar repetitive patterns.
- Repeated test inspection can reduce independence; future work should use an untouched external test set.
- Inpainting and super-resolution can estimate missing information but cannot guarantee exact recovery of the original cultural motif.
- Future work should improve Gaussian blur and downsampling restoration, assess mixed degradations and external data, and include batik-expert evaluation of structural and cultural authenticity.

## Project Structure

| Location | File or folder | Purpose |
|---|---|---|
| GitHub Code | `README.md` | Project overview and instructions |
| GitHub Code | [REVEAL_(Tahap_1_Kurasi_Dataset).ipynb](./REVEAL_%28Tahap_1_Kurasi_Dataset%29.ipynb) | Stage 1 curation, EDA, preprocessing, and export |
| GitHub Code | [REVEAL_(Tahap_2_Restorasi_Batik).ipynb](./REVEAL_%28Tahap_2_Restorasi_Batik%29.ipynb) | Stage 2 restoration experiments and evaluation |
| GitHub Releases | `REVEAL_Tahap2_Data.zip` | Prepared data required to run Stage 2 independently |
| Google Drive | [Project dataset folder](https://drive.google.com/drive/folders/1uVtlBvLOo4W_HT45GNEHRsZPWoPARCye) | Source images for running Stage 1 |
| Stage 2 runtime | `runtime/` locally or `/content/REVEAL_Tahap2` in Colab | Extracted dataset and generated degraded pairs |
| Project output | `hasil/` | Reports, figures, and model checkpoints |

Stage 2 stores `source_split.csv`, `pair_split.csv`, `training_history.csv`, `best_unet.pt`, `last_checkpoint.pt`, and test metric CSVs in its experiment directories. The directory depends on the dataset version and whether Stage 2 loads an archive or runs a new experiment.

## References

### Research background and related work

- D. Kurniawan (2021). [Sandiaga Uno Says Batik Industry Absorbs 200 Thousand Workers](https://voi.id/en/economy/90778). VOI.
- A. E. Minarno, I. Soesanti, and H. A. Nugroho (2023). [Batik Nitik 960 dataset for classification, retrieval, and generator](https://doi.org/10.3390/data8040063). Data, 8(4), 63.
- Y. Azhar et al. (2025). [Leveraging ESRGAN for High-Quality Retrieval of Low-Resolution Batik Pattern Datasets](https://doi.org/10.62527/joiv.9.2.3202). JOIV.
- R. He (2026). [Research on Digital Image Restoration and Preservation of Intangible Cultural Heritage Based on Deep Learning](https://doi.org/10.3233/FAIA260053). IOS Press.
- B. Shi, B. Xiong, and Y. Yu (2024). [Research on a multi-scale degradation fusion network in all-in-one image restoration](https://doi.org/10.1049/ipr2.13156). IET Image Processing, 18(11), 3070–3081.
- W. Yang et al. (2026). [Digital restoration for textile cultural relics via a structure-guided neural network based on CNN-Transformer](https://doi.org/10.1038/s40494-026-02836-6). npj Heritage Science, 14, 601.

### Technical references and pretrained methods

The Stage 2 notebook includes the following method references:

- [DnCNN](https://arxiv.org/abs/1608.03981) and [DRUNet](https://arxiv.org/abs/2008.13751) — denoising.
- [FBCNN](https://openaccess.thecvf.com/content/ICCV2021/papers/Jiang_Towards_Flexible_Blind_JPEG_Artifacts_Removal_ICCV_2021_paper.pdf) — JPEG artifact removal.
- [LaMa](https://openaccess.thecvf.com/content/WACV2022/html/Suvorov_Resolution-Robust_Large_Mask_Inpainting_With_Fourier_Convolutions_WACV_2022_paper.html) — image inpainting.
- [SwinIR](https://arxiv.org/abs/2108.10257), [EDSR](https://arxiv.org/abs/1707.02921), and [ESPCN](https://arxiv.org/abs/1609.05158) — restoration and super-resolution references.

Pretrained weight sources used in the notebook include [KAIR](https://github.com/cszn/KAIR), [FBCNN](https://github.com/jiaxi-jiang/FBCNN), [SwinIR](https://github.com/JingyunLiang/SwinIR), and [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting). The original report contains the full bibliography. Bibliographic details are reproduced from the report and notebook rather than independently reverified.

## Acknowledgments

The REVEAL team acknowledges the **Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN)**, and the guidance of **Monica Evelin Johan, S.Kom., M.M.S.I.**, course lecturer. The team also acknowledges the original image creators and providers, and the authors of the restoration methods and open-source tools used in the experiments.

As disclosed in the final report, GPT and Gemini supported brainstorming, writing refinement, and planning Python workflows for data preparation, preprocessing, and EDA.

## Contact

### REVEAL Team

| Name | Role |
|---|---|
| Steve Yinda | Project team member / contact |
| Fransisca Valerie Roberts | Project team member |
| Felicio Balamitta Putra | Project team member |
| Ayu Listya Handoko | Project team member |

**Contact:** [steve.yinda@student.umn.ac.id](mailto:steve.yinda@student.umn.ac.id)

## License and usage

No project license or blanket permission to redistribute the collected images was specified in the supplied materials. The rights of the original image creators and the separate terms of pretrained models and third-party libraries must be respected. This academic project documentation does not grant redistribution rights to third-party materials.
