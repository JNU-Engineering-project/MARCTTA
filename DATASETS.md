# Datasets and access links

MARCTTA uses six publicly released fundus datasets. The links below identify the original dataset providers, the preprocessing package used in this study, and clearly identified third-party access routes. The source datasets are hosted by their respective providers and are not redistributed in this repository.

## Dataset access

| Dataset | Role in this study | Access links |
| --- | --- | --- |
| Drishti-GS | Source-domain training and validation | [IIIT Hyderabad dataset website](https://cvit.iiit.ac.in/projects/mip/drishti-gs/mip-dataset2/Home.php); [DoFE preprocessing package](https://github.com/emma-sjwang/Dofe) |
| RIM-ONE-r3 | Source-domain training and validation | [University of La Laguna dataset directory](https://medimrg.webs.ull.es/), selecting **RIM-ONE r3** under previous versions; [RIM-ONE-r3 ZIP](https://medimrg.webs.ull.es/RIM-ONE-r3.zip); [DoFE preprocessing package](https://github.com/emma-sjwang/Dofe) |
| REFUGE | Scored target acquisition sources C and D | [REFUGE challenge information](https://refuge.grand-challenge.org/Details/); [DoFE preprocessing package used for C/D](https://github.com/emma-sjwang/Dofe); [Fundus-doFE download linked by the DoFE authors](https://drive.google.com/file/d/1p33nsWQaiZMAgsruDoJLyatoq5XAH-TH/view?usp=sharing) |
| G1020 | Unlabelled, unscored external context | [Original publication](https://doi.org/10.1109/IJCNN48605.2020.9207664); [third-party Kaggle collection: select the G1020 folder](https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets?select=G1020) |
| ORIGA | Unlabelled, unscored interval context in the PAPILA revisit experiment | [Original publication](https://doi.org/10.1109/IEMBS.2010.5626137); [third-party archived collection on Zenodo: select ORIGA.rar](https://zenodo.org/records/10674885) |
| PAPILA | Patient-grouped independent revisit evaluation, using Expert 1 contours | [Dataset release on Figshare, version 1](https://doi.org/10.6084/m9.figshare.14798004.v1); [dataset publication](https://doi.org/10.1038/s41597-022-01388-1) |

## Access and use

- Download each dataset from the linked provider or explicitly identified mirror. Access may require registration or acceptance of the provider's terms.
- Use **RIM-ONE-r3**, rather than substituting another RIM-ONE version.
- The REFUGE C/D experiments use the DoFE-preprocessed package. The upstream DoFE README provides its download link under **Usage**.
- G1020 and ORIGA are used as context images in the protocols described above; their annotations are not used for those context steps.
- The dataset releases do not, by themselves, specify MARCTTA's source splits or stream order. Follow the experimental protocols in the paper and Supplementary Material for the study-specific setup.
- Cite the original dataset publications and the DoFE preprocessing work when applicable. Follow the access, licence and redistribution terms of each original provider; this repository's code licence does not grant rights over third-party datasets.

## Data availability statement

The fundus datasets used in this study are available from the providers and access routes listed above. Dataset names and links correspond to Supplementary Section S9 of the manuscript. The datasets remain subject to their original access conditions and licences.
