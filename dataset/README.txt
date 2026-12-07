PLACE YOUR DATASET HERE
=======================

Expected structure (folder names are detected automatically; exactly TWO
class folders are required in both train/ and test/, with the same names):

dataset/
|-- train/
|   |-- Normal/      <- ECG images (.jpg / .jpeg / .png)
|   `-- Abnormal/
`-- test/
    |-- Normal/
    `-- Abnormal/

Check the dataset any time with:   python -m utils.dataset_utils

Tips
- Keep test/ completely separate from train/ (no image in both).
- The validation set is split automatically (stratified) from train/.
- To keep the dataset elsewhere, set the environment variable
  ECG_DATASET_DIR (see README.md).
