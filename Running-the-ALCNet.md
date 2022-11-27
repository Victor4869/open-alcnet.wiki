# 1. Understanding the scripts

This section provides a brief introduction to the scripts for the ALCNet

\
\data\contrast.py

Contains the codes to load the image files, you can modify this script to use different datasets.

\
\model\contrast.py

Contains the codes for constructing different deep-learning models.


\
\mertic\sigmoid.py

Codes for calculating the IoU metric.

\mertic\samplewise.py

Codes for calculating the nIoU metric.


\
\loss\loss.py

Codes for calculating the training loss based on the IoU or nIoU metric.


\
\params

Folder for the saved parameter files for trained models

\
\results

Folder for the saved prediction images, the "\results\pred" folder holds the prediction results for the trained model saved in the "\params\BottomUpLocal_r_1_b_4_0.7614.params" file.

\
\sirst

The SIRST dataset, the "images" folder contains the original images, and the "masks" folder contains the ground truth images and the corresponding labelling *.xml* file. 

The *.txt* files contain the image id for the split dataset, the existing files are copied from the "\idx_320" folder. Replace these files if you want to use a different split of the dataset.

\
\train_alcnet.py

Script for training model and evaluating a model

\
\visualize_local_contrast_networks.py

Script for generating the prediction images for visualizing the prediction results.



# 2. Running in local host

Open the Anaconda prompt then activate the environment for MXNet:
```
activate mx
```
Then cd to the location of the script. Change the location as required.
```
cd open-alcnet
```
## Training
Train a new model
```
python train_alcnet.py\
 --dataset sirst --net-choice MPCMResNetFPN --pyramid-mode Dec\
 --scale-mode Multiple --pyramid-fuse bottomuplocal\
 --r 1 --blocks 4\
 --val-split val --batch-size 2 --test-batch-size 8 --epochs 50
```

Train a saved model
```
python train_alcnet.py\
 --dataset sirst --net-choice MPCMResNetFPN --pyramid-mode Dec\
 --scale-mode Multiple --pyramid-fuse bottomuplocal\
 --r 1 --blocks 4\
 --val-split val --batch-size 2 --test-batch-size 8 --epochs 50\
 --resume ~/params/BottomUpLocal_r_1_b_4_0.7614.params
```

## Evaluation
```
python train_alcnet.py\
 --dataset sirst --net-choice MPCMResNetFPN --pyramid-mode Dec\
 --scale-mode Multiple --pyramid-fuse bottomuplocal\
 --r 1 --blocks 4\
 --val-split val --test-batch-size 8 --eval\
 --resume ~/params/BottomUpLocal_r_1_b_4_0.7614.params
```
## Save image for visualisation
```
python visualize_local_contrast_networks.py\
 --dataset sirst --net-choice MPCMResNetFPN --pyramid-mode Dec\
 --scale-mode Multiple --pyramid-fuse bottomuplocal\
 --r 1 --blocks 4\
 --val-split val --test-batch-size 8 --eval\
 --resume ~/params/BottomUpLocal_r_1_b_4_0.7614.params
```


# 3. Running in Colab

## Install necessary packages

```
# Uninstall pytorch to avoid conflict with MXNet
!pip uninstall torch

# Check the GPU information of the runtime
!nvidia-smi

# Check the CUDA version
!nvcc -V
```
```
# Install MXNet and GluonCV. Change the version of MXNet if the CUDA version is less than 11.2
!pip install --upgrade mxnet-cu112 gluoncv

#Use this command in case you cannot connect to a GPU runtime
# !pip install --upgrade mxnet gluoncv
```

```
# Mount your drive to colab
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ModuleNotFoundError:
    pass
```

```
# Add the path to the system
import sys
colab_path = '/content/drive/'
sys.path.append(colab_path)
```

```
# Validate MXNet installation
import mxnet as mx
a = mx.nd.ones((2, 3),mx.gpu())
b = a * 2 + 1
b.asnumpy()
```

## Training
```
# Training ALCNet, change the file location and parameter if needed
!python "/content/drive/MyDrive/open-alcnet/train_alcnet.py" \
--dataset 'sirst' --net-choice 'MPCMResNetFPN' --pyramid-mode 'Dec' \
--scale-mode 'Multiple' --pyramid-fuse 'bottomuplocal' \
--r 1 --blocks 4 \
--train-split 'train' --val-split 'val' \
--batch-size 5 --test-batch-size 32 --epochs 50 \
--colab --colab-path '/content/drive/MyDrive/open-alcnet'
```
```
# Resume and train a saved model, change the file location and parameter if needed
!python "/content/drive/MyDrive/open-alcnet/train_alcnet.py" \
--dataset 'sirst' --net-choice 'MPCMResNetFPN' --pyramid-mode 'Dec' \
--scale-mode 'Multiple' --pyramid-fuse 'bottomuplocal' \
--r 1 --blocks 4 \
--train-split 'train' --val-split 'val' \
--batch-size 5 --test-batch-size 32 --epochs 50 \
--colab --colab-path '/content/drive/MyDrive/open-alcnet'
--resume '/content/drive/MyDrive/open-alcnet/params/BottomUpLocal_r_1_b_4_0.7614.params'
```
## Evaluation
```
# Load a saved model and evaluate, change the file location and parameter if needed
!python "/content/drive/MyDrive/open-alcnet/train_alcnet.py" \
--dataset 'sirst' --net-choice 'MPCMResNetFPN' --pyramid-mode 'Dec' \
--scale-mode 'Multiple' --pyramid-fuse 'bottomuplocal' \
--r 1 --blocks 4 \
--val-split 'test' --test-batch-size 32 --eval \
--colab --colab-path '/content/drive/MyDrive/open-alcnet' \
--resume '/content/drive/MyDrive/open-alcnet/params/BottomUpLocal_r_1_b_4_0.7614.params'
```
## Save image for visualisation
```
# Load a saved model and save the inference images, change the file location and parameter if needed
!python "/content/drive/MyDrive/open-alcnet/visualize_local_contrast_networks.py" \
--dataset 'sirst' --net-choice 'MPCMResNetFPN' --pyramid-mode 'Dec' \
--scale-mode 'Multiple' --pyramid-fuse 'bottomuplocal' \
--r 1 --blocks 4 \
--val-split 'test' --test-batch-size 32 --eval \
--base-size 512 --crop-size 480\
--colab --colab-path '/content/drive/MyDrive/open-alcnet' \
--resume '/content/drive/MyDrive/open-alcnet/params/BottomUpLocal_r_1_b_4_0.7614.params'
```
