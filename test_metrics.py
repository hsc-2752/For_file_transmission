# MIT License
#
# Copyright (C) The Adversarial Robustness Toolbox (ART) Authors 2018
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import absolute_import, division, print_function, unicode_literals

import logging
from turtle import forward
import unittest

import numpy as np
import tensorflow as tf
import torch.nn as nn
import torch.nn.functional as f
import torch.optim as optim

from art.estimators.classification.keras import KerasClassifier
from art.estimators.classification.pytorch import PyTorchClassifier
from art.estimators.classification.tensorflow import TensorFlowClassifier
from art.metrics.metrics import empirical_robustness, clever_t, clever_u, clever_modified, loss_sensitivity, wasserstein_distance
from art.utils import load_mnist

from tests.utils import master_seed

logger = logging.getLogger(__name__)

BATCH_SIZE = 10
NB_TRAIN = 100
NB_TEST = 100

R_L1 = 40
R_L2 = 2
R_LI = 0.1


# class TestMetrics(unittest.TestCase):
#     def setUp(self):
#         master_seed(seed=42)

#     def test_emp_robustness_mnist(self):
#         (x_train, y_train), (_, _), _, _ = load_mnist()
#         x_train, y_train = x_train[:NB_TRAIN], y_train[:NB_TRAIN]

#         # Get classifier
#         classifier = self._cnn_mnist_k([28, 28, 1])
#         classifier.fit(x_train, y_train, batch_size=BATCH_SIZE, nb_epochs=2, verbose=0)

#         # Compute minimal perturbations
#         params = {"eps_step": 1.0, "eps": 1.0}
#         emp_robust = empirical_robustness(classifier, x_train, str("fgsm"), params)
#         self.assertAlmostEqual(emp_robust, 1.000369094488189, 3)

#         params = {"eps_step": 0.1, "eps": 0.2}
#         emp_robust = empirical_robustness(classifier, x_train, str("fgsm"), params)
#         self.assertLessEqual(emp_robust, 0.65)

#     def test_loss_sensitivity(self):
#         (x_train, y_train), (_, _), _, _ = load_mnist()
#         x_train, y_train = x_train[:NB_TRAIN], y_train[:NB_TRAIN]

#         # Get classifier
#         classifier = self._cnn_mnist_k([28, 28, 1])
#         classifier.fit(x_train, y_train, batch_size=BATCH_SIZE, nb_epochs=2, verbose=0)

#         sensitivity = loss_sensitivity(classifier, x_train, y_train)
#         self.assertGreaterEqual(sensitivity, 0)

#     # def testNearestNeighborDist(self):
#     #     # Get MNIST
#     #     (x_train, y_train), (_, _), _, _ = load_mnist()
#     #     x_train, y_train = x_train[:NB_TRAIN], y_train[:NB_TRAIN]
#     #
#     #     # Get classifier
#     #     classifier = self._cnn_mnist_k([28, 28, 1])
#     #     classifier.fit(x_train, y_train, batch_size=BATCH_SIZE, nb_epochs=2)
#     #
#     #     dist = nearest_neighbour_dist(classifier, x_train, x_train, str('fgsm'))
#     #     self.assertGreaterEqual(dist, 0)

#     @staticmethod
#     def _cnn_mnist_k(input_shape):
#         import tensorflow as tf

#         tf_version = [int(v) for v in tf.__version__.split(".")]
#         if tf_version[0] == 2 and tf_version[1] >= 3:
#             tf.compat.v1.disable_eager_execution()
#             from tensorflow import keras
#             from tensorflow.keras.models import Sequential
#             from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
#         else:
#             import keras
#             from keras.models import Sequential
#             from keras.layers import Dense, Flatten, Conv2D, MaxPooling2D

#         # Create simple CNN
#         model = Sequential()
#         model.add(Conv2D(4, kernel_size=(5, 5), activation="relu", input_shape=input_shape))
#         model.add(MaxPooling2D(pool_size=(2, 2)))
#         model.add(Flatten())
#         model.add(Dense(10, activation="softmax"))

#         model.compile(
#             loss=keras.losses.categorical_crossentropy, optimizer=keras.optimizers.Adam(lr=0.01), metrics=["accuracy"]
#         )

#         classifier = KerasClassifier(model=model, clip_values=(0, 1), use_logits=False)
#         return classifier

#     @staticmethod
#     def _create_tfclassifier():
#         """
#         To create a simple TensorFlowClassifier for testing.
#         :return:
#         """
#         import tensorflow as tf

#         # Define input and output placeholders
#         input_ph = tf.placeholder(tf.float32, shape=[None, 28, 28, 1])
#         labels_ph = tf.placeholder(tf.int32, shape=[None, 10])

#         # Define the TensorFlow graph
#         conv = tf.layers.conv2d(input_ph, 4, 5, activation=tf.nn.relu)
#         conv = tf.layers.max_pooling2d(conv, 2, 2)
#         fc = tf.layers.flatten(conv)

#         # Logits layer
#         logits = tf.layers.dense(fc, 10)

#         # Train operator
#         loss = tf.reduce_mean(tf.losses.softmax_cross_entropy(logits=logits, onehot_labels=labels_ph))
#         optimizer = tf.train.AdamOptimizer(learning_rate=0.01)
#         train = optimizer.minimize(loss)

#         # TensorFlow session and initialization
#         sess = tf.Session()
#         sess.run(tf.global_variables_initializer())

#         # Create the classifier
#         tfc = TensorFlowClassifier(
#             input_ph=input_ph,
#             output=logits,
#             labels_ph=labels_ph,
#             train=train,
#             loss=loss,
#             learning=None,
#             sess=sess,
#             clip_values=(0, 1),
#         )

#         return tfc

#     @staticmethod
#     def _create_krclassifier():
#         """
#         To create a simple KerasClassifier for testing.
#         :return:
#         """
#         import tensorflow as tf

#         tf_version = [int(v) for v in tf.__version__.split(".")]
#         if tf_version[0] == 2 and tf_version[1] >= 3:
#             tf.compat.v1.disable_eager_execution()
#             from tensorflow import keras
#             from tensorflow.keras.models import Sequential
#             from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
#         else:
#             import keras
#             from keras.models import Sequential
#             from keras.layers import Dense, Flatten, Conv2D, MaxPooling2D

#         # Create simple CNN
#         model = Sequential()
#         model.add(Conv2D(4, kernel_size=(5, 5), activation="relu", input_shape=(28, 28, 1)))
#         model.add(MaxPooling2D(pool_size=(2, 2)))
#         model.add(Flatten())
#         model.add(Dense(10, activation="softmax"))

#         model.compile(
#             loss=keras.losses.categorical_crossentropy, optimizer=keras.optimizers.Adam(lr=0.01), metrics=["accuracy"]
#         )

#         # Get the classifier
#         krc = KerasClassifier(model=model, clip_values=(0, 1), use_logits=False)

#         return krc

#     @staticmethod
#     def _create_ptclassifier():
#         """
#         To create a simple PyTorchClassifier for testing.
#         :return:
#         """

#         class Model(nn.Module):
#             def __init__(self):
#                 super(Model, self).__init__()
#                 self.conv = nn.Conv2d(1, 16, 5)
#                 self.pool = nn.MaxPool2d(2, 2)
#                 self.fc = nn.Linear(2304, 10)

#             def forward(self, x):
#                 x = self.pool(f.relu(self.conv(x)))
#                 x = x.view(-1, 2304)
#                 logit_output = self.fc(x)

#                 return logit_output

#         # Define the network
#         model = Model()

#         # Define a loss function and optimizer
#         loss_fn = nn.CrossEntropyLoss()
#         optimizer = optim.Adam(model.parameters(), lr=0.01)

#         # Get classifier
#         ptc = PyTorchClassifier(
#             model=model, loss=loss_fn, optimizer=optimizer, input_shape=(1, 28, 28), nb_classes=10, clip_values=(0, 1)
#         )

#         return ptc


def _create_ptclassifier_resnet():
        """
        To create a simple Resnet PyTorchClassifier.
        Shuchang HUANG 0903
        :return:
        """

        def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
            """3x3 convolution with padding"""    
            return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                            padding=dilation, groups=groups, bias=False, dilation=dilation)
        def conv1x1(in_planes, out_planes, stride=1):    
            """1x1 convolution"""    
            return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

        class ResBlock(nn.Module):

            #init a block - Convolve, pool, activate, repeat
            def __init__(self, inplanes, planes, stride=1, downsample=None):
                super(ResBlock, self).__init__()
                self.norm1 = nn.BatchNorm2d(inplanes)
                self.relu = nn.ReLU(inplace=True)
                self.downsample = downsample
                self.conv1 = conv3x3(inplanes, planes, stride)
                self.norm2 = nn.BatchNorm2d(planes)
                self.conv2 = conv3x3(planes, planes)

            #Forward pass - pass output of one layer to the input of the next 
            def forward(self, x):
                shortcut = x
                out = self.relu(self.norm1(x))
                out = self.conv1(out)
                out = self.norm2(out)
                out = self.relu(out)
                out = self.conv2(out)
                return out + shortcut
               
        class Model(nn.Module):
            def __init__(self, inplanes = 64, planes = 64):
                super(Model, self).__init__()
                self.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
                self.bn1 = nn.BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
                self.relu = nn.ReLU(inplace=True)
                self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
                self.resBlock = ResBlock(inplanes, planes)
                self.pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
                self.fc = nn.Linear(in_features=64, out_features=10, bias=True)
            def forward(self,x):
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.maxpool(out)
                out = self.resBlock(out)
                out = self.resBlock(out)
                out = self.resBlock(out)
                out = self.resBlock(out)
                out = self.resBlock(out)
                out = self.pool(out)
                out = out.view(-1, 64)
                out = self.fc(out)
                return out



        # Define the network
        model = Model()

        # Define a loss function and optimizer
        loss_fn = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.01)

        # Get classifier
        ptc = PyTorchClassifier(
            model=model, loss=loss_fn, optimizer=optimizer, input_shape=(1, 28, 28), nb_classes=10, clip_values=(0, 1)
        )

        return ptc



if __name__ == "__main__":
      # Get MNIST
        batch_size, nb_train, nb_test = 1, 1000, 10
        (x_train, y_train), (x_test, y_test), _, _ = load_mnist()
        x_train, y_train = x_train[:nb_train], y_train[:nb_train]
        x_test, y_test = x_test[:nb_test], y_test[:nb_test]
        x_train = np.swapaxes(x_train, 1, 3).astype(np.float32)
        x_test = np.swapaxes(x_test, 1, 3).astype(np.float32)

        # Get the classifier
        ptc = _create_ptclassifier_resnet()
        ptc.fit(x_train, y_train, batch_size=batch_size, nb_epochs=1)

        # Test targeted clever
        res0 = clever_t(ptc, x_test[-1], 2, 10, 5, R_L1, norm=1, pool_factor=3)
        res1 = clever_t(ptc, x_test[-1], 2, 10, 5, R_L2, norm=2, pool_factor=3)
        res2 = clever_t(ptc, x_test[-1], 2, 10, 5, R_LI, norm=np.inf, pool_factor=3)
        print("Targeted PyTorch: %f %f %f", res0, res1, res2)

        # Test untargeted clever
        res0 = clever_u(ptc, x_test[-1], 10, 5, R_L1, norm=1, pool_factor=3, verbose=False)
        res1 = clever_u(ptc, x_test[-1], 10, 5, R_L2, norm=2, pool_factor=3, verbose=False)
        res2 = clever_u(ptc, x_test[-1], 10, 5, R_LI, norm=np.inf, pool_factor=3, verbose=False)
        print("Untargeted PyTorch: %f %f %f", res0, res1, res2)

        res0 = clever_modified(ptc, x_test[-1], 10, 5, R_L1, norm=1, pool_factor=3)
        res1 = clever_modified(ptc, x_test[-1], 10, 5, R_L2, norm=2, pool_factor=3)
        res2 = clever_modified(ptc, x_test[-1], 10, 5, R_LI, norm=np.inf, pool_factor=3)
        print("Untargeted PyTorch: %f %f %f", res0, res1, res2)
